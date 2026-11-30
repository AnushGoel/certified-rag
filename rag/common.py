"""
Step contract, determinism, and IO.

Nothing here imports torch. This module is loaded by the report notebook,
which must run on a laptop with no GPU and no network.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

__all__ = ["log", "set_seed", "keyed_rng", "read_jsonl", "write_jsonl",
           "describe", "Run", "StepRegistry", "step"]

_T0 = time.time()


def log(msg: str, *a: Any) -> None:
    el = time.time() - _T0
    print(f"{time.strftime('%H:%M:%S')} [{el/60:5.1f}m]  {msg % a if a else msg}",
          flush=True)


# --------------------------------------------------------------------------
# determinism
# --------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    if "torch" in sys.modules:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def keyed_rng(seed: int, *keys: str):
    """
    An RNG derived from a key rather than from call order.

    Negatives sampled for query q must be identical whatever the batch size,
    the worker count, or the iteration order. Sequential seeding makes the
    result depend on all three and breaks silently under any refactor.
    """
    import numpy as np
    d = hashlib.sha256("|".join((str(seed), *keys)).encode()).digest()
    return np.random.default_rng(int.from_bytes(d[:8], "little"))


# --------------------------------------------------------------------------
# io
# --------------------------------------------------------------------------

def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if str(path).endswith(".gz") else open
    n = 0
    with opener(path, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def describe(v: Sequence[float]) -> dict:
    import numpy as np
    a = np.asarray(v, dtype=float)
    if not a.size:
        return {}
    return {"n": int(a.size), "mean": round(float(a.mean()), 3),
            "std": round(float(a.std()), 3), "min": round(float(a.min()), 3),
            "p50": round(float(np.percentile(a, 50)), 3),
            "p95": round(float(np.percentile(a, 95)), 3),
            "max": round(float(a.max()), 3)}


# --------------------------------------------------------------------------
# run state and the step contract
# --------------------------------------------------------------------------

@dataclass
class Run:
    out: Path
    cfg: dict
    smoke: bool = False
    force: bool = False
    device: str = "cpu"
    timings: dict = field(default_factory=dict)

    def path(self, *parts: str) -> Path:
        p = self.out.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def marker(self, key: str) -> Path:
        return self.out / f"_{key}.done"

    def is_done(self, key: str) -> bool:
        return self.marker(key).exists() and not self.force

    def read_marker(self, key: str) -> dict:
        return json.loads(self.marker(key).read_text())


class StepRegistry:
    """
    Steps register at import time and run in declared order.

    The marker is written as the step's final action. A step that raises
    leaves none, so the next run redoes it rather than building on partial
    output - which is the whole reason this pipeline survives a Colab session
    terminating when a laptop closes.
    """

    def __init__(self) -> None:
        self.steps: list[Callable] = []

    def __call__(self, n: int, name: str):
        def deco(fn: Callable[[Run], dict]):
            def wrapped(r: Run) -> dict:
                key = f"{n:02d}_{name}"
                if r.is_done(key):
                    log("step %-2d %-14s SKIP", n, name)
                    return r.read_marker(key)
                log("step %-2d %-14s start", n, name)
                t0 = time.time()
                info = fn(r) or {}
                dt = time.time() - t0
                r.timings[key] = round(dt, 1)
                info["elapsed_sec"] = round(dt, 1)
                r.marker(key).write_text(
                    json.dumps(info, indent=2, default=str))
                log("step %-2d %-14s done %5.0fs  %s", n, name, dt,
                    {k: v for k, v in info.items() if k != "elapsed_sec"})
                return info
            wrapped.step_no, wrapped.step_name = n, name
            self.steps.append(wrapped)
            self.steps.sort(key=lambda f: f.step_no)
            return wrapped
        return deco


step = StepRegistry()
