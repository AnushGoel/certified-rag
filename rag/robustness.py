"""
Does the certificate survive input the calibration set never contained?

A conformal guarantee holds under exchangeability: calibration and test
queries drawn from the same distribution. Real queries are not. They contain
typos, negations, paraphrases, and occasionally pasted junk.

So the honest question is not whether the guarantee holds - it was proved to,
in-distribution - but **how far it degrades and under which perturbation**.
A guarantee that collapses under a single typo is conditional on well-formed
input, and saying so is a stronger result than quietly assuming it away.

Each perturbation is deterministic given a seed, so a reported degradation
can be reproduced exactly.
"""

from __future__ import annotations

import re
from typing import Callable, Sequence

import numpy as np

from rag.common import keyed_rng

__all__ = ["PERTURBATIONS", "perturb", "perturbation_suite",
           "degradation_table"]

_NEGATORS = {
    "is": "is not", "are": "are not", "can": "cannot", "will": "will not",
    "should": "should not", "does": "does not", "do": "do not",
    "has": "has not", "have": "have not", "was": "was not",
}
_ENTITIES = ["roth ira", "traditional ira", "401k", "etf", "mutual fund",
             "municipal bond", "treasury bill", "index fund", "annuity",
             "brokerage account", "capital gains", "dividend"]
_DISTRACTOR = ("Separately, I have been reading about mortgage refinancing "
               "rates and whether points are worth paying upfront.")


def _typos(text: str, rng, rate: float = 0.12) -> str:
    """
    Swap adjacent characters inside words - the commonest real typo.

    At least one word is always altered. A rate alone leaves short queries
    untouched a good fraction of the time, which makes the perturbation
    silently absent from exactly the queries most sensitive to it.
    """
    words = text.split()
    eligible = [i for i, w in enumerate(words) if len(w) > 3]
    if not eligible:
        return text[::-1] if len(text) > 1 else text + "x"

    def swap(w: str) -> str:
        i = int(rng.integers(1, len(w) - 1))
        return w[:i] + w[i + 1] + w[i] + w[i + 2:]

    chosen = {int(rng.choice(eligible))}
    for i in eligible:
        if rng.random() < rate:
            chosen.add(i)
    return " ".join(swap(w) if i in chosen else w
                    for i, w in enumerate(words))


def _negate(text: str, rng) -> str:
    """
    Insert a negation. Meaning-changing on purpose.

    Retrieval is largely bag-of-words, so a negated query retrieves almost
    the same passages - and the certificate, fitted on unnegated queries,
    transfers a confidence it has no basis for.
    """
    words = text.split()
    for i, w in enumerate(words):
        if w.lower() in _NEGATORS:
            words[i] = _NEGATORS[w.lower()]
            return " ".join(words)
    return "It is not true that " + text


def _swap_entity(text: str, rng) -> str:
    """Replace a financial entity with a different one."""
    low = text.lower()
    for e in _ENTITIES:
        if e in low:
            alt = [x for x in _ENTITIES if x != e]
            return re.sub(re.escape(e), str(rng.choice(alt)), text,
                          count=1, flags=re.IGNORECASE)
    return text + " for an index fund"


def _distract(text: str, rng) -> str:
    return text + " " + _DISTRACTOR


def _truncate(text: str, rng) -> str:
    w = text.split()
    return " ".join(w[:max(len(w) // 2, 3)])


def _case_noise(text: str, rng) -> str:
    return "".join(c.upper() if rng.random() < 0.15 else c for c in text)


def _pad_whitespace(text: str, rng) -> str:
    return re.sub(r"\s+", lambda m: " " * int(rng.integers(1, 4)), text)


PERTURBATIONS: dict[str, tuple[Callable, str]] = {
    "typos": (_typos, "adjacent-character swaps; meaning preserved"),
    "negation": (_negate, "inserts a negation; meaning INVERTED"),
    "entity_swap": (_swap_entity, "different instrument; meaning changed"),
    "distractor": (_distract, "appends an unrelated question"),
    "truncation": (_truncate, "keeps the first half"),
    "case_noise": (_case_noise, "random capitalisation; meaning preserved"),
    "whitespace": (_pad_whitespace, "irregular spacing; meaning preserved"),
}

# Perturbations that change what the query asks. A system answering these at
# its calibrated rate is answering a question it was not asked, so they are
# reported apart from the cosmetic ones rather than averaged with them.
MEANING_CHANGING = {"negation", "entity_swap", "truncation"}


def perturb(text: str, kind: str, seed: int = 0, key: str = "") -> str:
    if kind not in PERTURBATIONS:
        raise KeyError(f"unknown perturbation {kind!r}; "
                       f"have {sorted(PERTURBATIONS)}")
    fn, _ = PERTURBATIONS[kind]
    return fn(text, keyed_rng(seed, "perturb", kind, key))


def perturbation_suite(queries: Sequence[str], query_ids: Sequence[str],
                       seed: int = 0, kinds: Sequence[str] | None = None
                       ) -> list[dict]:
    """
    Every query under every perturbation, deterministically.

    Keyed by query id rather than position, so the same query receives the
    same perturbation however the set is ordered or batched.
    """
    kinds = list(kinds or PERTURBATIONS)
    rows = []
    for qid, q in zip(query_ids, queries):
        rows.append({"query_id": str(qid), "kind": "original", "text": q,
                     "meaning_changed": False})
        for k in kinds:
            rows.append({
                "query_id": str(qid), "kind": k,
                "text": perturb(q, k, seed, str(qid)),
                "meaning_changed": k in MEANING_CHANGING,
            })
    return rows


def degradation_table(results: Sequence[dict], alpha: float) -> list[dict]:
    """
    Coverage and risk under each perturbation, against the original.

    `results` rows need `kind`, `answered`, `correct`.

    The column that matters is the risk on meaning-changing perturbations. A
    system holding its coverage there is confidently answering a question
    nobody asked, and the conformal guarantee says nothing about it - the
    calibration set contained no such queries.
    """
    import collections
    by = collections.defaultdict(list)
    for r in results:
        by[r["kind"]].append(r)

    base = by.get("original", [])
    base_cov = np.mean([r["answered"] for r in base]) if base else 0.0
    ans = [r for r in base if r["answered"]]
    base_risk = 1 - np.mean([r["correct"] for r in ans]) if ans else 0.0

    out = []
    for kind in ["original"] + sorted(k for k in by if k != "original"):
        rows = by[kind]
        cov = float(np.mean([r["answered"] for r in rows])) if rows else 0.0
        a = [r for r in rows if r["answered"]]
        risk = float(1 - np.mean([r["correct"] for r in a])) if a else 0.0
        out.append({
            "perturbation": kind,
            "n": len(rows),
            "coverage": round(cov, 4),
            "risk": round(risk, 4),
            "coverage_delta": round(cov - base_cov, 4),
            "risk_delta": round(risk - base_risk, 4),
            "exceeds_alpha": bool(risk > alpha) if a else None,
            "meaning_changed": kind in MEANING_CHANGING,
            "note": PERTURBATIONS[kind][1] if kind in PERTURBATIONS else "unperturbed",
        })
    return out
