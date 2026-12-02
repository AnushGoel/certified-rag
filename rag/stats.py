"""
Comparing systems that were evaluated on the same queries.

The ablation ladder reports a confidence interval per rung and leaves the
reader to eyeball whether they overlap. That is the wrong test, and it is
wrong in the direction that loses findings.

Every rung is scored on the **same** queries. The marginal variance of each
system includes query difficulty - some questions are simply harder - and
that component is shared, so it cancels in the difference and should never
have entered the comparison. Two overlapping marginal intervals are entirely
consistent with a system that wins on nearly every individual query.

A paired bootstrap resamples *queries*, not systems, and measures the
difference within each resample. It is tighter by exactly the amount of
variance the two systems share, which on a retrieval ladder is most of it.

Five comparisons across a ladder also means five chances to find something,
so p-values are corrected by Holm's step-down procedure - uniformly more
powerful than Bonferroni at the same family-wise error rate, and valid under
arbitrary dependence, which adjacent ladder rungs certainly have.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

__all__ = ["paired_bootstrap", "holm", "compare_ladder", "PairedResult",
           "per_query_hit", "per_query_rr"]


@dataclass
class PairedResult:
    """One paired comparison, before multiplicity correction."""

    name_a: str
    name_b: str
    n: int
    mean_a: float
    mean_b: float
    diff: float                 # b - a
    ci_low: float
    ci_high: float
    p_value: float              # two-sided, from the bootstrap distribution
    wins: int                   # queries where b beat a
    losses: int
    ties: int

    def to_dict(self) -> dict:
        return {k: (round(v, 6) if isinstance(v, float) else v)
                for k, v in self.__dict__.items()}


def paired_bootstrap(a: Sequence[float], b: Sequence[float],
                     n_boot: int = 10_000, seed: int = 0,
                     name_a: str = "a", name_b: str = "b") -> PairedResult:
    """
    Bootstrap the per-query difference b - a.

    Queries are resampled with replacement and the difference recomputed
    within each resample, so shared query difficulty never enters the
    interval. The p-value is the two-sided fraction of resamples on the
    wrong side of zero, which makes no distributional assumption - relevant
    here because per-query nDCG is bounded, discrete and badly skewed.

    `wins`, `losses` and `ties` are reported alongside because a mean
    difference of +0.02 means something quite different when it comes from
    winning narrowly on 400 queries than from winning hugely on 12.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired comparison needs equal lengths, "
                         f"got {a.shape} and {b.shape}")
    n = a.size
    if n == 0:
        return PairedResult(name_a, name_b, 0, 0, 0, 0, 0, 0, 1.0, 0, 0, 0)

    d = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = d[idx].mean(axis=1)

    obs = float(d.mean())
    # Two-sided: how often does a resample land on the opposite side of zero?
    # Centre the distribution to test the null that the true difference is 0.
    centred = boot - obs
    p = float((np.abs(centred) >= abs(obs)).mean())

    return PairedResult(
        name_a=name_a, name_b=name_b, n=int(n),
        mean_a=float(a.mean()), mean_b=float(b.mean()), diff=obs,
        ci_low=float(np.percentile(boot, 2.5)),
        ci_high=float(np.percentile(boot, 97.5)),
        p_value=min(max(p, 1.0 / n_boot), 1.0),
        wins=int((d > 0).sum()), losses=int((d < 0).sum()),
        ties=int((d == 0).sum()),
    )


def holm(p_values: Sequence[float]) -> list[float]:
    """
    Holm's step-down correction, returning adjusted p-values.

    Sort ascending, multiply the k-th smallest by (m - k), then enforce
    monotonicity. Uniformly more powerful than Bonferroni - it corrects the
    smallest p-value by m and the largest by 1, rather than everything by m -
    while controlling family-wise error at the same level, and it holds under
    arbitrary dependence between the tests. Adjacent rungs of a ladder share
    most of their pipeline, so independence is not available.
    """
    p = np.asarray(p_values, dtype=float)
    m = p.size
    if m == 0:
        return []
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])    # enforce monotonicity
        adj[i] = min(running, 1.0)
    return [float(x) for x in adj]


# --------------------------------------------------------------------------
# per-query metrics the comparison operates on
# --------------------------------------------------------------------------

def per_query_hit(ranked: Sequence[Sequence[str]], gold: Sequence[set],
                  k: int) -> np.ndarray:
    """1 if any relevant document is in the top k, else 0, per query."""
    return np.array([1.0 if any(d in g for d in docs[:k]) else 0.0
                     for docs, g in zip(ranked, gold)], dtype=float)


def per_query_rr(ranked: Sequence[Sequence[str]], gold: Sequence[set]
                 ) -> np.ndarray:
    """
    Reciprocal rank of the first relevant document, per query.

    Continuous where hit@k is binary, so a paired test on it sees
    improvements that merely move a document from rank 7 to rank 2 - which a
    hit@10 comparison registers as nothing at all.
    """
    out = []
    for docs, g in zip(ranked, gold):
        rr = 0.0
        for i, d in enumerate(docs):
            if d in g:
                rr = 1.0 / (i + 1)
                break
        out.append(rr)
    return np.array(out, dtype=float)


# --------------------------------------------------------------------------
# the ladder
# --------------------------------------------------------------------------

def compare_ladder(per_query: dict[str, np.ndarray], order: Sequence[str],
                   metric_name: str = "reciprocal_rank",
                   n_boot: int = 10_000, seed: int = 0) -> dict:
    """
    Adjacent-rung comparisons with paired intervals and Holm correction.

    Only adjacent pairs are tested. Each rung adds exactly one component, so
    the adjacent difference is the one attributable to that component;
    testing every pair would inflate the family without answering a question
    anyone asked.

    `verdict` collapses the result into language the report can use, and it
    is deliberately conservative: a difference whose adjusted p-value clears
    0.05 but whose interval contains zero is called "unclear" rather than
    significant.
    """
    rungs = [r for r in order if r in per_query]
    if len(rungs) < 2:
        return {"metric": metric_name, "comparisons": [],
                "note": "fewer than two systems present"}

    results = []
    for i in range(1, len(rungs)):
        a, b = rungs[i - 1], rungs[i]
        results.append(paired_bootstrap(per_query[a], per_query[b],
                                        n_boot=n_boot, seed=seed,
                                        name_a=a, name_b=b))
    adj = holm([r.p_value for r in results])

    rows = []
    for r, p_adj in zip(results, adj):
        significant = p_adj < 0.05 and (r.ci_low > 0 or r.ci_high < 0)
        rows.append({
            **r.to_dict(),
            "p_holm": round(p_adj, 6),
            "significant": bool(significant),
            "verdict": ("improves" if significant and r.diff > 0 else
                        "degrades" if significant and r.diff < 0 else
                        "unclear"),
        })
    return {
        "metric": metric_name,
        "n_comparisons": len(rows),
        "correction": "holm",
        "comparisons": rows,
        "note": ("paired on the same queries, so shared query difficulty "
                 "cancels; marginal confidence intervals on each rung are "
                 "wider and would hide differences this test can resolve"),
    }
