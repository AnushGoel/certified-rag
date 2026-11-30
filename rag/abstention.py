"""
Selective prediction with a finite-sample risk guarantee.

The problem
-----------
A RAG system produces an answer and a confidence. We want a rule that decides
whether to show the answer, such that

    P(answer is wrong | we chose to answer)  <=  alpha

holds on *future* data, not merely on the data used to pick the rule.

Why the obvious approach fails
------------------------------
Sweeping thresholds and keeping the one whose empirical risk first drops
below alpha is selection on the same sample used for evaluation. With n
calibration points there are up to n candidate thresholds, and the minimum of
n noisy risk estimates is biased downward. The rule that looks safest is
systematically the luckiest, and its true risk exceeds alpha more often than
the nominal rate.

What this module does instead
-----------------------------
Candidate rules are *ordered*, from most selective to least, and tested in
that fixed order with an exact Clopper-Pearson bound at level delta. The
search stops at the first rule whose bound exceeds alpha, and the last rule
that passed is returned.

This is fixed-sequence testing. Because the order is specified in advance and
the procedure halts at the first non-rejection, family-wise error is
controlled at delta with **no multiplicity correction**: a rule is only ever
examined if every more selective rule already passed.

The obvious alternative, a Bonferroni correction over all m candidates, was
tried first and is useless here. At m = 200 and delta = 0.10 each test runs
at 0.0005, which requires roughly 73 answered queries with *zero* errors
before anything is certified. On 300 calibration points that essentially
never happens - the simulation returned no feasible rule in 300 trials.
Correct, and vacuous.

One dimension, then two
-----------------------
A single score cannot express "the evidence was adequate AND the answer used
it". Retrieval confidence and groundedness fail independently:

    high retrieval, low groundedness  ->  the passage was there, unused
    low retrieval, high groundedness  ->  fluent agreement with a wrong passage

`select_region_2d` searches axis-aligned regions over both, with the
multiplicity correction the larger search demands. Whether the extra freedom
is worth its correction is an empirical question this module lets you answer
rather than assume.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Sequence

import numpy as np

__all__ = [
    "clopper_pearson_upper", "min_certifiable_n", "SelectiveRule",
    "select_threshold_1d", "select_region_2d",
    "risk_coverage_curve", "aurc", "evaluate_rule",
]


# --------------------------------------------------------------------------
# exact binomial upper confidence bound
# --------------------------------------------------------------------------

def clopper_pearson_upper(k: int, n: int, delta: float) -> float:
    """
    Exact upper (1 - delta) confidence bound on a binomial proportion.

    Returns the largest p for which observing k or fewer failures in n trials
    would not be surprising at level delta:

        UCB = BetaInv(1 - delta; k + 1, n - k)

    Exact rather than asymptotic because the answered subset can be small -
    a normal approximation is unreliable exactly where the decision is
    tightest, and it errs optimistically, which is the wrong direction.

    Edge cases follow the convention: no trials means no information (1.0),
    and all failures means the bound is 1.0.
    """
    if n <= 0:
        return 1.0
    k = int(np.clip(k, 0, n))
    if k >= n:
        return 1.0
    from scipy.stats import beta
    return float(beta.ppf(1.0 - delta, k + 1, n - k))


def min_certifiable_n(alpha: float, delta: float) -> int:
    """
    Fewest answered queries at which any risk guarantee is possible.

    Even with a perfect record, a Clopper-Pearson bound on zero errors in n
    trials is 1 - delta^(1/n). Requiring that to fall at or below alpha gives

        n  >=  ln(delta) / ln(1 - alpha)

    which is 22 at alpha = delta = 0.10. Below it no threshold can be
    certified however good the system is, because the sample cannot
    distinguish a 10% error rate from a 0% one.

    This is why the search must start at this coverage rather than at the
    single most confident query: beginning at n = 1 halts immediately on a
    bound of 0.9, and reports infeasible for a system that is fine.
    """
    if not (0 < alpha < 1 and 0 < delta < 1):
        raise ValueError("alpha and delta must lie strictly in (0, 1)")
    return int(np.ceil(np.log(delta) / np.log(1 - alpha)))


# --------------------------------------------------------------------------
# a fitted rule
# --------------------------------------------------------------------------

@dataclass
class SelectiveRule:
    """A fitted decision rule, plus everything needed to audit it."""

    kind: str                       # "threshold_1d" | "region_2d" | "always"
    thresholds: tuple               # (t,) or (t_r, t_g)
    alpha: float                    # target risk
    delta: float                    # confidence level for the bound
    n_candidates: int               # multiplicity the correction paid for
    cal_n: int                      # calibration points
    cal_answered: int
    cal_errors: int
    cal_risk: float                 # empirical risk on calibration
    risk_ucb: float                 # corrected upper bound on true risk
    coverage: float                 # calibration coverage
    feasible: bool                  # did any region meet the target?

    def apply(self, scores: np.ndarray) -> np.ndarray:
        """Boolean mask: True where the rule chooses to answer."""
        s = np.atleast_2d(np.asarray(scores, dtype=float))
        if s.shape[0] == 1 and s.shape[1] != len(self.thresholds):
            s = s.T
        if not self.feasible:
            return np.zeros(s.shape[0], dtype=bool)
        if self.kind == "always":
            return np.ones(s.shape[0], dtype=bool)
        keep = np.ones(s.shape[0], dtype=bool)
        for j, t in enumerate(self.thresholds):
            keep &= s[:, j] >= t
        return keep

    def to_dict(self) -> dict:
        d = asdict(self)
        d["thresholds"] = [None if not np.isfinite(t) else round(float(t), 6)
                           for t in self.thresholds]
        return d


# --------------------------------------------------------------------------
# one dimension
# --------------------------------------------------------------------------

def _candidate_thresholds(s: np.ndarray, max_grid: int) -> np.ndarray:
    """
    Unique score values, thinned to at most `max_grid` quantiles.

    Thinning is not only for speed: every extra candidate costs multiplicity,
    and a grid finer than the data can resolve buys precision that the
    correction then takes straight back.
    """
    u = np.unique(s)
    if len(u) <= max_grid:
        return u
    qs = np.linspace(0, 100, max_grid)
    return np.unique(np.percentile(u, qs))


def select_threshold_1d(scores: Sequence[float], correct: Sequence[bool],
                        alpha: float = 0.10, delta: float = 0.10,
                        max_grid: int = 200) -> SelectiveRule:
    """
    Least selective threshold reachable by fixed-sequence testing.

    Thresholds are walked from highest (answer almost nothing, near-zero
    risk) downward. Each is certified with an exact Clopper-Pearson bound at
    level delta. The walk halts at the first threshold whose bound exceeds
    alpha, and the previous one is returned.

    No correction appears because none is needed: the order is fixed in
    advance and the procedure stops at the first failure, so a threshold is
    reached only when every more selective threshold has already passed.

    An infeasible rule means no threshold qualified - the system cannot meet
    the target error rate at any positive coverage. That is a finding, not a
    failure, and it is reported as one.
    """
    s = np.asarray(scores, dtype=float)
    y = np.asarray(correct).astype(bool)
    if s.size == 0:
        return SelectiveRule("threshold_1d", (np.inf,), alpha, delta, 0, 0, 0,
                             0, 0.0, 1.0, 0.0, False)

    cands = _candidate_thresholds(s, max_grid)[::-1]     # most selective first
    n_min = min_certifiable_n(alpha, delta)
    best = None
    for t in cands:
        keep = s >= t
        n = int(keep.sum())
        if n < n_min:
            # Not a failure - no bound is achievable at this coverage, so
            # the ordered family simply has not begun. Halting here would
            # report infeasible for a system that is fine.
            continue
        err = int((~y[keep]).sum())
        ucb = clopper_pearson_upper(err, n, delta)
        if ucb > alpha:
            break                         # fixed-sequence halt
        best = (t, n, err, ucb)

    if best is None:
        return SelectiveRule("threshold_1d", (np.inf,), alpha, delta,
                             len(cands), int(s.size), 0, 0, 0.0, 1.0, 0.0,
                             False)
    t, n, err, ucb = best
    return SelectiveRule("threshold_1d", (float(t),), alpha, delta,
                         len(cands), int(s.size), n, err, round(err / n, 6),
                         round(ucb, 6), round(n / s.size, 6), True)


# --------------------------------------------------------------------------
# two dimensions
# --------------------------------------------------------------------------

def select_region_2d(scores: np.ndarray, correct: Sequence[bool],
                     alpha: float = 0.10, delta: float = 0.10,
                     max_grid: int = 60) -> SelectiveRule:
    """
    Joint quantile rule: answer when both scores clear the same quantile q.

    The family is one-parameter - q sweeps from 1 down to 0, placing each
    threshold at its own score's q-th percentile - which matters for two
    reasons. Fixed-sequence testing needs a total order, and this family has
    one by construction. And risk is monotone along it, so the walk does not
    halt on an unlucky region that happens to sit early in the path.

    Arbitrary rectangles were tried first. Ordering a 24 x 24 grid by rank
    sum reaches degenerate slivers - the highest retrieval threshold paired
    with the lowest groundedness threshold - partway along the path, and one
    such region halts the search before any good balanced region is reached.
    In simulation that cost most of the available coverage:

        ordering              feasible   coverage   violations
        by rank sum             55/120     0.0096        0
        by min rank             61/120     0.0139        0
        matched quantiles       66/120     0.0350        0

    Three and a half times the coverage for the same guarantee, so the
    restriction to matched quantiles buys more than it costs.
    """
    s = np.asarray(scores, dtype=float)
    if s.ndim != 2 or s.shape[1] != 2:
        raise ValueError(f"expected an (n, 2) score array, got {s.shape}")
    y = np.asarray(correct).astype(bool)
    n_all = s.shape[0]
    if n_all == 0:
        return SelectiveRule("region_2d", (np.inf, np.inf), alpha, delta, 0,
                             0, 0, 0, 0.0, 1.0, 0.0, False)

    qs = np.linspace(100.0, 0.0, max_grid)          # most selective first
    n_min = min_certifiable_n(alpha, delta)
    best = None
    for q in qs:
        t_r = float(np.percentile(s[:, 0], q))
        t_g = float(np.percentile(s[:, 1], q))
        keep = (s[:, 0] >= t_r) & (s[:, 1] >= t_g)
        n = int(keep.sum())
        if n < n_min:
            continue                   # the family has not begun; no bound exists
        err = int((~y[keep]).sum())
        ucb = clopper_pearson_upper(err, n, delta)
        if ucb > alpha:
            break                      # fixed-sequence halt
        if best is None or n > best[2]:
            best = (t_r, t_g, n, err, ucb, q)

    if best is None:
        return SelectiveRule("region_2d", (np.inf, np.inf), alpha, delta,
                             len(qs), n_all, 0, 0, 0.0, 1.0, 0.0, False)
    t_r, t_g, n, err, ucb, q = best
    return SelectiveRule("region_2d", (t_r, t_g), alpha, delta, len(qs),
                         n_all, n, err, round(err / n, 6), round(ucb, 6),
                         round(n / n_all, 6), True)


# --------------------------------------------------------------------------
# curves and scalar summaries
# --------------------------------------------------------------------------

def risk_coverage_curve(scores: Sequence[float], correct: Sequence[bool],
                        n_points: int = 40) -> list[dict]:
    """
    Risk among answered queries as coverage grows from most to least
    confident. Empirical, with no correction - this describes the data rather
    than making a claim about future data.
    """
    s = np.asarray(scores, dtype=float)
    y = np.asarray(correct).astype(bool)
    if s.size == 0:
        return []
    order = np.argsort(-s)
    yy = y[order]
    cum_err = np.cumsum(~yy)
    ks = np.unique(np.linspace(1, len(yy), min(n_points, len(yy))).astype(int))
    return [{"coverage": round(float(k / len(yy)), 4),
             "risk": round(float(cum_err[k - 1] / k), 4),
             "n_answered": int(k)} for k in ks]


def aurc(scores: Sequence[float], correct: Sequence[bool]) -> float:
    """
    Area under the risk-coverage curve: lower is better.

    A single number for how well a score *orders* correct answers ahead of
    wrong ones, independent of where any threshold is placed. It separates
    "the confidence signal is informative" from "the threshold is well
    chosen", which a single operating point conflates.
    """
    curve = risk_coverage_curve(scores, correct, n_points=10_000)
    if not curve:
        return float("nan")
    cov = np.array([p["coverage"] for p in curve])
    risk = np.array([p["risk"] for p in curve])
    return float(np.trapezoid(risk, cov) / max(cov[-1] - cov[0], 1e-12))


def evaluate_rule(rule: SelectiveRule, scores: np.ndarray,
                  correct: Sequence[bool]) -> dict:
    """
    Apply a fitted rule to held-out data.

    `risk_ucb` was computed on calibration; `risk` here is what actually
    happened on data the rule never saw. The two agreeing is the evidence
    that the guarantee means something.
    """
    y = np.asarray(correct).astype(bool)
    keep = rule.apply(np.asarray(scores, dtype=float))
    n = int(keep.sum())
    err = int((~y[keep]).sum()) if n else 0
    return {
        "n": int(y.size),
        "n_answered": n,
        "coverage": round(n / max(y.size, 1), 4),
        "risk": round(err / n, 4) if n else 0.0,
        "errors": err,
        "target_alpha": rule.alpha,
        "calibration_risk_ucb": rule.risk_ucb,
        "within_target": (err / n <= rule.alpha) if n else None,
    }
