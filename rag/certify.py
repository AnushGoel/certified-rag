"""
Certificates beyond a binary error rate.

`abstention.py` controls P(wrong | answered). Three things that cannot
express, and this module does:

1. **Errors are not equal.** An answer contradicting its cited passage is
   worse than one that merely paraphrases loosely. Conformal Risk Control
   (Angelopoulos et al., 2023) extends the guarantee from a 0/1 error to any
   bounded monotone loss, so expected *ungroundedness* can be certified
   rather than just the fraction wrong.

2. **One global rate hides who pays for it.** A system can be 90% reliable
   overall while being 60% reliable on short queries, because long ones carry
   the average. Mondrian partitioning certifies each group separately, which
   turns "reliable on average" into a claim per group.

3. **Retrieval and generation fail for different reasons.** Certifying that
   the evidence was sufficient is a statement about the retriever, true
   whatever generator consumes it. Reported alongside the end-to-end
   certificate it decomposes the error rather than aggregating it.

All three reuse the Clopper-Pearson bound and the fixed-sequence search from
`abstention.py`; only the loss and the partition change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from rag.abstention import (SelectiveRule, clopper_pearson_upper,
                            min_certifiable_n, select_threshold_1d)

__all__ = [
    "crc_threshold", "CRCRule", "certify_retrieval_sufficiency",
    "RetrievalCertificate", "mondrian_rules", "MondrianCertificate",
    "per_query_certificates", "length_group", "score_group",
]


# ==========================================================================
# 1. conformal risk control on a continuous loss
# ==========================================================================

@dataclass
class CRCRule:
    """A threshold certifying expected loss rather than error rate."""

    threshold: float
    alpha: float
    loss_name: str
    n_cal: int
    cal_risk: float          # the (n/(n+1))R + B/(n+1) quantity at threshold
    coverage: float
    feasible: bool

    def apply(self, scores: Sequence[float]) -> np.ndarray:
        s = np.asarray(scores, dtype=float)
        if not self.feasible:
            return np.zeros(s.shape, dtype=bool)
        return s >= self.threshold

    def to_dict(self) -> dict:
        return {"threshold": None if not np.isfinite(self.threshold)
                else round(float(self.threshold), 6),
                "alpha": self.alpha, "loss": self.loss_name,
                "n_cal": self.n_cal, "cal_risk": round(self.cal_risk, 6),
                "coverage": round(self.coverage, 6), "feasible": self.feasible}


def crc_threshold(scores: Sequence[float], losses: Sequence[float],
                  alpha: float = 0.25, loss_bound: float = 1.0,
                  loss_name: str = "ungroundedness",
                  max_grid: int = 200) -> CRCRule:
    """
    Smallest threshold whose expected per-query loss is certified below alpha.

    The risk controlled is

        L(lambda) = (1/n) sum_i  1[s_i >= lambda] * loss_i

    the average loss contributed per query, with an abstention contributing
    zero. It decreases monotonically as lambda rises, which is what Conformal
    Risk Control requires.

    The guarantee is

        E[ L_test(lambda_hat) ]  <=  alpha

    using the finite-sample adjustment of Angelopoulos et al. (2023):

        lambda_hat = inf { lambda :  (n/(n+1)) * R_n(lambda)
                                     + B/(n+1)  <=  alpha }

    The B/(n+1) term is what makes it exact rather than asymptotic. It is the
    price of one hypothetical worst-case test point, and it is why a small
    calibration set certifies less: at n = 50 and B = 1 it alone consumes
    0.02 of the budget.

    Unlike the binary case this is a statement in expectation, not a
    probability. It is the right shape when the loss is graded - 'the average
    answer is at least 75% grounded' says more than '90% of answers are not
    wrong' when wrongness is a matter of degree.

    **The risk is unconditional, and that matters.** Abstentions contribute
    zero, so a system answering one query in three hundred with a maximally
    ungrounded answer still shows an average loss of 0.003. The guarantee is
    kept by covering little, not by answering well. This is what Conformal
    Risk Control proves and it cannot be strengthened to E[loss | answered]
    without different machinery, so always read `coverage` beside
    `cal_risk` - a certificate at 1% coverage says almost nothing about
    answer quality.

    `abstention.select_threshold_1d` controls the *conditional* error rate
    and is the right tool when coverage must be defended. The two are
    complementary: one bounds how much ungroundedness the system emits in
    total, the other bounds how often an answer it gives is wrong.
    """
    s = np.asarray(scores, dtype=float)
    ell = np.clip(np.asarray(losses, dtype=float), 0.0, loss_bound)
    n = s.size
    if n == 0:
        return CRCRule(np.inf, alpha, loss_name, 0, loss_bound, 0.0, False)
    if ell.size != n:
        raise ValueError(f"scores and losses differ: {n} vs {ell.size}")

    u = np.unique(s)
    if len(u) > max_grid:
        u = np.unique(np.percentile(u, np.linspace(0, 100, max_grid)))
    best = None
    for lam in u[::-1]:                       # most selective first
        keep = s >= lam
        risk = float(ell[keep].sum()) / n     # abstentions contribute zero
        adjusted = (n / (n + 1)) * risk + loss_bound / (n + 1)
        if adjusted > alpha:
            break                             # monotone: no lower lambda works
        best = (float(lam), adjusted, float(keep.mean()))

    if best is None:
        return CRCRule(np.inf, alpha, loss_name, n, loss_bound, 0.0, False)
    lam, adjusted, cov = best
    return CRCRule(lam, alpha, loss_name, n, adjusted, cov, True)


# ==========================================================================
# 2. certifying the evidence, independent of the generator
# ==========================================================================

@dataclass
class RetrievalCertificate:
    """
    A lower bound on how often the retrieved set contained an answer.

    This is a claim about the retriever alone. It holds whatever generator
    consumes the passages, so it travels with the index rather than with the
    model - and reported beside the end-to-end certificate it separates
    "the evidence was missing" from "the evidence was there and unused".
    """

    k: int
    n: int
    hits: int
    empirical_rate: float
    lower_bound: float        # one-sided Clopper-Pearson at level delta
    delta: float
    meets_target: bool | None

    def to_dict(self) -> dict:
        return {k: (round(v, 6) if isinstance(v, float) else v)
                for k, v in self.__dict__.items()}


def certify_retrieval_sufficiency(hit_at_k: Sequence[bool], k: int,
                                  delta: float = 0.10,
                                  target: float | None = None
                                  ) -> RetrievalCertificate:
    """
    With probability 1 - delta, at least `lower_bound` of future queries have
    a relevant passage inside the top k.

    The exact lower bound is the mirror of the upper one used elsewhere:
    `1 - UCB(misses, n, delta)`, where UCB is Clopper-Pearson. Exact rather
    than normal because the interesting regime is a high hit rate, where the
    normal approximation is both inaccurate and optimistic.
    """
    h = np.asarray(hit_at_k).astype(bool)
    n = int(h.size)
    hits = int(h.sum())
    rate = hits / n if n else 0.0
    lower = 1.0 - clopper_pearson_upper(n - hits, n, delta) if n else 0.0
    return RetrievalCertificate(
        k=k, n=n, hits=hits, empirical_rate=rate, lower_bound=float(lower),
        delta=delta, meets_target=(lower >= target) if target is not None else None)


# ==========================================================================
# 3. per-group validity
# ==========================================================================

def length_group(queries: Sequence[str], short_words: int = 8) -> np.ndarray:
    """Short queries are underspecified and retrieve badly; long ones do not."""
    return np.array(["short" if len(str(q).split()) <= short_words else "long"
                     for q in queries])


def score_group(scores: Sequence[float], n_groups: int = 3) -> np.ndarray:
    """Terciles of the retrieval score: weak, medium, strong evidence."""
    s = np.asarray(scores, dtype=float)
    if s.size == 0:
        return np.array([], dtype=object)
    edges = np.percentile(s, np.linspace(0, 100, n_groups + 1)[1:-1])
    names = ["weak", "medium", "strong"][:n_groups] + \
            [f"g{i}" for i in range(3, n_groups)]
    return np.array([names[int(np.searchsorted(edges, v))] for v in s])


@dataclass
class MondrianCertificate:
    """One certified rule per group, with the groups that could not be."""

    rules: dict = field(default_factory=dict)
    uncertified: list = field(default_factory=list)
    alpha: float = 0.25
    delta: float = 0.10
    n_min: int = 0

    def apply(self, scores: Sequence[float], groups: Sequence[str]) -> np.ndarray:
        """Answer only where the query's own group has a certified rule."""
        s = np.asarray(scores, dtype=float)
        g = np.asarray(groups)
        keep = np.zeros(s.shape, dtype=bool)
        for name, rule in self.rules.items():
            m = g == name
            if m.any():
                keep[m] = s[m] >= rule.thresholds[0]
        return keep

    def to_dict(self) -> dict:
        return {"alpha": self.alpha, "delta": self.delta,
                "min_certifiable_n": self.n_min,
                "groups": {k: v.to_dict() for k, v in self.rules.items()},
                "uncertified_groups": self.uncertified}


def mondrian_rules(scores: Sequence[float], correct: Sequence[bool],
                   groups: Sequence[str], alpha: float = 0.25,
                   delta: float = 0.10) -> MondrianCertificate:
    """
    Fit and certify a separate threshold inside each group.

    A single global rule can hold at alpha overall while failing badly on a
    subgroup, because the easy groups carry the average. Certifying per group
    makes the claim conditional on group membership - which is the claim
    anyone deploying the system actually needs.

    The cost is sample size. Each group must independently reach
    `min_certifiable_n`, so a partition that is too fine certifies nothing. A
    group that cannot be certified is listed rather than quietly folded into
    the global rule, because silently falling back is how a guarantee stops
    meaning anything.
    """
    s = np.asarray(scores, dtype=float)
    y = np.asarray(correct).astype(bool)
    g = np.asarray(groups)
    n_min = min_certifiable_n(alpha, delta)

    rules, uncertified = {}, []
    for name in sorted(set(g.tolist())):
        m = g == name
        if int(m.sum()) < n_min:
            uncertified.append({"group": str(name), "n": int(m.sum()),
                                "reason": f"fewer than {n_min} calibration points"})
            continue
        rule = select_threshold_1d(s[m], y[m], alpha, delta)
        if rule.feasible:
            rules[str(name)] = rule
        else:
            uncertified.append({"group": str(name), "n": int(m.sum()),
                                "reason": "no threshold met the target"})
    return MondrianCertificate(rules=rules, uncertified=uncertified,
                               alpha=alpha, delta=delta, n_min=n_min)


# ==========================================================================
# 4. certificates attached to individual answers
# ==========================================================================

def per_query_certificates(query_ids: Sequence[str], scores: Sequence[float],
                           groups: Sequence[str],
                           cert: MondrianCertificate) -> list[dict]:
    """
    One record per query, carrying the certificate that applies to it.

    An aggregate "the system is 90% reliable" cannot answer "what about
    *this* answer?". These records can: each names the group, the threshold
    that group was certified at, and whether this query cleared it.

    Queries in an uncertified group are marked `certified: false` with the
    reason. They are not silently answered under the global rule - a
    certificate that quietly degrades is worse than none, because it is
    believed.
    """
    s = np.asarray(scores, dtype=float)
    g = np.asarray(groups)
    reasons = {u["group"]: u["reason"] for u in cert.uncertified}
    out = []
    for qid, score, grp in zip(query_ids, s, g):
        rule = cert.rules.get(str(grp))
        if rule is None:
            out.append({"query_id": str(qid), "group": str(grp),
                        "score": round(float(score), 6), "answered": False,
                        "certified": False,
                        "reason": reasons.get(str(grp), "group not certified")})
            continue
        answered = bool(score >= rule.thresholds[0])
        out.append({
            "query_id": str(qid), "group": str(grp),
            "score": round(float(score), 6), "answered": answered,
            "certified": True, "alpha": cert.alpha, "delta": cert.delta,
            "group_threshold": round(float(rule.thresholds[0]), 6),
            "group_coverage": rule.coverage,
            "group_risk_ucb": rule.risk_ucb,
        })
    return out
