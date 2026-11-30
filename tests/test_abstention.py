"""
Tests for the selective-prediction machinery.

The guarantee this module claims - that the true error rate among answered
queries stays at or below alpha with probability 1 - delta - cannot be checked
by inspecting code. It is checked here by simulation against a distribution
whose true risk is known in closed form, so "true risk" means the real thing
and not a noisy estimate from a finite test set.

    pytest tests/test_abstention.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag.abstention import (  # noqa: E402
    aurc, clopper_pearson_upper, evaluate_rule, min_certifiable_n,
    risk_coverage_curve, select_region_2d, select_threshold_1d,
)


# --------------------------------------------------- binomial bound

def test_clopper_pearson_matches_closed_form():
    """Zero failures in n trials has the exact bound 1 - delta^(1/n)."""
    for n in (1, 5, 10, 50):
        assert clopper_pearson_upper(0, n, 0.05) == pytest.approx(
            1 - 0.05 ** (1 / n), abs=1e-9)


def test_clopper_pearson_edge_cases():
    assert clopper_pearson_upper(0, 0, 0.05) == 1.0      # no data, no info
    assert clopper_pearson_upper(10, 10, 0.05) == 1.0    # all failed
    assert clopper_pearson_upper(-3, 10, 0.05) == clopper_pearson_upper(0, 10, 0.05)


def test_clopper_pearson_monotone_and_shrinking():
    assert all(clopper_pearson_upper(k, 50, 0.1)
               <= clopper_pearson_upper(k + 1, 50, 0.1) for k in range(49))
    # same observed rate, more data, tighter bound
    assert clopper_pearson_upper(1, 20, 0.1) > clopper_pearson_upper(5, 100, 0.1)


# ------------------------------------------- minimum certifiable n

def test_min_certifiable_n_closed_form():
    """
    Below ln(delta)/ln(1-alpha) answered queries, a perfect record still
    cannot certify alpha. Starting the search at n = 1 halts immediately on a
    bound of 1 - delta, which reports infeasible for a healthy system - this
    was a real bug, and this is its regression test.
    """
    assert min_certifiable_n(0.10, 0.10) == 22
    assert min_certifiable_n(0.05, 0.10) == 45
    assert min_certifiable_n(0.20, 0.10) == 11
    # at exactly n_min a clean record must certify; one fewer must not
    for alpha, delta in ((0.10, 0.10), (0.05, 0.10), (0.20, 0.05)):
        n = min_certifiable_n(alpha, delta)
        assert clopper_pearson_upper(0, n, delta) <= alpha
        assert clopper_pearson_upper(0, n - 1, delta) > alpha


def test_min_certifiable_n_rejects_bad_levels():
    for bad in ((0.0, 0.1), (1.0, 0.1), (0.1, 0.0), (0.1, 1.0)):
        with pytest.raises(ValueError):
            min_certifiable_n(*bad)


# ------------------------------------------------ the guarantee

def _trial_1d(rng, n, alpha, delta):
    """
    s ~ U(0,1) and P(correct | s) = s, so the true risk of threshold t is
    E[1 - s | s >= t] = (1 - t) / 2 exactly.
    """
    s = rng.random(n)
    y = rng.random(n) < s
    rule = select_threshold_1d(s, y, alpha, delta)
    return rule, (1.0 - rule.thresholds[0]) / 2.0 if rule.feasible else 0.0


@pytest.mark.parametrize("alpha,delta", [(0.10, 0.10), (0.20, 0.05)])
def test_true_risk_stays_within_target(alpha, delta):
    """
    The headline claim, measured over ALL trials. A trial returning no
    feasible rule answers nothing and cannot violate; conditioning on
    feasibility would be a selection effect and is not what is claimed.
    """
    rng = np.random.default_rng(7)
    N = 400
    violations = sum(_trial_1d(rng, 300, alpha, delta)[1] > alpha
                     for _ in range(N))
    assert violations / N <= delta, (
        f"{violations}/{N} trials exceeded alpha={alpha}; target {delta}")


def test_uncorrected_selection_violates_the_target():
    """
    The reason the correction exists. Picking the threshold whose *empirical*
    risk first drops below alpha is selection on the evaluation sample: the
    minimum of many noisy estimates is biased downward, so the rule that
    looks safest is the luckiest.
    """
    rng = np.random.default_rng(7)
    N, viol = 300, 0
    for _ in range(N):
        s = rng.random(300)
        y = rng.random(300) < s
        best = None
        for t in np.unique(s):
            k = s >= t
            if k.sum() and (~y[k]).mean() <= 0.10 and (best is None or k.sum() > best[1]):
                best = (t, k.sum())
        if best is not None and (1 - best[0]) / 2 > 0.10:
            viol += 1
    assert viol / N > 0.3, "the uncorrected rule should fail badly; it did not"


def test_infeasible_when_the_target_is_unreachable():
    """A system that is wrong half the time cannot reach a 1% error rate."""
    rng = np.random.default_rng(1)
    s = rng.random(400)
    y = rng.random(400) < 0.5          # score carries no information
    rule = select_threshold_1d(s, y, alpha=0.01, delta=0.10)
    assert not rule.feasible
    assert rule.apply(s).sum() == 0, "an infeasible rule must answer nothing"


def test_perfect_system_reaches_full_coverage():
    s = np.linspace(0, 1, 500)
    y = np.ones(500, dtype=bool)
    rule = select_threshold_1d(s, y, alpha=0.10, delta=0.10)
    assert rule.feasible and rule.coverage == pytest.approx(1.0, abs=0.01)


# ------------------------------------------------------ two scores

def test_second_score_helps_when_failures_are_independent():
    """
    With P(correct) = s_r * s_g, thresholding s_r alone cannot push risk
    below 0.5 however much coverage it gives up, because s_g stays
    uncontrolled. This is the RAG situation: evidence present but unused, or
    absent but agreed with.

    A single draw would be a coin flip - the 2D rule is feasible on roughly
    half of them - so the test measures the rate, which is what is claimed.
    """
    rng = np.random.default_rng(3)
    one_r = one_g = two = 0
    N = 24
    for _ in range(N):
        n = 2000
        sr, sg = rng.random(n), rng.random(n)
        y = rng.random(n) < sr * sg
        one_r += select_threshold_1d(sr, y, 0.25, 0.10).feasible
        one_g += select_threshold_1d(sg, y, 0.25, 0.10).feasible
        two += select_region_2d(np.c_[sr, sg], y, 0.25, 0.10).feasible
    assert one_r == 0 and one_g == 0, "a single score cannot reach alpha=0.25 here"
    assert two >= N // 4, f"two scores should often reach it; got {two}/{N}"


def test_2d_guarantee_holds():
    rng = np.random.default_rng(3)
    alpha, delta, N, viol = 0.25, 0.10, 100, 0
    for _ in range(N):
        n = 2000
        sr, sg = rng.random(n), rng.random(n)
        y = rng.random(n) < sr * sg
        r = select_region_2d(np.c_[sr, sg], y, alpha, delta)
        if r.feasible:
            a, b = r.thresholds
            if 1 - ((1 + a) / 2) * ((1 + b) / 2) > alpha:
                viol += 1
    assert viol / N <= delta


def test_2d_rejects_wrong_shaped_input():
    with pytest.raises(ValueError):
        select_region_2d(np.random.rand(10), [True] * 10)
    with pytest.raises(ValueError):
        select_region_2d(np.random.rand(10, 3), [True] * 10)


# --------------------------------------------------- curves

def test_risk_coverage_is_bounded_and_ends_at_the_base_rate():
    rng = np.random.default_rng(0)
    s = rng.random(500)
    y = rng.random(500) < s
    curve = risk_coverage_curve(s, y)
    assert all(0 <= p["risk"] <= 1 for p in curve)
    assert all(0 < p["coverage"] <= 1 for p in curve)
    assert curve[-1]["coverage"] == pytest.approx(1.0, abs=1e-9)
    assert curve[-1]["risk"] == pytest.approx(float((~y).mean()), abs=1e-9)


def test_aurc_rewards_a_better_ordering():
    """
    AURC measures how well a score *orders* correct ahead of wrong,
    independent of where any threshold lands - which separates "the
    confidence signal is informative" from "the threshold is well chosen".
    """
    rng = np.random.default_rng(0)
    n = 1000
    y = rng.random(n) < 0.7
    informative = y + rng.normal(0, 0.3, n)
    useless = rng.random(n)
    assert aurc(informative, y) < aurc(useless, y)


# ------------------------------------------------ applying a rule

def test_evaluate_rule_reports_held_out_behaviour():
    rng = np.random.default_rng(5)
    n = 4000                       # large enough that a rule reliably exists
    s_cal, s_test = rng.random(n), rng.random(n)
    y_cal, y_test = rng.random(n) < s_cal, rng.random(n) < s_test
    rule = select_threshold_1d(s_cal, y_cal, 0.20, 0.10)
    assert rule.feasible, "a 4000-point calibration set should admit a rule"
    out = evaluate_rule(rule, s_test, y_test)
    assert out["n"] == n
    assert 0 <= out["coverage"] <= 1
    assert out["n_answered"] == int(rule.apply(s_test).sum())


def test_rule_serialises_without_losing_infinities():
    rule = select_threshold_1d(np.random.rand(50), np.zeros(50, bool), 0.01, 0.1)
    d = rule.to_dict()
    assert d["feasible"] is False
    assert d["thresholds"][0] is None, "an infinite threshold must survive JSON"
