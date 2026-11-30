"""
Tests for certificates beyond a binary error rate.

Conformal Risk Control guarantees an EXPECTATION, not a probability, so the
check is on the mean over many trials rather than a per-trial violation rate.
Confusing the two is the commonest way to conclude a correct procedure is
broken.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag.abstention import select_threshold_1d  # noqa: E402
from rag.certify import (certify_retrieval_sufficiency, crc_threshold,  # noqa: E402
                         length_group, mondrian_rules, per_query_certificates,
                         score_group)


# ------------------------------------------------- conformal risk control

def test_crc_controls_expected_loss():
    rng = np.random.default_rng(0)
    alpha, N, risks = 0.25, 300, []
    for _ in range(N):
        n = 500
        s_c = rng.random(n); g_c = rng.beta(2 + 6 * s_c, 2)
        s_t = rng.random(n); g_t = rng.beta(2 + 6 * s_t, 2)
        rule = crc_threshold(s_c, 1 - g_c, alpha=alpha)
        if rule.feasible:
            risks.append(float((1 - g_t)[rule.apply(s_t)].sum()) / n)
    assert np.mean(risks) <= alpha, f"E[loss] = {np.mean(risks):.4f} > {alpha}"


def test_crc_finite_sample_term_costs_more_on_small_samples():
    """
    The B/(n+1) term is one hypothetical worst-case test point. At n = 50 it
    alone consumes 0.02 of the budget, so a small calibration set certifies
    strictly less coverage - which is correct, not a defect.
    """
    rng = np.random.default_rng(1)
    big = crc_threshold(rng.random(2000), rng.random(2000) * 0.3, alpha=0.25)
    rng = np.random.default_rng(1)
    small = crc_threshold(rng.random(60), rng.random(60) * 0.3, alpha=0.25)
    assert big.feasible and small.feasible
    assert big.coverage >= small.coverage


def test_crc_risk_is_unconditional_so_low_coverage_buys_compliance():
    """
    Documents a property that is easy to misread as a bug.

    With every answer maximally ungrounded, answering 1 query in 300 still
    gives an average per-query loss of 0.003 - under alpha. The guarantee is
    kept by covering little, not by answering well, because abstentions
    contribute zero to an unconditional risk.

    So `coverage` must always be read beside `cal_risk`. The conditional
    error rate, which this cannot express, is what
    `abstention.select_threshold_1d` controls.
    """
    rule = crc_threshold(np.random.rand(300), np.ones(300), alpha=0.10)
    assert rule.feasible, "a tiny answered set satisfies an unconditional risk"
    assert rule.coverage < 0.15, (
        f"compliance should come from near-zero coverage, got {rule.coverage}")


def test_crc_rejects_mismatched_inputs():
    with pytest.raises(ValueError):
        crc_threshold([0.1, 0.2, 0.3], [0.5])


def test_crc_clips_losses_into_the_bound():
    """A loss outside [0, B] breaks the guarantee silently; clip it."""
    rule = crc_threshold([0.9] * 100, [-5.0] * 100, alpha=0.25)
    assert rule.feasible and rule.cal_risk >= 0


# ------------------------------------------- retrieval sufficiency

def test_retrieval_certificate_tightens_with_more_data():
    rng = np.random.default_rng(1)
    small = certify_retrieval_sufficiency(rng.random(100) < 0.8, k=5)
    large = certify_retrieval_sufficiency(rng.random(4000) < 0.8, k=5)
    assert large.lower_bound > small.lower_bound
    assert large.lower_bound <= large.empirical_rate


def test_retrieval_certificate_is_a_lower_bound():
    """It must never claim more than was observed."""
    rng = np.random.default_rng(2)
    for p in (0.3, 0.6, 0.95):
        c = certify_retrieval_sufficiency(rng.random(500) < p, k=5)
        assert c.lower_bound <= c.empirical_rate


def test_retrieval_certificate_handles_the_empty_case():
    c = certify_retrieval_sufficiency([], k=5)
    assert c.n == 0 and c.lower_bound == 0.0


# ------------------------------------------------------ mondrian

def test_per_group_certificates_beat_a_global_rule_that_cannot_hold():
    """
    When one group is genuinely harder, a single global rule can fail
    outright while the easy group is separately certifiable. Reporting per
    group recovers coverage the global rule cannot reach at all.
    """
    rng = np.random.default_rng(2)
    n = 1200
    grp = np.array(["short"] * (n // 3) + ["long"] * (2 * n // 3))
    s = rng.random(n)
    y = rng.random(n) < np.where(grp == "short", 0.55 * s, s)

    glob = select_threshold_1d(s, y, 0.25, 0.10)
    cert = mondrian_rules(s, y, grp, 0.25, 0.10)
    assert "long" in cert.rules, "the easier group should be certifiable"
    if not glob.feasible:
        assert cert.rules["long"].coverage > 0
    assert any(u["group"] == "short" for u in cert.uncertified) or \
        cert.rules.get("short") is not None


def test_a_group_too_small_to_certify_is_listed_not_hidden():
    """Silently folding it into the global rule is how a guarantee stops
    meaning anything."""
    rng = np.random.default_rng(3)
    s = np.concatenate([rng.random(400), rng.random(5)])
    y = np.concatenate([rng.random(400) < 0.95, np.ones(5, bool)])
    grp = np.array(["big"] * 400 + ["tiny"] * 5)
    cert = mondrian_rules(s, y, grp, 0.25, 0.10)
    assert "tiny" not in cert.rules
    assert any(u["group"] == "tiny" for u in cert.uncertified)
    reason = next(u for u in cert.uncertified if u["group"] == "tiny")["reason"]
    assert str(cert.n_min) in reason


def test_mondrian_answers_nothing_in_an_uncertified_group():
    rng = np.random.default_rng(4)
    s = np.concatenate([rng.random(400), rng.random(5)])
    y = np.concatenate([rng.random(400) < 0.95, np.ones(5, bool)])
    grp = np.array(["big"] * 400 + ["tiny"] * 5)
    cert = mondrian_rules(s, y, grp, 0.25, 0.10)
    keep = cert.apply(s, grp)
    assert keep[grp == "tiny"].sum() == 0


# ---------------------------------------------------- grouping

def test_length_group_splits_on_word_count():
    g = length_group(["a b c", "a b c d e f g h i j k"], short_words=8)
    assert list(g) == ["short", "long"]


def test_score_group_produces_balanced_terciles():
    g = score_group(np.linspace(0, 1, 300), n_groups=3)
    counts = {k: int((g == k).sum()) for k in set(g)}
    assert set(counts) == {"weak", "medium", "strong"}
    assert max(counts.values()) - min(counts.values()) <= 2


# ------------------------------------------------ per-query records

def test_per_query_certificate_carries_its_group_rule():
    rng = np.random.default_rng(5)
    n = 800
    grp = np.array(["long"] * n)
    s = rng.random(n)
    y = rng.random(n) < s
    cert = mondrian_rules(s, y, grp, 0.25, 0.10)
    recs = per_query_certificates([f"q{i}" for i in range(n)], s, grp, cert)
    assert len(recs) == n
    if cert.rules:
        answered = [r for r in recs if r["answered"]]
        assert answered and all(r["certified"] for r in answered)
        assert all("group_threshold" in r for r in answered)


def test_uncertified_group_records_say_why():
    s = np.random.rand(5)
    grp = np.array(["tiny"] * 5)
    cert = mondrian_rules(s, np.ones(5, bool), grp, 0.25, 0.10)
    recs = per_query_certificates([f"q{i}" for i in range(5)], s, grp, cert)
    assert all(not r["certified"] and not r["answered"] for r in recs)
    assert all("reason" in r for r in recs)
