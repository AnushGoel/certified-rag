"""
Tests for paired comparison and multiplicity correction.

These exist because the alternative - a confidence interval per system and
an eyeball on the overlap - is wrong in the direction that loses findings,
and nothing about it looks wrong.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag.retrieval import bootstrap_ci  # noqa: E402
from rag.stats import (compare_ladder, holm, paired_bootstrap,  # noqa: E402
                       per_query_hit, per_query_rr)


def test_paired_test_finds_what_marginal_intervals_hide():
    """
    The reason this module exists. Query difficulty is shared variance; it
    cancels in the difference and should never enter the comparison.
    """
    rng = np.random.default_rng(0)
    n = 648
    difficulty = rng.normal(0.5, 0.25, n)            # large, SHARED
    a = np.clip(difficulty + rng.normal(0, 0.05, n), 0, 1)
    b = np.clip(a + rng.normal(0.02, 0.04, n), 0, 1)  # small, consistent gain

    lo_a, hi_a = bootstrap_ci(a, 2000, 0)
    lo_b, hi_b = bootstrap_ci(b, 2000, 0)
    assert not (lo_b > hi_a or lo_a > hi_b), "marginal intervals should overlap"

    r = paired_bootstrap(a, b, 5000, 0)
    assert r.ci_low > 0, "paired test should detect the real difference"
    assert (hi_a - lo_a) > 3 * (r.ci_high - r.ci_low), "should be much tighter"


def test_paired_test_does_not_invent_an_effect():
    rng = np.random.default_rng(1)
    x = rng.normal(0.5, 0.2, 648)
    y = x + rng.normal(0, 0.05, 648)                  # no true difference
    r = paired_bootstrap(x, y, 5000, 1)
    assert r.ci_low < 0 < r.ci_high
    assert r.p_value > 0.05


def test_paired_result_records_wins_and_losses():
    """
    A mean difference of +0.02 means something different when it comes from
    winning narrowly on 400 queries than hugely on 12.
    """
    a = np.zeros(100)
    b = np.concatenate([np.ones(70), -np.ones(30)])
    r = paired_bootstrap(a, b, 2000, 0)
    assert r.wins == 70 and r.losses == 30 and r.ties == 0
    assert r.n == 100


def test_paired_bootstrap_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        paired_bootstrap([1, 2, 3], [1, 2])


def test_paired_bootstrap_handles_empty_input():
    r = paired_bootstrap([], [])
    assert r.n == 0 and r.p_value == 1.0


def test_holm_is_never_looser_than_bonferroni():
    ps = [0.001, 0.012, 0.04, 0.3]
    h = holm(ps)
    bonf = [min(p * len(ps), 1.0) for p in ps]
    assert all(a <= b + 1e-12 for a, b in zip(h, bonf))
    assert h[0] == pytest.approx(0.004)      # smallest corrected by m
    assert h[3] == pytest.approx(0.3)        # largest corrected by 1


def test_holm_is_monotone_in_the_raw_p_values():
    ps = [0.001, 0.012, 0.04, 0.3]
    h = holm(ps)
    for i in range(len(ps)):
        for j in range(len(ps)):
            if ps[i] <= ps[j]:
                assert h[i] <= h[j] + 1e-12


def test_holm_edge_cases():
    assert holm([]) == []
    assert holm([0.5]) == [0.5]
    assert all(x == 1.0 for x in holm([0.9, 0.95]))


def test_reciprocal_rank_is_more_sensitive_than_hit_at_k():
    """
    Moving a relevant document from rank 7 to rank 2 is a real improvement
    that hit@10 scores as exactly zero change.
    """
    before = [["x", "x", "x", "x", "x", "x", "gold"]]
    after = [["x", "gold", "x", "x", "x", "x", "x"]]
    gold = [{"gold"}]
    assert per_query_hit(before, gold, 10) == per_query_hit(after, gold, 10)
    assert per_query_rr(after, gold)[0] > per_query_rr(before, gold)[0]
    assert per_query_rr(after, gold)[0] == pytest.approx(0.5)


def test_reciprocal_rank_is_zero_when_nothing_relevant_is_found():
    assert per_query_rr([["a", "b"]], [{"gold"}])[0] == 0.0


def test_compare_ladder_only_tests_adjacent_rungs():
    """
    Each rung adds one component, so the adjacent difference is the one
    attributable to it. Testing all pairs inflates the family without
    answering a question anyone asked.
    """
    rng = np.random.default_rng(0)
    base = rng.random(300)
    per_q = {"a": base, "b": base + 0.05, "c": base + 0.10}
    out = compare_ladder(per_q, ["a", "b", "c"], n_boot=1000)
    assert out["n_comparisons"] == 2
    assert [c["name_a"] for c in out["comparisons"]] == ["a", "b"]
    assert all(c["verdict"] == "improves" for c in out["comparisons"])
    assert out["correction"] == "holm"


def test_compare_ladder_reports_a_degradation():
    rng = np.random.default_rng(0)
    base = rng.random(300)
    out = compare_ladder({"a": base, "b": base - 0.08}, ["a", "b"], n_boot=1000)
    assert out["comparisons"][0]["verdict"] == "degrades"


def test_compare_ladder_skips_missing_systems():
    out = compare_ladder({"a": np.random.rand(10)}, ["a", "b"], n_boot=100)
    assert out["comparisons"] == []
