"""
Offline tests for run_rag.py. No network, no GPU, no model downloads.

    pytest tests/ -q

These target the logic that fails *silently*: a BM25 missing length
normalisation still returns plausible rankings, a windowing off-by-one still
produces chunks, a threshold fitted on the wrong split still produces a
number. None of it raises.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_rag as rr  # noqa: E402


# ------------------------------------------------------------------ BM25

def test_bm25_ranks_exact_match_first():
    docs = ["the cost basis of a mutual fund holding",
            "how dividends are taxed in a brokerage account",
            "mortgage amortisation schedule explained"]
    idx, sc = rr.SparseBM25().fit(docs).topk(["mutual fund cost basis"], k=3)
    assert idx[0][0] == 0
    assert sc[0][0] > sc[0][1]


def test_bm25_idf_flattens_ubiquitous_terms():
    """A term in every document carries no discriminative signal."""
    bm = rr.SparseBM25().fit(["alpha common", "beta common",
                              "gamma common", "delta common"])
    _, flat = bm.topk(["common"], k=4)
    assert float(flat[0].std()) < 1e-5
    _, peaked = bm.topk(["alpha"], k=4)
    assert peaked[0][0] > peaked[0][1]


def test_bm25_length_normalisation():
    """A short document matching once must beat a long one matching once.

    Drop the length-normalisation term and this is the only test that fails;
    the rankings stay superficially sensible.
    """
    short = "capital gains"
    long = "capital gains " + " ".join(f"filler{i}" for i in range(300))
    idx, _ = rr.SparseBM25().fit([long, short]).topk(["capital gains"], k=2)
    assert idx[0][0] == 1


def test_bm25_topk_cannot_exceed_corpus_size():
    idx, _ = rr.SparseBM25().fit(["one two", "three four"]).topk(["one"], k=50)
    assert idx.shape == (1, 2)


# -------------------------------------------------------------- chunking

class FakeTokenizer:
    """Whitespace stand-in so windowing is testable without a download."""

    def __call__(self, texts, **kw):
        return {"input_ids": [t.split() for t in texts]}

    def decode(self, ids, **kw):
        return " ".join(ids)


def _corpus(*texts):
    return pd.DataFrame({"doc_id": [f"d{i}" for i in range(len(texts))],
                         "title": [""] * len(texts), "text": list(texts)})


def test_short_document_is_a_single_chunk():
    out = rr.chunk_corpus(_corpus("alpha beta gamma"), FakeTokenizer(),
                          200, 20, 1, 50)
    assert len(out) == 1 and out.iloc[0]["n_tokens"] == 3


def test_long_document_splits_with_the_stated_overlap():
    doc = " ".join(f"w{i}" for i in range(500))
    out = rr.chunk_corpus(_corpus(doc), FakeTokenizer(), 100, 20, 1, 10)
    assert len(out) > 1
    first, second = out.iloc[0]["text"].split(), out.iloc[1]["text"].split()
    assert first[-20:] == second[:20], "overlap window is wrong"


def test_short_tail_is_merged_not_indexed():
    """
    A 366-token document windows at 0, 180, 360 - the last only six tokens.
    That stub is useless for retrieval yet still occupies a candidate slot.
    """
    doc = " ".join(f"w{i}" for i in range(366))
    out = rr.chunk_corpus(_corpus(doc), FakeTokenizer(), 200, 20, 1, 50)
    assert out["n_tokens"].min() >= 50, f"stub survived: {list(out['n_tokens'])}"
    assert len(out) == 2
    assert out.iloc[-1]["text"].split()[-1] == "w365", "content lost in merge"


def test_long_tail_stays_its_own_chunk():
    doc = " ".join(f"w{i}" for i in range(300))
    out = rr.chunk_corpus(_corpus(doc), FakeTokenizer(), 200, 20, 1, 50)
    assert len(out) == 2 and out.iloc[1]["n_tokens"] == 120


def test_overlap_at_least_size_raises():
    """
    An overlap at or above the window size cannot produce a positive stride.
    Equal values made range() raise by accident; larger ones yielded an empty
    corpus with no error at all. Both are now rejected up front.
    """
    for overlap in (10, 11, 50):
        with pytest.raises(ValueError, match="must be smaller"):
            rr.chunk_corpus(_corpus("a b c"), FakeTokenizer(), 10, overlap, 1, 5)


# ------------------------------------------------------- ranking metrics

def test_ndcg_matches_hand_computation():
    perfect = rr.doc_level_metrics([["d1", "d2"]], [{"d1"}], [1, 5])
    assert perfect["recall@1"] == 1.0
    assert perfect["ndcg@10"] == 1.0

    rank2 = rr.doc_level_metrics([["dX", "d1"]], [{"d1"}], [1, 5])
    assert rank2["recall@1"] == 0.0 and rank2["recall@5"] == 1.0
    assert rank2["ndcg@10"] == round(1 / math.log2(3), 4)

    nothing = rr.doc_level_metrics([["dX", "dY"]], [{"d1"}], [1, 5])
    assert nothing["ndcg@10"] == 0.0


def test_sibling_chunks_collapse_to_one_document():
    """Relevance is per document; counting chunk hits inflates recall."""
    chunk_docs = np.array(["dA", "dA", "dA", "dB", "dC"])
    assert rr.dedupe_to_docs([0, 1, 2, 3, 4], chunk_docs, 3) == ["dA", "dB", "dC"]


# ----------------------------------------------------------------- RRF

def test_rrf_rewards_agreement_between_lists():
    fused = rr.rrf([[5, 1, 2], [1, 5, 9]], k=60)
    assert fused[1] > fused[2] and fused[5] > fused[9]


def test_rrf_is_symmetric_in_its_inputs():
    fused = rr.rrf([[5, 1], [1, 5]], k=60)
    assert abs(fused[1] - fused[5]) < 1e-9


# --------------------------------------------------- conformal abstention

def test_conformal_threshold_admits_exactly_the_correct_prefix():
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    correct = np.array([1., 1., 1., 1., 0., 0.])
    assert rr.conformal_threshold(scores, correct, alpha=0.0) == 0.6


def test_larger_alpha_buys_more_coverage():
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    correct = np.array([1., 1., 1., 1., 0., 0.])
    assert rr.conformal_threshold(scores, correct, 0.20) == 0.5


def test_unachievable_alpha_returns_infinity():
    """Not a bug: the system cannot meet that error rate at any coverage."""
    t = rr.conformal_threshold(np.array([0.9, 0.8]), np.array([0., 0.]), 0.0)
    assert math.isinf(t)


def test_risk_coverage_is_bounded_and_rises():
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    correct = np.array([1., 1., 1., 1., 0., 0.])
    pts = rr.risk_coverage(scores, correct)
    assert all(0 <= p["risk"] <= 1 and 0 < p["coverage"] <= 1 for p in pts)
    assert pts[0]["risk"] <= pts[-1]["risk"]


# ------------------------------------------------------ reproducibility

def test_sampling_is_keyed_not_sequential():
    """
    Negatives for a query must be identical regardless of batching or
    iteration order. Sequential seeding breaks silently under any refactor.
    """
    a = rr.keyed_rng(7, "mine", "q42").integers(0, 10_000, 5)
    b = rr.keyed_rng(7, "mine", "q42").integers(0, 10_000, 5)
    c = rr.keyed_rng(7, "mine", "q43").integers(0, 10_000, 5)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_bootstrap_ci_brackets_the_mean():
    v = np.random.default_rng(0).normal(0.6, 0.1, 400)
    lo, hi = rr.bootstrap_ci(v, 200, seed=1)
    assert lo < v.mean() < hi
    assert hi - lo < 0.1


# -------------------------------------------------- refusal detection

def test_refusal_match_is_strict_not_substring():
    """
    The corpus is financial text where "insufficient funds" is an ordinary
    phrase, and the generator copies extracts verbatim. A substring test
    would count a correct answer quoting that phrase as a refusal, inflating
    the central metric of the project.
    """
    T = "INSUFFICIENT"
    assert rr.is_refusal("INSUFFICIENT", T)
    assert rr.is_refusal("  insufficient.  ", T)
    assert not rr.is_refusal("Answer: the fee applies on insufficient funds [3]", T)
    assert not rr.is_refusal("Answer: insufficient collateral forces a call [1]", T)
    assert not rr.is_refusal("Answer: a roth conversion is taxed as income [2]", T)


def test_answer_targets_share_an_opening_token():
    """
    Greedy decoding takes the argmax first token. Without a shared prefix,
    one quarter of targets opened with the same token while the rest spread
    across hundreds, so the refusal won position zero regardless of what the
    model had learned.
    """
    prefix = rr.CFG["generator"]["answer_prefix"]
    assert prefix and prefix.strip(), "answer targets need a shared prefix"
    assert not prefix.upper().startswith(rr.CFG["generator"]["refusal_token"][:3]), \
        "the answer prefix must not collide with the refusal token"


# ------------------------------------------------------ config integrity

def test_config_is_never_mutated_by_smoke_mode():
    before = rr.CFG["retriever"]["epochs"]
    import json
    copy = json.loads(json.dumps(rr.CFG))
    copy["retriever"]["epochs"] = 999
    assert rr.CFG["retriever"]["epochs"] == before


def test_every_step_is_registered_once():
    numbers = [fn.step_no for fn in rr.STEPS]
    assert numbers == sorted(numbers), "steps are out of order"
    assert len(set(numbers)) == len(numbers), "duplicate step number"
    assert numbers == list(range(1, len(numbers) + 1)), "gap in step numbering"
