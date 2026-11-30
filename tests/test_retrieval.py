"""Tests for retrieval maths that fails silently when wrong."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag.retrieval import (SparseBM25, bootstrap_ci, dedupe_to_docs,  # noqa: E402
                           doc_level_metrics, reciprocal_rank_fusion)


def test_bm25_ranks_the_lexical_match_first():
    docs = ["the cost basis of a mutual fund holding",
            "how dividends are taxed in a brokerage account",
            "mortgage amortisation schedule explained"]
    idx, sc = SparseBM25().fit(docs).topk(["mutual fund cost basis"], k=3)
    assert idx[0][0] == 0 and sc[0][0] > sc[0][1]


def test_bm25_idf_flattens_a_ubiquitous_term():
    bm = SparseBM25().fit(["alpha common", "beta common",
                           "gamma common", "delta common"])
    _, flat = bm.topk(["common"], k=4)
    assert float(flat[0].std()) < 1e-5
    _, peaked = bm.topk(["alpha"], k=4)
    assert peaked[0][0] > peaked[0][1]


def test_bm25_length_normalisation():
    """
    Drop the length-normalisation term and this is the only test that fails.
    The rankings stay superficially sensible, which is the problem.
    """
    long = "capital gains " + " ".join(f"filler{i}" for i in range(300))
    idx, _ = SparseBM25().fit([long, "capital gains"]).topk(["capital gains"], k=2)
    assert idx[0][0] == 1


def test_bm25_topk_cannot_exceed_the_corpus():
    idx, _ = SparseBM25().fit(["one two", "three four"]).topk(["one"], k=50)
    assert idx.shape == (1, 2)


def test_bm25_requires_fit_first():
    with pytest.raises(RuntimeError):
        SparseBM25().topk(["x"], k=1)


def test_ndcg_matches_hand_computation():
    perfect = doc_level_metrics([["d1", "d2"]], [{"d1"}], [1, 5])
    assert perfect["recall@1"] == 1.0 and perfect["ndcg@10"] == 1.0
    rank2 = doc_level_metrics([["dX", "d1"]], [{"d1"}], [1, 5])
    assert rank2["recall@1"] == 0.0 and rank2["recall@5"] == 1.0
    assert rank2["ndcg@10"] == round(1 / math.log2(3), 4)
    assert doc_level_metrics([["dX"]], [{"d1"}], [1])["ndcg@10"] == 0.0


def test_two_gold_in_the_top_two_is_ideal():
    m = doc_level_metrics([["d1", "d2", "dX"]], [{"d1", "d2"}], [1, 5])
    assert m["ndcg@10"] == 1.0


def test_sibling_chunks_collapse_to_one_document():
    cd = np.array(["dA", "dA", "dA", "dB", "dC"])
    assert dedupe_to_docs([0, 1, 2, 3, 4], cd, 3) == ["dA", "dB", "dC"]


def test_rrf_rewards_agreement_and_is_symmetric():
    f = reciprocal_rank_fusion([[5, 1, 2], [1, 5, 9]], k=60)
    assert f[1] > f[2] and f[5] > f[9]
    g = reciprocal_rank_fusion([[5, 1], [1, 5]], k=60)
    assert abs(g[1] - g[5]) < 1e-12


def test_bootstrap_ci_brackets_the_mean_and_narrows_with_n():
    rng = np.random.default_rng(0)
    small = bootstrap_ci(rng.normal(0.6, 0.1, 50), 400, seed=1)
    large = bootstrap_ci(rng.normal(0.6, 0.1, 2000), 400, seed=1)
    assert small[0] < 0.6 < small[1] and large[0] < 0.6 < large[1]
    assert (large[1] - large[0]) < (small[1] - small[0])
    assert bootstrap_ci([], 10) == (0.0, 0.0)
