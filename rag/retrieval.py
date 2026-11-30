"""
Sparse retrieval, rank fusion, and evaluation metrics.

No torch here: BM25 and the metrics are pure numpy, so the report notebook
can recompute anything it needs without a GPU.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

__all__ = ["SparseBM25", "reciprocal_rank_fusion", "dedupe_to_docs",
           "doc_level_metrics", "bootstrap_ci"]


class SparseBM25:
    """
    BM25 over a sparse term-document matrix.

        score(q, d) = sum_{t in q} idf(t) * tf(t,d)(k1+1)
                                   / (tf(t,d) + k1(1 - b + b|d|/avgdl))

    The weighting is applied once to the matrix data, so a query is a single
    sparse matmul. This is the TF-IDF weighting of Lab 3 with term saturation
    and length normalisation added - written out rather than imported, which
    keeps the dependency surface small and makes the behaviour testable.

    Measured: fits 78,423 chunks in 7.3 s, scores 5,497 queries in 13 s.
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b, self.vec, self.W = k1, b, None, None

    def fit(self, texts: Iterable[str]) -> "SparseBM25":
        from sklearn.feature_extraction.text import CountVectorizer
        self.vec = CountVectorizer(lowercase=True, dtype=np.float32,
                                   token_pattern=r"(?u)\b\w\w+\b")
        X = self.vec.fit_transform(texts).tocsr()
        n = X.shape[0]
        dl = np.asarray(X.sum(axis=1)).ravel()
        avgdl = float(dl.mean()) if n else 1.0
        df = np.diff(X.tocsc().indptr).astype(np.float32)
        idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(X.indptr))
        norm = self.k1 * (1.0 - self.b + self.b * dl[rows] / max(avgdl, 1e-9))
        X.data = (idf[X.indices] * X.data * (self.k1 + 1.0)
                  / (X.data + norm)).astype(np.float32)
        self.W = X.T.tocsr()                 # (vocab, docs)
        return self

    def topk(self, queries: list[str], k: int, batch: int = 256):
        if self.W is None:
            raise RuntimeError("call fit() first")
        n_docs = self.W.shape[1]
        k = min(k, n_docs)
        idx = np.empty((len(queries), k), dtype=np.int32)
        sc = np.empty((len(queries), k), dtype=np.float32)
        for lo in range(0, len(queries), batch):
            Q = self.vec.transform(queries[lo:lo + batch])
            S = np.asarray((Q @ self.W).todense(), dtype=np.float32)
            part = np.argpartition(-S, kth=k - 1, axis=1)[:, :k]
            ps = np.take_along_axis(S, part, axis=1)
            order = np.argsort(-ps, axis=1)
            idx[lo:lo + Q.shape[0]] = np.take_along_axis(part, order, axis=1)
            sc[lo:lo + Q.shape[0]] = np.take_along_axis(ps, order, axis=1)
        return idx, sc


def reciprocal_rank_fusion(rank_lists: list[Sequence[int]], k: int = 60
                           ) -> dict[int, float]:
    """
    Fuse ranked lists by rank rather than by score.

    BM25 scores and cosine similarities live on incomparable scales, and any
    normalisation between them is a free parameter nobody can justify.
    Fusing by rank sidesteps it and is robust to one system producing
    outliers.
    """
    out: dict[int, float] = {}
    for lst in rank_lists:
        for rank, idx in enumerate(lst):
            out[int(idx)] = out.get(int(idx), 0.0) + 1.0 / (k + rank + 1)
    return out


def dedupe_to_docs(order: Sequence[int], chunk_docs: np.ndarray, k: int
                   ) -> list[str]:
    """
    Collapse a chunk ranking to a document ranking, keeping first occurrence.

    Relevance is judged per document. Counting chunk hits inflates recall on
    exactly the documents that split into several chunks - 22% of this
    corpus - so the collapse has to happen before scoring, not after.
    """
    seen, docs = set(), []
    for i in order:
        d = chunk_docs[int(i)]
        if d not in seen:
            seen.add(d)
            docs.append(d)
        if len(docs) >= k:
            break
    return docs


def doc_level_metrics(ranked: list[list[str]], gold: list[set],
                      ks: Sequence[int]) -> dict[str, float]:
    """Recall@k for each k, plus nDCG@10 with an ideal-DCG denominator."""
    hits = {k: 0.0 for k in ks}
    ndcg = 0.0
    for docs, g in zip(ranked, gold):
        rel = [1.0 if d in g else 0.0 for d in docs]
        for k in ks:
            if any(rel[:k]):
                hits[k] += 1
        dcg = sum(x / math.log2(i + 2) for i, x in enumerate(rel[:10]))
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(g), 10)))
        ndcg += dcg / idcg if idcg else 0.0
    n = max(len(gold), 1)
    out = {f"recall@{k}": round(hits[k] / n, 4) for k in ks}
    out["ndcg@10"] = round(ndcg / n, 4)
    return out


def bootstrap_ci(values: Sequence[float], n_boot: int = 1000, seed: int = 0
                 ) -> tuple[float, float]:
    """Percentile bootstrap interval for a mean."""
    v = np.asarray(values, dtype=float)
    if not v.size:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, v.size), replace=True).mean(axis=1)
    return (round(float(np.percentile(means, 2.5)), 4),
            round(float(np.percentile(means, 97.5)), 4))
