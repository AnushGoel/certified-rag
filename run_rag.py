#!/usr/bin/env python3
"""
run_rag.py - the whole pipeline in one file.

    python run_rag.py                      # run everything, skip finished steps
    python run_rag.py --smoke              # small end-to-end check, ~4 min
    python run_rag.py --only 4             # just step 4
    python run_rag.py --from 4             # step 4 onward
    python run_rag.py --force              # ignore .done markers

Steps                                                     approx. on an L4
-----                                                     ----------------
     1 data        fetch FiQA + NFCorpus, chunk, BM25 negatives        2 min
     2 retriever1  contrastive fine-tune of bge-base                  50 min
     3 remine      re-mine negatives with the trained retriever        8 min
     4 retriever2  second round on genuinely confusable negatives     50 min
     5 index       embed the corpus, build the BM25 index              6 min
     6 reranker    train the cross-encoder on mined negatives         45 min
     7 retrieve    run the ablation ladder over the test queries      12 min
     8 gentrain    LoRA the generator to cite a passage or refuse     90 min
     9 generate    answer the test and null-control queries           30 min
    10 analyse     groundedness, calibration, abstention, failures      6 min
    11 report      write results/ for the notebook                     1 min
    12 certify     all certificates, guards and robustness figures      2 min

Round 2 exists because round 1 alone made the retriever *worse* than its own
public checkpoint: in-batch accuracy was already far above chance at step 25,
so BM25 negatives posed a problem the model had solved before training began.
Negatives mined with the trained model are the ones it actually confuses.

Everything lands in one output directory. Point it at Google Drive and the
run survives a dead session: each step writes `<name>.done` when it finishes,
and a re-run skips what is already there. There is no separate upload step to
forget.

Nothing here depends on an earlier step having run *in this session* - only on
its files existing. A step that failed leaves no marker, so the next run
redoes it rather than building on a half-written artefact.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import math
import os
import re
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# configuration - everything tunable lives here
# --------------------------------------------------------------------------

CFG = {
    "seed": 20261129,

    "data": {
        "dataset": "fiqa",
        "null_dataset": "nfcorpus",
        "null_n": 200,
        # In-domain unanswerable control. Real test queries whose relevant
        # documents are masked out of retrieval, so they are phrased like
        # every other query and drawn from the same distribution - unlike
        # the out-of-domain control, which is unanswerable AND off-topic and
        # therefore trivially refusable. One is a floor; this is a bound.
        "ablated_n": 150,
        "chunk_tokens": 200,
        "chunk_overlap": 20,
        "min_chunk_chars": 20,
        "min_chunk_tokens": 50,
    },
    "bm25": {"k1": 1.2, "b": 0.75, "top_k": 100, "skip_top": 3,
             "negatives_per_query": 16, "max_query_terms": 64},

    "retriever": {
        # bge-base is 109M against bge-small's 33M. Three times the compute
        # per step, and a meaningfully stronger starting point.
        "base_model": "BAAI/bge-base-en-v1.5",
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "passage_prefix": "",
        "max_seq_length": 256,
        "batch_size": 48,           # in-batch negatives scale with this
        "epochs": 2,
        # Round 1 at 2e-5 on bge-small made the model WORSE than its own
        # checkpoint: in-batch accuracy was already 0.53 at step 25 against a
        # 1/96 chance rate, so the objective taught nothing while the rate
        # eroded a converged model. Lower it, and make the task harder.
        "lr": 8.0e-6,
        "warmup_ratio": 0.1,
        "weight_decay": 0.01,
        "temperature": 0.04,
        "grad_clip": 1.0,
        "max_positives_per_query": 6,
        "negatives_per_anchor": 4,  # explicit hard negatives, on top of in-batch
        "patience": 1,
        "save_every_steps": 100,
        # recall@20 ties easily once a strong retriever is already near
        # ceiling, and a tie counts as "no improvement" for early stopping.
        # nDCG@10 is rank-sensitive and separates where recall cannot.
        "eval_metric": "ndcg@10",
        "dev_corpus_size": 20000,
        "encode_batch": 192,
        # Round 2 trains on negatives the *trained* model confuses, which is
        # the standard remedy when BM25 negatives prove too easy.
        "round2": {"lr": 5.0e-6, "epochs": 2},
    },

    "remine": {
        # Skip the top hits: in a corpus where ~3% is judged, the passages a
        # good retriever ranks first are disproportionately unlabelled
        # positives, and training against them injects false supervision.
        "depth": 120,
        "skip_top": 15,
        "negatives_per_query": 16,
    },

    "reranker": {
        "model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "max_seq_length": 256,
        "batch_size": 64,
        "train": True,
        "lr": 1.0e-5,
        "epochs": 2,
        "negatives_per_query": 6,
        "warmup_ratio": 0.1,
        "save_every_steps": 200,
    },

    "generator": {
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "max_new_tokens": 96,
        "batch_size": 8,
        "passages": 5,
        "max_passage_chars": 650,
        "refusal_token": "INSUFFICIENT",
        "train": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        # 1e-4 over a few hundred steps drove the adapter to a degenerate
        # solution. Halved, with longer warmup.
        "lr": 5.0e-5,
        "warmup_ratio": 0.15,
        "epochs": 1,
        "train_batch_size": 2,
        "grad_accum": 8,
        "max_seq_length": 1024,
        "max_examples": 6000,
        # Share of training examples built with NO relevant passage in
        # context, where the target is the refusal. Without these the model
        # never learns to decline, and abstention stays a prompt trick.
        "unanswerable_fraction": 0.25,
        "answer_words": 25,
        "answer_prefix": "Answer: ",
        # Share of context slots filled with re-mined hard negatives. The
        # rest are ordinary corpus chunks, which is closer to what survives
        # reranking. At 1.0 the training context is harder than anything the
        # model meets at inference, and it learns to refuse unconditionally.
        "hard_distractor_fraction": 0.4,
        # A model that refuses everything scores perfectly on safety and is
        # useless. Above this rate the run reports collapse rather than
        # pretending the abstention layer is working.
        "collapse_threshold": 0.90,
        "base_probe_queries": 24,
        "save_every_steps": 150,
    },

    "nli": {
        "model": "cross-encoder/nli-deberta-v3-small",
        "batch_size": 64,
    },

    "retrieval": {"candidates": 50, "rrf_k": 60, "ks": [1, 5, 10, 20, 50],
                  # Equal-weight RRF lost to dense alone in every smoke run
                  # (0.677 -> 0.547). Fitting one weight on dev turns that
                  # from an unexplained negative into a measured curve.
                  "fit_fusion_weight": True,
                  "fusion_weight_grid": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5,
                                         0.6, 0.7, 0.8, 0.9, 1.0]},

    "robustness": {
        # Conformal validity assumes calibration and test queries are
        # exchangeable. Real ones contain typos and negations. Perturbed
        # queries go back through retrieval and the refusal margin, but not
        # generation: the question is whether the abstention rule still
        # behaves, and that needs the rule's inputs rather than an answer.
        "enabled": True,
        "n_queries": 100,
        "kinds": ["typos", "negation", "entity_swap", "distractor",
                  "truncation"],
    },

    "stats": {"n_boot": 10000, "paired_metric": "reciprocal_rank"},

    "eval": {
        "calibration_fraction": 0.5,
        "target_alpha": 0.10,
        "bootstrap": 1000,
    },

    "smoke": {"corpus_docs": 3000, "train_queries": 200, "test_queries": 40,
              "null_n": 20, "ablated_n": 15, "triples": 400, "epochs": 1,
              "dev_corpus_size": 4000, "rerank_pairs": 600,
              "gen_examples": 400, "gen_grad_accum": 4,
              "robustness_queries": 12},
}

BEIR_ZIP = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"

# Set before torch is imported anywhere. Contrastive batches allocate and free
# large activation blocks every step, which fragments the caching allocator -
# an OOM can fire with gigabytes nominally free.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


# --------------------------------------------------------------------------
# hardware profiles
# --------------------------------------------------------------------------
#
# Memory per training step scales with batch * (2 + negatives_per_anchor):
# every anchor carries its query, its positive, and its hard negatives, and
# all of them hold activations until the backward pass. At batch 48 with 4
# negatives that is 288 sequences of 256 tokens through a 768-hidden encoder,
# which is roughly 14 GB - more than a T4 has.
#
# Rather than pick one number and hope, scale the heavy knobs to the card.

PROFILES = {
    "small": {   # ≤16 GB — T4, V100
        "retriever": {"batch_size": 32, "negatives_per_anchor": 2,
                      "encode_batch": 128},
        "reranker": {"batch_size": 32},
        "generator": {"model": "Qwen/Qwen2.5-0.5B-Instruct",
                      "train_batch_size": 1, "grad_accum": 16,
                      "batch_size": 4},
        "nli": {"batch_size": 32},
    },
    "large": {   # >16 GB — L4, A100
        "retriever": {"batch_size": 48, "negatives_per_anchor": 4,
                      "encode_batch": 192},
        "reranker": {"batch_size": 64},
        "generator": {"model": "Qwen/Qwen2.5-1.5B-Instruct",
                      "train_batch_size": 2, "grad_accum": 8,
                      "batch_size": 8},
        "nli": {"batch_size": 64},
    },
}


def apply_profile(cfg: dict, total_gb: float) -> str:
    """Scale the memory-bound settings to the detected GPU."""
    name = "small" if total_gb <= 17 else "large"
    for section, values in PROFILES[name].items():
        cfg[section].update(values)
    return name


# --------------------------------------------------------------------------
# plumbing
# --------------------------------------------------------------------------

def log(msg: str, *a: Any) -> None:
    print(f"{time.strftime('%H:%M:%S')}  {msg % a if a else msg}", flush=True)


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if "torch" in sys.modules:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def keyed_rng(seed: int, *keys: str):
    """RNG derived from a key, so results do not depend on iteration order."""
    import hashlib
    d = hashlib.sha256("|".join((str(seed), *keys)).encode()).digest()
    return np.random.default_rng(int.from_bytes(d[:8], "little"))


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if str(path).endswith(".gz") else open
    n = 0
    with opener(path, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def describe(v: Sequence[float]) -> dict:
    a = np.asarray(v, dtype=float)
    if not a.size:
        return {}
    return {"n": int(a.size), "mean": round(float(a.mean()), 2),
            "std": round(float(a.std()), 2), "min": round(float(a.min()), 2),
            "p50": round(float(np.percentile(a, 50)), 2),
            "p95": round(float(np.percentile(a, 95)), 2),
            "max": round(float(a.max()), 2)}


@dataclass
class Run:
    out: Path
    cfg: dict
    smoke: bool = False
    force: bool = False
    device: str = "cpu"
    timings: dict = field(default_factory=dict)

    def done_marker(self, step: str) -> Path:
        return self.out / f"_{step}.done"

    def is_done(self, step: str) -> bool:
        return self.done_marker(step).exists() and not self.force

    def mark(self, step: str, info: dict) -> None:
        self.done_marker(step).write_text(json.dumps(info, indent=2))

    def path(self, *parts: str) -> Path:
        p = self.out.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


def step(n: int, name: str):
    """Skip a finished step; time and mark a successful one; leave no marker
    on failure so the next run redoes it rather than trusting it."""
    def deco(fn: Callable[[Run], dict]):
        def wrapped(r: Run) -> None:
            key = f"{n}_{name}"
            if r.is_done(key):
                log("step %d %-10s SKIP (already done)", n, name)
                return
            log("step %d %-10s start", n, name)
            t0 = time.time()
            info = fn(r) or {}
            dt = time.time() - t0
            r.timings[key] = round(dt, 1)
            info["elapsed_sec"] = round(dt, 1)
            r.mark(key, info)
            log("step %d %-10s done in %.0fs  %s", n, name, dt,
                {k: v for k, v in info.items() if k != "elapsed_sec"})
        wrapped.step_no, wrapped.step_name = n, name
        return wrapped
    return deco


# ==========================================================================
# STEP 1 - data
# ==========================================================================

def _load_beir(name: str, cache: Path) -> dict[str, pd.DataFrame]:
    import urllib.request
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / f"{name}.zip"
    if not dest.exists():
        log("  downloading %s", BEIR_ZIP.format(name=name))
        with urllib.request.urlopen(BEIR_ZIP.format(name=name), timeout=180) as rsp:
            dest.write_bytes(rsp.read())
    with zipfile.ZipFile(dest) as zf:
        names = zf.namelist()

        def jsonl(suffix: str) -> pd.DataFrame:
            hit = [n for n in names if n.endswith(suffix)][0]
            with zf.open(hit) as fh:
                return pd.read_json(io.BytesIO(fh.read()), lines=True)

        corpus, queries = jsonl("corpus.jsonl"), jsonl("queries.jsonl")
        qrels = []
        for m in [n for n in names if "/qrels/" in n and n.endswith(".tsv")]:
            with zf.open(m) as fh:
                df = pd.read_csv(fh, sep="\t")
            df.columns = [c.strip() for c in df.columns]
            df = df.rename(columns={"query-id": "query_id", "corpus-id": "doc_id"})
            df["split"] = Path(m).stem
            qrels.append(df)
        qrels = pd.concat(qrels, ignore_index=True)

    corpus = corpus.rename(columns={"_id": "doc_id"})
    queries = queries.rename(columns={"_id": "query_id"})
    corpus["doc_id"] = corpus["doc_id"].astype(str)
    queries["query_id"] = queries["query_id"].astype(str)
    qrels["query_id"] = qrels["query_id"].astype(str)
    qrels["doc_id"] = qrels["doc_id"].astype(str)
    qrels["score"] = pd.to_numeric(qrels["score"], errors="coerce").fillna(0).astype(int)
    corpus["title"] = corpus.get("title", pd.Series([""] * len(corpus))).fillna("")
    corpus["text"] = corpus["text"].fillna("")
    queries["text"] = queries["text"].fillna("")
    return {"corpus": corpus[["doc_id", "title", "text"]],
            "queries": queries[["query_id", "text"]],
            "qrels": qrels[["query_id", "doc_id", "score", "split"]]}


def chunk_corpus(corpus: pd.DataFrame, tok, size: int, overlap: int,
                 min_chars: int, min_tokens: int) -> pd.DataFrame:
    """
    Sliding window in the retriever's own token space.

    A naive window leaves a stub: at size 200 and overlap 20, a 366-token
    document windows at 0, 180, 360 and the last is six tokens. Useless for
    retrieval, yet it still occupies an index slot. Short tails are merged
    into the preceding window instead.
    """
    if overlap >= size:
        # Without this, stride == 0 raises deep inside range() and stride < 0
        # silently yields no chunks at all - a corpus of zero passages, with
        # no error, discovered three steps later.
        raise ValueError(
            f"chunk_overlap ({overlap}) must be smaller than "
            f"chunk_tokens ({size}); a non-positive stride cannot advance")
    stride = size - overlap
    rows: list[dict] = []
    texts = (corpus["title"].str.strip() + "\n" + corpus["text"].str.strip()).str.strip()
    enc = tok(texts.tolist(), add_special_tokens=False, truncation=False,
              verbose=False)["input_ids"]
    for doc_id, title, ids in zip(corpus["doc_id"], corpus["title"], enc):
        n = len(ids)
        if not n:
            continue
        starts = list(range(0, max(n - overlap, 1), stride))
        if len(starts) > 1 and n - starts[-1] < min_tokens:
            starts.pop()
        for i, s in enumerate(starts):
            window = ids[s:] if i == len(starts) - 1 else ids[s:s + size]
            if not window:
                break
            text = tok.decode(window, skip_special_tokens=True).strip()
            if len(text) < min_chars:
                continue
            rows.append({"chunk_id": f"{doc_id}#{i}", "doc_id": doc_id,
                         "chunk_index": i, "title": title, "text": text,
                         "n_tokens": len(window)})
    return pd.DataFrame(rows)


class SparseBM25:
    """
    BM25 over a sparse term-document matrix. The weighting is applied once to
    the matrix data, so a query is a single sparse matmul.

    This is the TF-IDF of Lab 3 with term saturation and length
    normalisation added - written out rather than imported, which keeps the
    dependency surface small and the behaviour testable.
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
        self.W = X.T.tocsr()
        return self

    def topk(self, queries: list[str], k: int, batch: int = 256):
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


@step(1, "data")
def step_data(r: Run) -> dict:
    from transformers import AutoTokenizer
    c, b = r.cfg["data"], r.cfg["bm25"]
    seed = r.cfg["seed"]
    cache = r.out / "cache"

    d = _load_beir(c["dataset"], cache)
    corpus, queries, qrels = d["corpus"], d["queries"], d["qrels"]
    log("  loaded %d docs, %d queries, %d judgments",
        len(corpus), len(queries), len(qrels))

    if r.smoke:
        s = r.cfg["smoke"]
        keep = (sorted(qrels[qrels.split == "train"].query_id.unique())[:s["train_queries"]]
                + sorted(qrels[qrels.split == "test"].query_id.unique())[:s["test_queries"]]
                + sorted(qrels[qrels.split == "dev"].query_id.unique())[:50])
        qrels = qrels[qrels.query_id.isin(keep)]
        must = set(qrels.doc_id)
        rest = corpus[~corpus.doc_id.isin(must)]
        corpus = pd.concat([corpus[corpus.doc_id.isin(must)],
                            rest.sample(n=min(s["corpus_docs"], len(rest)),
                                        random_state=seed)])
        queries = queries[queries.query_id.isin(keep)]
        log("  SMOKE: %d docs, %d queries", len(corpus), len(queries))

    qrels = qrels[qrels.doc_id.isin(set(corpus.doc_id))]

    tok = AutoTokenizer.from_pretrained(r.cfg["retriever"]["base_model"])
    chunks = chunk_corpus(corpus, tok, c["chunk_tokens"], c["chunk_overlap"],
                          c["min_chunk_chars"], c["min_chunk_tokens"])
    log("  chunked %d docs -> %d chunks (%.2f/doc)",
        len(corpus), len(chunks), len(chunks) / max(len(corpus), 1))

    split_of = qrels.drop_duplicates("query_id").set_index("query_id")["split"].to_dict()
    queries = queries.assign(split=queries.query_id.map(split_of))
    queries = queries[queries.split.notna()]

    # --- hard negatives for the training split ---------------------------
    train_q = queries[queries.split == "train"]
    tq = qrels[qrels.split == "train"]
    doc_rows: dict[str, list[int]] = {}
    for i, doc in enumerate(chunks.doc_id.tolist()):
        doc_rows.setdefault(doc, []).append(i)
    cid, cdoc = chunks.chunk_id.tolist(), chunks.doc_id.tolist()
    by_q: dict[str, list[str]] = {}
    for q, doc in zip(tq[tq.score > 0].query_id, tq[tq.score > 0].doc_id):
        by_q.setdefault(q, []).append(doc)
    qtext = dict(zip(train_q.query_id, train_q.text))
    usable = sorted(q for q, ds in by_q.items()
                    if q in qtext and any(x in doc_rows for x in ds))

    log("  fitting BM25 over %d chunks", len(chunks))
    bm = SparseBM25(b["k1"], b["b"]).fit(chunks.text.tolist())
    trimmed = [" ".join(re.findall(r"\w\w+", qtext[q].lower())[:b["max_query_terms"]])
               for q in usable]
    cand, _ = bm.topk(trimmed, k=b["top_k"] + b["skip_top"])

    pairs = []
    for row, q in enumerate(usable):
        pos_docs = set(by_q[q])
        pos = [cid[i] for dd in sorted(pos_docs) for i in doc_rows.get(dd, [])]
        # Exclude every chunk of a judged document: a sibling chunk of a
        # relevant document is usually relevant too, and training against it
        # teaches the retriever the opposite of the intended thing.
        pool = [int(i) for i in cand[row][b["skip_top"]:] if cdoc[int(i)] not in pos_docs]
        if not pool:
            continue
        rng = keyed_rng(seed, "neg", q)
        take = min(b["negatives_per_query"], len(pool))
        pick = sorted(rng.choice(len(pool), take, replace=False))
        pairs.append({"query_id": q, "positive_chunk_ids": pos,
                      "negative_chunk_ids": [cid[pool[int(j)]] for j in pick]})

    # --- null control: unanswerable by construction ----------------------
    nf = _load_beir(r.cfg["data"]["null_dataset"], cache)["queries"].sort_values("query_id")
    n_null = r.cfg["smoke"]["null_n"] if r.smoke else c["null_n"]
    rng = keyed_rng(seed, "null")
    pick = sorted(rng.choice(len(nf), min(n_null, len(nf)), replace=False))
    nulls = [{"query_id": f"null-{x.query_id}", "text": x.text,
              "source": c["null_dataset"]} for x in nf.iloc[pick].itertuples()]

    # --- in-domain unanswerable control ----------------------------------
    # Hold out test queries and record their relevant documents. Step 7
    # filters those documents out of retrieval, which leaves the query
    # itself untouched: same phrasing, same distribution, no answer
    # available. The out-of-domain control cannot make that claim.
    n_abl = int(r.cfg["smoke"]["ablated_n"] if r.smoke else c["ablated_n"])
    test_qids = sorted(qrels[(qrels.split == "test") & (qrels.score > 0)]
                       .query_id.unique())
    rng_abl = keyed_rng(seed, "ablate")
    take = min(n_abl, max(len(test_qids) - 10, 0))   # always leave real tests
    chosen = ([test_qids[int(i)] for i in
               sorted(rng_abl.choice(len(test_qids), take, replace=False))]
              if take else [])
    gold_by_q = (qrels[(qrels.split == "test") & (qrels.score > 0)]
                 .groupby("query_id")["doc_id"].apply(list).to_dict())
    qtext_all = dict(zip(queries.query_id, queries.text))
    ablated = [{"query_id": f"ablated-{q}", "source_query_id": q,
                "text": qtext_all.get(q, ""),
                "forbidden_doc_ids": sorted(set(gold_by_q.get(q, [])))}
               for q in chosen if qtext_all.get(q)]
    write_jsonl(r.path("data", "ablated_control.jsonl"), ablated)
    log("  ablated control: %d in-domain queries with their gold removed",
        len(ablated))

    chunks.to_parquet(r.path("data", "chunks.parquet"), index=False)
    queries.to_parquet(r.path("data", "queries.parquet"), index=False)
    qrels.to_parquet(r.path("data", "qrels.parquet"), index=False)
    write_jsonl(r.path("data", "train_pairs.jsonl"), pairs)
    write_jsonl(r.path("data", "null_control.jsonl"), nulls)

    stats = {
        "n_documents": len(corpus), "n_chunks": len(chunks),
        "chunks_per_doc": round(len(chunks) / max(len(corpus), 1), 3),
        "single_chunk_docs_pct": round(
            100 * float((chunks.groupby("doc_id").size() == 1).mean()), 1),
        "chunk_tokens": describe(chunks.n_tokens.tolist()),
        "query_chars": describe(queries.text.str.len().tolist()),
        "n_queries_by_split": queries.split.value_counts().to_dict(),
        "n_train_pairs": len(pairs),
        "positives_per_query": describe([len(p["positive_chunk_ids"]) for p in pairs]),
        "negatives_per_query": describe([len(p["negative_chunk_ids"]) for p in pairs]),
        "n_null_control": len(nulls),
    }
    r.path("data", "stats.json").write_text(json.dumps(stats, indent=2))

    assert chunks.chunk_id.is_unique, "duplicate chunk_id"
    assert pairs, "no training pairs"
    known = set(chunks.chunk_id)
    for p in pairs:
        assert set(p["positive_chunk_ids"]) <= known
        assert not set(p["positive_chunk_ids"]) & set(p["negative_chunk_ids"])

    return {"chunks": len(chunks), "pairs": len(pairs), "nulls": len(nulls),
            "ablated": len(ablated)}


# ==========================================================================
# shared encoder helpers (steps 2-4)
# ==========================================================================

def _torch():
    import torch
    return torch


class BiEncoder:
    """bge pools the CLS token then L2-normalises. Mean pooling silently
    degrades the model to roughly untrained quality and the loss curve looks
    completely normal while it happens."""

    def __init__(self, name_or_path: str, device: str, checkpointing: bool = False):
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.F = torch, F
        self.tok = AutoTokenizer.from_pretrained(name_or_path)
        self.model = AutoModel.from_pretrained(name_or_path).to(device)
        if checkpointing:
            # Recompute activations during the backward pass instead of
            # storing them. Costs roughly 30% more compute and saves roughly
            # 70% of activation memory, which is what makes a large
            # contrastive batch possible at all - and batch size *is* the
            # in-batch negative count, so it is the knob worth protecting.
            self.model.gradient_checkpointing_enable()
            self.model.config.use_cache = False
        self.device = device

    def __call__(self, **inputs):
        out = self.model(**inputs)
        return self.F.normalize(out.last_hidden_state[:, 0], p=2, dim=-1)

    def encode(self, texts: list[str], prefix: str, max_len: int, batch: int,
               amp: bool = True, desc: str = "") -> np.ndarray:
        torch = self.torch
        self.model.eval()
        chunks_out, t0 = [], time.time()
        with torch.no_grad():
            for i in range(0, len(texts), batch):
                enc = self.tok([prefix + t for t in texts[i:i + batch]],
                               padding=True, truncation=True, max_length=max_len,
                               return_tensors="pt")
                enc = {k: v.to(self.device) for k, v in enc.items()}
                with torch.autocast("cuda", dtype=torch.float16,
                                    enabled=amp and self.device == "cuda"):
                    chunks_out.append(self(**enc).float().cpu().numpy())
        if desc:
            log("  encoded %d %s in %.0fs", len(texts), desc, time.time() - t0)
        return np.concatenate(chunks_out).astype(np.float32)


def doc_level_metrics(ranked_docs: list[list[str]], gold: list[set[str]],
                      ks: Sequence[int]) -> dict[str, float]:
    """
    Relevance is judged per document, so a hit is any chunk of a relevant
    document inside the top k. Scoring at chunk level would overstate
    performance on exactly the documents that split.
    """
    hits = {k: 0.0 for k in ks}
    ndcg = 0.0
    for docs, g in zip(ranked_docs, gold):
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


def dedupe_to_docs(order: Sequence[int], chunk_docs: np.ndarray, k: int) -> list[str]:
    seen, docs = set(), []
    for i in order:
        d = chunk_docs[int(i)]
        if d not in seen:
            seen.add(d)
            docs.append(d)
        if len(docs) >= k:
            break
    return docs


def rrf(rank_lists: list[list[int]], k: int = 60,
        weights: Sequence[float] | None = None) -> dict[int, float]:
    """
    Reciprocal rank fusion, optionally weighted.

    Fusing by rank rather than score avoids reconciling two incomparable
    scales. But equal weighting assumes the two rankers are equally good,
    and in every smoke run they were not: dense scored 0.677 nDCG@10 against
    BM25's 0.400, and equal-weight fusion came out at 0.547 - worse than
    dense alone. One weight, fitted on dev, turns that from an unexplained
    negative into a measured curve.
    """
    w = list(weights) if weights is not None else [1.0] * len(rank_lists)
    if len(w) != len(rank_lists):
        raise ValueError(f"{len(w)} weights for {len(rank_lists)} lists")
    out: dict[int, float] = {}
    for wi, lst in zip(w, rank_lists):
        for rank, idx in enumerate(lst):
            out[int(idx)] = out.get(int(idx), 0.0) + wi / (k + rank + 1)
    return out


# ==========================================================================
# STEP 2 - retriever fine-tune
# ==========================================================================

def _train_retriever(r: Run, rnd: int) -> dict:
    """
    One round of contrastive training.

    Round 1 starts from the public checkpoint and trains against BM25
    negatives. Round 2 starts from round 1's weights and trains against
    negatives re-mined with that model - the passages it actually confuses,
    which is the point BM25 negatives miss.
    """
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from transformers import get_linear_schedule_with_warmup

    c = dict(r.cfg["retriever"])
    if rnd == 2:
        c.update(r.cfg["retriever"]["round2"])
    seed = r.cfg["seed"]
    set_seed(seed)
    dev = r.device
    epochs = r.cfg["smoke"]["epochs"] if r.smoke else c["epochs"]
    src_model = (c["base_model"] if rnd == 1
                 else str(r.out / "retriever1" / "encoder"))
    tag = f"retriever{rnd}"
    pair_file = ("data/train_pairs.jsonl" if rnd == 1
                 else "remine/train_pairs.jsonl")
    dev_n = r.cfg["smoke"]["dev_corpus_size"] if r.smoke else c["dev_corpus_size"]

    chunks = pd.read_parquet(r.path("data", "chunks.parquet"))
    queries = pd.read_parquet(r.path("data", "queries.parquet"))
    qrels = pd.read_parquet(r.path("data", "qrels.parquet"))
    pairs = read_jsonl(r.out / pair_file)

    enc = BiEncoder(src_model, dev, checkpointing=(dev == "cuda"))

    def dev_eval(e: BiEncoder) -> dict:
        qr = qrels[(qrels.split == "dev") & (qrels.score > 0)]
        qs = queries[queries.query_id.isin(set(qr.query_id))]
        if qs.empty:
            return {}
        must = set(qr.doc_id)
        keep = chunks[chunks.doc_id.isin(must)]
        rest = chunks[~chunks.doc_id.isin(must)]
        sub = pd.concat([keep, rest.sample(n=min(max(dev_n - len(keep), 0), len(rest)),
                                           random_state=seed)])
        C = e.encode(sub.text.tolist(), c["passage_prefix"], c["max_seq_length"],
                     c["encode_batch"])
        Q = e.encode(qs.text.tolist(), c["query_prefix"], c["max_seq_length"],
                     c["encode_batch"])
        cd = sub.doc_id.to_numpy()
        gold = qr.groupby("query_id")["doc_id"].apply(set).to_dict()
        ks = r.cfg["retrieval"]["ks"]
        ranked, g = [], []
        S = torch.from_numpy(Q).to(dev) @ torch.from_numpy(C).to(dev).T
        top = torch.topk(S, k=min(max(ks) * 3, S.shape[1]), dim=1).indices.cpu().numpy()
        for i, qid in enumerate(qs.query_id):
            ranked.append(dedupe_to_docs(top[i], cd, max(ks)))
            g.append(gold.get(qid, set()))
        return doc_level_metrics(ranked, g, ks)

    base = dev_eval(enc)
    log("  round %d start point: %s", rnd, base)

    if r.cfg.get("_no_train"):
        enc.model.save_pretrained(r.path(tag, "encoder"))
        enc.tok.save_pretrained(r.path(tag, "encoder"))
        r.path(tag, "metrics.json").write_text(json.dumps(
            {"baseline": base, "final": base, "trained": False}, indent=2))
        return {"trained": False, **{f"base_{k}": v for k, v in base.items() if "@" in k}}

    # --- triples ---------------------------------------------------------
    text_of = dict(zip(chunks.chunk_id, chunks.text))
    qtext = dict(zip(queries.query_id, queries.text))
    triples, capped = [], 0
    for row in pairs:
        q = row["query_id"]
        pos = [x for x in row["positive_chunk_ids"] if x in text_of]
        neg = [x for x in row["negative_chunk_ids"] if x in text_of]
        if q not in qtext or not pos or not neg:
            continue
        rng = keyed_rng(seed, "triple", q)
        if len(pos) > c["max_positives_per_query"]:
            capped += 1
            pos = [pos[i] for i in sorted(rng.choice(
                len(pos), c["max_positives_per_query"], replace=False))]
        n_neg = min(c["negatives_per_anchor"], len(neg))
        for x in pos:
            pick = rng.choice(len(neg), n_neg, replace=False)
            triples.append((qtext[q], text_of[x],
                            [text_of[neg[int(j)]] for j in sorted(pick)]))
    if r.smoke:
        triples = triples[:r.cfg["smoke"]["triples"]]
    log("  %d triples (%d queries capped)", len(triples), capped)

    class TD(Dataset):
        def __len__(self): return len(triples)
        def __getitem__(self, i): return triples[i]

    def collate(batch):
        def e(txt, pre):
            return enc.tok([pre + t for t in txt], padding=True, truncation=True,
                           max_length=c["max_seq_length"], return_tensors="pt")
        flat_neg = [n for b in batch for n in b[2]]     # B * n_neg passages
        return (e([b[0] for b in batch], c["query_prefix"]),
                e([b[1] for b in batch], c["passage_prefix"]),
                e(flat_neg, c["passage_prefix"]))

    dl = DataLoader(TD(), batch_size=c["batch_size"], shuffle=True,
                    collate_fn=collate, drop_last=True, num_workers=2,
                    generator=torch.Generator().manual_seed(seed))
    total = len(dl) * epochs
    opt = torch.optim.AdamW(enc.model.parameters(), lr=float(c["lr"]),
                            weight_decay=c["weight_decay"])
    sched = get_linear_schedule_with_warmup(
        opt, int(total * c["warmup_ratio"]), total)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))
    log("  %d steps/epoch, %d total", len(dl), total)

    ck = r.path(tag, "checkpoint.pt")
    start_ep, gstep, best, bad = 0, 0, -1.0, 0
    if ck.exists() and not r.force:
        st = torch.load(ck, map_location=dev, weights_only=False)
        enc.model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        start_ep, gstep, best, bad = st["epoch"], st["step"], st["best"], st["bad"]
        log("  resumed at epoch %d step %d (best %.4f)", start_ep, gstep, best)

    def save_ck(ep):
        tmp = ck.with_suffix(".tmp")
        torch.save({"model": enc.model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": ep, "step": gstep, "best": best, "bad": bad}, tmp)
        os.replace(tmp, ck)

    tlog, elog = [], [{"epoch": -1, "model": "base", **base}]
    for ep in range(start_ep, epochs):
        enc.model.train()
        run_loss = []
        for q, pz, nz in dl:
            q = {k: v.to(dev) for k, v in q.items()}
            pz = {k: v.to(dev) for k, v in pz.items()}
            nz = {k: v.to(dev) for k, v in nz.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                a, p_, n_ = enc(**q), enc(**pz), enc(**nz)
                logits = (a @ torch.cat([p_, n_], 0).T) / c["temperature"]
                tgt = torch.arange(a.size(0), device=dev)
                loss = F.cross_entropy(logits, tgt)
                acc = (logits.argmax(1) == tgt).float().mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(enc.model.parameters(), c["grad_clip"])
            # GradScaler skips the optimiser step when it sees inf/nan.
            # Advancing the schedule anyway desynchronises the learning rate
            # from the steps actually taken - which is what the "scheduler
            # before optimizer" warning is really reporting.
            scale_before = scaler.get_scale()
            scaler.step(opt); scaler.update()
            if scaler.get_scale() >= scale_before:
                sched.step()
            gstep += 1
            lv, av = loss.detach().item(), acc.detach().item()
            run_loss.append(lv)
            tlog.append({"step": gstep, "epoch": ep, "loss": round(lv, 4),
                         "in_batch_acc": round(av, 4),
                         "lr": sched.get_last_lr()[0]})
            if gstep % 50 == 0:
                log("  epoch %d step %d/%d loss %.4f acc %.3f",
                    ep, gstep, total, float(np.mean(run_loss[-50:])), av)
            if gstep % c["save_every_steps"] == 0:
                save_ck(ep)

        m = dev_eval(enc)
        elog.append({"epoch": ep, "model": "tuned", **m})
        log("  epoch %d: mean loss %.4f | %s", ep, float(np.mean(run_loss)), m)
        score = m.get(c["eval_metric"], -1.0)
        if score > best:
            best, bad = score, 0
            enc.model.save_pretrained(r.path(tag, "encoder"))
            enc.tok.save_pretrained(r.path(tag, "encoder"))
            log("  new best %s=%.4f - saved", c["eval_metric"], best)
        else:
            bad += 1
            if bad > c["patience"]:
                log("  early stopping")
                break
        save_ck(ep + 1)

    if not (r.out / tag / "encoder").exists():
        enc.model.save_pretrained(r.path(tag, "encoder"))
        enc.tok.save_pretrained(r.path(tag, "encoder"))

    write_jsonl(r.path(tag, "train_log.jsonl"), tlog)
    write_jsonl(r.path(tag, "eval_log.jsonl"), elog)
    final = next((e for e in reversed(elog) if e["model"] == "tuned"), base)
    r.path(tag, "metrics.json").write_text(json.dumps({
        "baseline": base, "final": {k: v for k, v in final.items()
                                    if k not in ("model", "epoch")},
        "trained": True, "round": rnd, "n_triples": len(triples), "steps": gstep,
        "eval_metric": c["eval_metric"],
        "delta_recall@20": round(final.get("recall@20", 0)
                                 - base.get("recall@20", 0), 4),
        f"delta_{c['eval_metric']}": round(best - base.get(c["eval_metric"], 0), 4),
    }, indent=2))
    ck.unlink(missing_ok=True)
    return {"round": rnd, "steps": gstep, "metric": c["eval_metric"],
            "start": round(base.get(c["eval_metric"], 0), 4),
            "best": round(best, 4),
            "delta": round(best - base.get(c["eval_metric"], 0), 4)}


@step(2, "retriever1")
def step_retriever1(r: Run) -> dict:
    return _train_retriever(r, 1)


@step(3, "remine")
def step_remine(r: Run) -> dict:
    """
    Re-mine hard negatives with the round-1 retriever.

    BM25 negatives are lexically hard but semantically easy: round 1 began
    with in-batch accuracy already far above chance, meaning the objective
    was mostly solved before training started. Negatives drawn from the
    trained model are the passages it genuinely confuses, which is the only
    kind that carries gradient.

    `skip_top` matters more here than it did for BM25. A good retriever's
    very top hits in a corpus where ~3% is judged are disproportionately
    unlabelled positives, and using them as negatives teaches the model to
    push correct answers away.
    """
    import torch
    c, m = r.cfg["retriever"], r.cfg["remine"]
    seed = r.cfg["seed"]

    chunks = pd.read_parquet(r.path("data", "chunks.parquet"))
    queries = pd.read_parquet(r.path("data", "queries.parquet"))
    qrels = pd.read_parquet(r.path("data", "qrels.parquet"))
    old_pairs = read_jsonl(r.path("data", "train_pairs.jsonl"))

    enc = BiEncoder(str(r.out / "retriever1" / "encoder"), r.device)
    E = torch.from_numpy(enc.encode(chunks.text.tolist(), c["passage_prefix"],
                                    c["max_seq_length"], c["encode_batch"],
                                    desc="corpus chunks (round 1 encoder)")).to(r.device)

    qtext = dict(zip(queries.query_id, queries.text))
    qids = [p["query_id"] for p in old_pairs if p["query_id"] in qtext]
    Q = torch.from_numpy(enc.encode([qtext[q] for q in qids], c["query_prefix"],
                                    c["max_seq_length"], c["encode_batch"]))

    cdoc = chunks.doc_id.to_numpy()
    cid = chunks.chunk_id.to_numpy()
    tq = qrels[(qrels.split == "train") & (qrels.score > 0)]
    gold = tq.groupby("query_id")["doc_id"].apply(set).to_dict()
    pos_of = {p["query_id"]: p["positive_chunk_ids"] for p in old_pairs}

    depth = m["depth"] + m["skip_top"]
    pairs, t0 = [], time.time()
    for lo in range(0, len(qids), 128):
        S = Q[lo:lo + 128].to(r.device) @ E.T
        top = torch.topk(S, k=min(depth, S.shape[1]), dim=1).indices.cpu().numpy()
        for row, q in enumerate(qids[lo:lo + 128]):
            g = gold.get(q, set())
            pool = [int(i) for i in top[row][m["skip_top"]:] if cdoc[int(i)] not in g]
            if not pool:
                continue
            rng = keyed_rng(seed, "remine", q)
            take = min(m["negatives_per_query"], len(pool))
            pick = sorted(rng.choice(len(pool), take, replace=False))
            pairs.append({"query_id": q,
                          "positive_chunk_ids": pos_of[q],
                          "negative_chunk_ids": [str(cid[pool[int(j)]]) for j in pick]})
        if (lo + 128) % 1280 == 0:
            log("  mined %d/%d queries (%.0fs)", lo + 128, len(qids), time.time() - t0)

    write_jsonl(r.path("remine", "train_pairs.jsonl"), pairs)

    # How much did the negative set actually change? If the overlap with the
    # BM25 negatives is high, round 2 will not teach the model much either.
    old_neg = {p["query_id"]: set(p["negative_chunk_ids"]) for p in old_pairs}
    overlaps = [len(set(p["negative_chunk_ids"]) & old_neg.get(p["query_id"], set()))
                / max(len(p["negative_chunk_ids"]), 1) for p in pairs]
    stats = {"queries": len(pairs),
             "negatives_per_query": describe([len(p["negative_chunk_ids"]) for p in pairs]),
             "overlap_with_bm25_negatives": describe(overlaps)}
    r.path("remine", "stats.json").write_text(json.dumps(stats, indent=2))
    log("  overlap with BM25 negatives: mean %.3f", float(np.mean(overlaps)))
    del enc, E, Q
    torch.cuda.empty_cache() if r.device == "cuda" else None
    return {"queries": len(pairs),
            "mean_overlap_with_bm25": round(float(np.mean(overlaps)), 3)}


@step(4, "retriever2")
def step_retriever2(r: Run) -> dict:
    return _train_retriever(r, 2)


# ==========================================================================
# STEP 3 - index
# ==========================================================================

@step(5, "index")
def step_index(r: Run) -> dict:
    import pickle
    c = r.cfg["retriever"]
    chunks = pd.read_parquet(r.path("data", "chunks.parquet"))
    texts = chunks.text.tolist()

    for tag, src in (("base", c["base_model"]),
                     ("tuned", str(r.out / "retriever2" / "encoder"))):
        f = r.path("index", f"emb_{tag}.npy")
        if f.exists() and not r.force:
            log("  %s embeddings already present", tag)
            continue
        e = BiEncoder(src, r.device)
        E = e.encode(texts, c["passage_prefix"], c["max_seq_length"],
                     c["encode_batch"], desc=f"corpus chunks ({tag})")
        np.save(f, E.astype(np.float16))   # halves the file, cosine is unaffected
        del e

    bmf = r.path("index", "bm25.pkl")
    if not bmf.exists() or r.force:
        b = r.cfg["bm25"]
        log("  fitting BM25 over %d chunks", len(chunks))
        bm = SparseBM25(b["k1"], b["b"]).fit(texts)
        with open(bmf, "wb") as fh:
            pickle.dump(bm, fh)
    return {"chunks": len(chunks),
            "dim": int(np.load(r.path("index", "emb_base.npy"), mmap_mode="r").shape[1])}


# ==========================================================================
# STEP 4 - retrieval ladder
# ==========================================================================

@step(6, "reranker")
def step_reranker(r: Run) -> dict:
    """
    Fine-tune the cross-encoder on negatives mined by the trained retriever.

    The reranker only ever sees candidates the retriever surfaced, so the
    negatives it must learn to reject are exactly those - not BM25's. Training
    on the retriever's own confusions is what makes the rerank rung of the
    ladder a real gain rather than a repackaging of the retriever's ranking.
    """
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)
    rk = r.cfg["reranker"]
    seed = r.cfg["seed"]
    set_seed(seed)
    dev = r.device

    if not rk["train"] or r.cfg.get("_no_train"):
        log("  reranker training disabled; using %s as-is", rk["model"])
        return {"trained": False}

    chunks = pd.read_parquet(r.path("data", "chunks.parquet"))
    queries = pd.read_parquet(r.path("data", "queries.parquet"))
    text_of = dict(zip(chunks.chunk_id, chunks.text))
    qtext = dict(zip(queries.query_id, queries.text))
    pairs = read_jsonl(r.path("remine", "train_pairs.jsonl"))

    rows = []
    for row in pairs:
        q = qtext.get(row["query_id"])
        if not q:
            continue
        rng = keyed_rng(seed, "rerank", row["query_id"])
        for c in row["positive_chunk_ids"][:2]:
            if c in text_of:
                rows.append((q, text_of[c], 1.0))
        neg = [c for c in row["negative_chunk_ids"] if c in text_of]
        take = min(rk["negatives_per_query"], len(neg))
        for j in sorted(rng.choice(len(neg), take, replace=False)) if neg else []:
            rows.append((q, text_of[neg[int(j)]], 0.0))
    if r.smoke:
        rows = rows[:r.cfg["smoke"]["rerank_pairs"]]
    pos_n = sum(1 for x in rows if x[2] == 1.0)
    log("  %d training pairs (%d positive, %d negative)",
        len(rows), pos_n, len(rows) - pos_n)

    tok = AutoTokenizer.from_pretrained(rk["model"])
    model = AutoModelForSequenceClassification.from_pretrained(
        rk["model"], num_labels=1).to(dev)

    class DS(Dataset):
        def __len__(self): return len(rows)
        def __getitem__(self, i): return rows[i]

    def collate(batch):
        enc = tok([b[0] for b in batch], [b[1] for b in batch], padding=True,
                  truncation=True, max_length=rk["max_seq_length"],
                  return_tensors="pt")
        return enc, torch.tensor([b[2] for b in batch], dtype=torch.float32)

    epochs = 1 if r.smoke else rk["epochs"]
    dl = DataLoader(DS(), batch_size=rk["batch_size"], shuffle=True,
                    collate_fn=collate, drop_last=True, num_workers=2,
                    generator=torch.Generator().manual_seed(seed))
    total = len(dl) * epochs
    opt = torch.optim.AdamW(model.parameters(), lr=float(rk["lr"]))
    sched = get_linear_schedule_with_warmup(
        opt, int(total * rk["warmup_ratio"]), total)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))

    ck = r.path("reranker", "checkpoint.pt")
    start_ep, gstep = 0, 0
    if ck.exists() and not r.force:
        st = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        start_ep, gstep = st["epoch"], st["step"]
        log("  resumed at epoch %d step %d", start_ep, gstep)

    tlog = []
    for ep in range(start_ep, epochs):
        model.train()
        run = []
        for enc, y in dl:
            enc = {k: v.to(dev) for k, v in enc.items()}
            y = y.to(dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                logits = model(**enc).logits.squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale_before = scaler.get_scale()
            scaler.step(opt); scaler.update()
            if scaler.get_scale() >= scale_before:
                sched.step()
            gstep += 1
            lv = loss.detach().item()
            acc = ((torch.sigmoid(logits) > 0.5).float() == y).float().mean().item()
            run.append(lv)
            tlog.append({"step": gstep, "epoch": ep, "loss": round(lv, 4),
                         "acc": round(acc, 4)})
            if gstep % 50 == 0:
                log("  epoch %d step %d/%d loss %.4f acc %.3f",
                    ep, gstep, total, float(np.mean(run[-50:])), acc)
            if gstep % rk["save_every_steps"] == 0:
                tmp = ck.with_suffix(".tmp")
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                            "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                            "epoch": ep, "step": gstep}, tmp)
                os.replace(tmp, ck)
        log("  epoch %d mean loss %.4f", ep, float(np.mean(run)))

    model.save_pretrained(r.path("reranker", "model"))
    tok.save_pretrained(r.path("reranker", "model"))
    write_jsonl(r.path("reranker", "train_log.jsonl"), tlog)
    ck.unlink(missing_ok=True)
    del model
    torch.cuda.empty_cache() if dev == "cuda" else None
    return {"trained": True, "pairs": len(rows), "steps": gstep}


@step(7, "retrieve")
def step_retrieve(r: Run) -> dict:
    import pickle
    import torch
    c, rc = r.cfg["retriever"], r.cfg["retrieval"]
    depth = rc["candidates"]
    ks = rc["ks"]

    chunks = pd.read_parquet(r.path("data", "chunks.parquet"))
    queries = pd.read_parquet(r.path("data", "queries.parquet"))
    qrels = pd.read_parquet(r.path("data", "qrels.parquet"))
    nulls = read_jsonl(r.path("data", "null_control.jsonl"))

    qr = qrels[(qrels.split == "test") & (qrels.score > 0)]
    test = queries[queries.query_id.isin(set(qr.query_id))].sort_values("query_id")
    gold = qr.groupby("query_id")["doc_id"].apply(set).to_dict()
    cdoc = chunks.doc_id.to_numpy()
    cid = chunks.chunk_id.to_numpy()
    # --- three extra query populations beyond the test set --------------
    abl = read_jsonl(r.path("data", "ablated_control.jsonl")) \
        if (r.out / "data" / "ablated_control.jsonl").exists() else []
    forbidden = {a["query_id"]: set(a["forbidden_doc_ids"]) for a in abl}

    rb = r.cfg.get("robustness", {"enabled": False})
    perturbed = []
    if rb.get("enabled"):
        import sys as _sys
        _sys.path.insert(0, str(Path(__file__).resolve().parent))
        from rag.robustness import perturbation_suite
        n_rb = int(r.cfg["smoke"]["robustness_queries"] if r.smoke
                   else rb["n_queries"])
        sub = test.head(n_rb)
        for row in perturbation_suite(sub.text.tolist(),
                                      sub.query_id.tolist(),
                                      seed=r.cfg["seed"],
                                      kinds=rb["kinds"]):
            if row["kind"] == "original":
                continue          # the unperturbed query is already in `test`
            perturbed.append({"query_id": f"perturb-{row['kind']}-{row['query_id']}",
                              "source_query_id": row["query_id"],
                              "kind": row["kind"], "text": row["text"],
                              "meaning_changed": row["meaning_changed"]})
        log("  robustness: %d perturbed queries (%d originals x %d kinds)",
            len(perturbed), len(sub), len(rb["kinds"]))

    all_q = (list(test.text) + [n["text"] for n in nulls]
             + [a["text"] for a in abl] + [x["text"] for x in perturbed])
    all_ids = (list(test.query_id) + [n["query_id"] for n in nulls]
               + [a["query_id"] for a in abl]
               + [x["query_id"] for x in perturbed])
    # A perturbed query keeps its original's relevance judgments: the
    # question is whether the system still finds the same answer, not
    # whether a new one exists.
    for x in perturbed:
        gold[x["query_id"]] = gold.get(x["source_query_id"], set())
    log("  %d test, %d ood, %d ablated, %d perturbed",
        len(test), len(nulls), len(abl), len(perturbed))

    with open(r.path("index", "bm25.pkl"), "rb") as fh:
        bm = pickle.load(fh)
    trimmed = [" ".join(re.findall(r"\w\w+", t.lower())[:r.cfg["bm25"]["max_query_terms"]])
               for t in all_q]
    # Extra depth so an ablated query still has `depth` candidates once its
    # relevant documents are removed.
    fetch = depth + (max((len(v) for v in forbidden.values()), default=0) + 1) * 3
    bm_idx, bm_sc = bm.topk(trimmed, k=fetch)

    dense: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for tag, src in (("base", c["base_model"]),
                     ("tuned", str(r.out / "retriever2" / "encoder"))):
        E = torch.from_numpy(np.load(r.path("index", f"emb_{tag}.npy")).astype(np.float32))
        e = BiEncoder(src, r.device)
        Q = torch.from_numpy(e.encode(all_q, c["query_prefix"], c["max_seq_length"],
                                      c["encode_batch"]))
        Eg = E.to(r.device)
        idx_l, sc_l = [], []
        for lo in range(0, len(all_q), 128):
            S = Q[lo:lo + 128].to(r.device) @ Eg.T
            t = torch.topk(S, k=min(fetch, S.shape[1]), dim=1)
            idx_l.append(t.indices.cpu().numpy()); sc_l.append(t.values.cpu().numpy())
        dense[tag] = (np.concatenate(idx_l), np.concatenate(sc_l))
        del e, Eg, E, Q
        torch.cuda.empty_cache() if r.device == "cuda" else None

    # hybrid: fuse BM25 with the tuned dense list by reciprocal rank
    # Fusion happens AFTER ablation, so a filtered document cannot re-enter
    # through the other ranker.
    # Fit the fusion weight on the DEV split, never on test. w is the weight
    # on BM25; 1-w on dense. w = 0 is dense alone, w = 1 is BM25 alone, and
    # w = 0.5 is the equal-weight RRF that lost in every smoke run.
    w_bm = 0.5
    fusion_curve = []
    if rc.get("fit_fusion_weight"):
        dqr = qrels[(qrels.split == "dev") & (qrels.score > 0)]
        dev_q = queries[queries.query_id.isin(set(dqr.query_id))]
        if len(dev_q):
            dgold = dqr.groupby("query_id")["doc_id"].apply(set).to_dict()
            dtrim = [" ".join(re.findall(r"\w\w+", t.lower())
                              [:r.cfg["bm25"]["max_query_terms"]])
                     for t in dev_q.text]
            d_bm, _ = bm.topk(dtrim, k=depth)
            e = BiEncoder(str(r.out / "retriever2" / "encoder"), r.device)
            Ed = torch.from_numpy(
                np.load(r.path("index", "emb_tuned.npy")).astype(np.float32)).to(r.device)
            Qd = torch.from_numpy(e.encode(dev_q.text.tolist(), c["query_prefix"],
                                           c["max_seq_length"], c["encode_batch"]))
            d_dn = []
            for lo in range(0, len(dev_q), 128):
                S = Qd[lo:lo + 128].to(r.device) @ Ed.T
                d_dn.append(torch.topk(S, k=depth, dim=1).indices.cpu().numpy())
            d_dn = np.concatenate(d_dn)
            del e, Ed, Qd
            torch.cuda.empty_cache() if r.device == "cuda" else None

            for w in rc["fusion_weight_grid"]:
                ranked_all, gold_all = [], []
                for i, qid in enumerate(dev_q.query_id):
                    fused = rrf([list(d_bm[i]), list(d_dn[i])], rc["rrf_k"],
                                weights=[w, 1.0 - w])
                    order = [k for k, _ in sorted(fused.items(),
                                                  key=lambda kv: -kv[1])]
                    ranked_all.append(dedupe_to_docs(order, cdoc, max(ks)))
                    gold_all.append(dgold.get(qid, set()))
                m = doc_level_metrics(ranked_all, gold_all, ks)
                fusion_curve.append({"w_bm25": round(float(w), 2), **m})
            best = max(fusion_curve, key=lambda x: x["ndcg@10"])
            w_bm = float(best["w_bm25"])
            log("  fusion weight fitted on dev: w_bm25=%.2f (ndcg@10 %.4f); "
                "equal weight gives %.4f", w_bm, best["ndcg@10"],
                next(x["ndcg@10"] for x in fusion_curve if x["w_bm25"] == 0.5))
            r.path("retrieval", "fusion_curve.json").write_text(
                json.dumps({"grid": fusion_curve, "chosen_w_bm25": w_bm},
                           indent=2))

    hyb_idx = []
    for i in range(len(all_q)):
        fused = rrf([list(bm_idx[i]), list(dense["tuned"][0][i])], rc["rrf_k"],
                    weights=[w_bm, 1.0 - w_bm])
        ranked = [k for k, _ in sorted(fused.items(), key=lambda kv: -kv[1])]
        bad = forbidden.get(all_ids[i])
        if bad:
            ranked = [k for k in ranked if cdoc[int(k)] not in bad]
        while len(ranked) < depth:
            ranked.append(ranked[-1] if ranked else 0)
        hyb_idx.append(ranked[:depth])
    hyb_idx = np.array(hyb_idx, dtype=np.int32)

    # rerank the hybrid candidates with a cross-encoder
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    rk = r.cfg["reranker"]
    rsrc = (str(r.out / "reranker" / "model")
            if (r.out / "reranker" / "model").exists() else rk["model"])
    log("  reranker: %s", "fine-tuned" if rsrc != rk["model"] else "off-the-shelf")
    rtok = AutoTokenizer.from_pretrained(rsrc)
    rmod = AutoModelForSequenceClassification.from_pretrained(rsrc).to(r.device).eval()
    ctext = chunks.text.to_numpy()
    rr_idx, rr_sc = [], []
    t0 = time.time()
    with torch.no_grad():
        for i, q in enumerate(all_q):
            cand = hyb_idx[i]
            scores = []
            for lo in range(0, len(cand), rk["batch_size"]):
                sub = cand[lo:lo + rk["batch_size"]]
                enc = rtok([q] * len(sub), [ctext[j] for j in sub], padding=True,
                           truncation=True, max_length=rk["max_seq_length"],
                           return_tensors="pt").to(r.device)
                with torch.autocast("cuda", dtype=torch.float16,
                                    enabled=(r.device == "cuda")):
                    out = rmod(**enc).logits
                s = out[:, 0] if out.shape[-1] == 1 else out[:, -1]
                scores.append(s.float().cpu().numpy())
            sc = np.concatenate(scores)
            order = np.argsort(-sc)
            rr_idx.append(cand[order]); rr_sc.append(sc[order])
            if (i + 1) % 200 == 0:
                log("  reranked %d/%d queries (%.0fs)", i + 1, len(all_q), time.time() - t0)
    rr_idx, rr_sc = np.array(rr_idx, dtype=np.int32), np.array(rr_sc, dtype=np.float32)

    # Rerank the DENSE candidates too.
    #
    # The ladder as built reranks the fused list, so "+ reranking" and
    # "+ hybrid fusion" are confounded: if fusion hurts, reranking is
    # repairing damage rather than adding value. Reranking the stronger base
    # separately answers the two questions independently - does fusion help,
    # and does reranking help - which is what an ablation is for.
    dn_idx, dn_sc = [], []
    with torch.no_grad():
        for i, q in enumerate(all_q):
            cand = dense["tuned"][0][i]
            bad = forbidden.get(all_ids[i])
            if bad:
                cand = np.array([j for j in cand if cdoc[int(j)] not in bad]
                                or [int(cand[0])], dtype=np.int32)
            scores = []
            for lo in range(0, len(cand), rk["batch_size"]):
                sub = cand[lo:lo + rk["batch_size"]]
                enc = rtok([q] * len(sub), [ctext[j] for j in sub], padding=True,
                           truncation=True, max_length=rk["max_seq_length"],
                           return_tensors="pt").to(r.device)
                with torch.autocast("cuda", dtype=torch.float16,
                                    enabled=(r.device == "cuda")):
                    o = rmod(**enc).logits
                scores.append((o[:, 0] if o.shape[-1] == 1 else o[:, -1])
                              .float().cpu().numpy())
            sc_ = np.concatenate(scores)
            order = np.argsort(-sc_)
            idx_ = cand[order]
            s_ = sc_[order]
            while len(idx_) < depth:          # pad short lists to a fixed width
                idx_ = np.append(idx_, idx_[-1]); s_ = np.append(s_, s_[-1])
            dn_idx.append(idx_[:depth]); dn_sc.append(s_[:depth])
    dn_idx = np.array(dn_idx, dtype=np.int32)
    dn_sc = np.array(dn_sc, dtype=np.float32)
    del rmod

    # --- remove each ablated query's gold from its own results ----------
    def _ablate(idx: np.ndarray, sc: np.ndarray):
        """
        Filter an ablated query's relevant documents out of its own ranking.

        This is what makes the control honest. The query is untouched - same
        words, same distribution - but the answer is no longer reachable, so
        a system that answers it is answering with no support at all.
        """
        if not forbidden:
            return idx[:, :depth], sc[:, :depth]
        out_i = np.zeros((idx.shape[0], depth), dtype=idx.dtype)
        out_s = np.zeros((idx.shape[0], depth), dtype=sc.dtype)
        for row, qid in enumerate(all_ids):
            bad = forbidden.get(qid)
            if not bad:
                out_i[row] = idx[row][:depth]; out_s[row] = sc[row][:depth]
                continue
            keep = [j for j in range(idx.shape[1])
                    if cdoc[int(idx[row][j])] not in bad][:depth]
            while len(keep) < depth:
                keep.append(keep[-1] if keep else 0)
            out_i[row] = idx[row][keep]; out_s[row] = sc[row][keep]
        return out_i, out_s

    bm_idx, bm_sc = _ablate(bm_idx, bm_sc)
    dense = {k: _ablate(v[0], v[1]) for k, v in dense.items()}

    systems = {
        "bm25": (bm_idx, bm_sc),
        "dense_base": dense["base"],
        "dense_tuned": dense["tuned"],
        "hybrid": (hyb_idx, np.zeros_like(hyb_idx, dtype=np.float32)),
        "dense_rerank": (dn_idx, dn_sc),
        "hybrid_rerank": (rr_idx, rr_sc),
    }

    rows, ladder = [], []
    n_test = len(test)
    # Per-query reciprocal rank, kept so step 12 can run a PAIRED test.
    # Comparing marginal confidence intervals on each rung throws away the
    # shared query difficulty and is far less powerful.
    per_query = {}
    for name, (idx, sc) in systems.items():
        ranked, g = [], []
        for i in range(n_test):
            ranked.append(dedupe_to_docs(idx[i], cdoc, max(ks)))
            g.append(gold[all_ids[i]])
        m = doc_level_metrics(ranked, g, ks)
        ladder.append({"system": name, **m, "n_queries": n_test})
        rr_ = []
        for docs, gg in zip(ranked, g):
            v = 0.0
            for j, d in enumerate(docs):
                if d in gg:
                    v = 1.0 / (j + 1); break
            rr_.append(v)
        per_query[name] = rr_
        log("  %-14s %s", name, m)
        for i in range(len(all_q)):
            for rank in range(min(depth, idx.shape[1])):
                j = int(idx[i][rank])
                rows.append({"query_id": all_ids[i], "system": name,
                             "rank": rank + 1, "chunk_id": str(cid[j]),
                             "doc_id": str(cdoc[j]), "score": float(sc[i][rank]),
                             "relevant": bool(cdoc[j] in gold.get(all_ids[i], set()))})

    write_jsonl(r.path("retrieval", "runs.jsonl.gz"), rows)
    r.path("retrieval", "ladder.json").write_text(json.dumps(ladder, indent=2))
    r.path("retrieval", "per_query_rr.json").write_text(json.dumps(
        {"query_ids": list(all_ids[:n_test]), "systems": per_query}, indent=2))
    if perturbed:
        write_jsonl(r.path("retrieval", "perturbed_index.jsonl"), perturbed)
    return {"systems": len(systems), "rows": len(rows),
            "test": n_test, "ood": len(nulls), "ablated": len(abl),
            "perturbed": len(perturbed),
            "best_ndcg10": max(x["ndcg@10"] for x in ladder)}


# ==========================================================================
# STEP 5 - generation
# ==========================================================================

def is_refusal(answer: str, token: str) -> bool:
    """
    Strict match, not a substring test.

    The corpus is financial text, where "insufficient funds" and
    "insufficient collateral" are ordinary phrases - and the generator is
    trained to copy extracts verbatim. A substring check counts a correct
    answer that happens to quote one of those as a refusal, which would
    inflate the headline metric of the entire project.
    """
    a = answer.strip().strip("\"'`.,:;!").upper()
    return a == token.upper() or a.startswith(token.upper())


PROMPT = """Answer the question using only the passages below.
Begin with "Answer: " and end with the passage number you used, like [2].
If the passages do not contain the answer, reply with exactly: {refusal}

{passages}

Question: {question}
Answer:"""


@step(8, "gentrain")
def step_gentrain(r: Run) -> dict:
    """
    LoRA fine-tune the generator to cite a passage or decline.

    FiQA has no free-text gold answers, only relevant passages. So the target
    is a citation plus a short extract from the cited passage - and, for a
    deliberate share of examples, the refusal.

    Those unanswerable examples are the point. They are built by removing
    every relevant passage from the context, so the model is trained on
    contexts that genuinely cannot support an answer. Without them refusal
    stays a prompt instruction the model may ignore; with them it is learned
    behaviour whose rate can be measured.
    """
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              get_linear_schedule_with_warmup)
    g = r.cfg["generator"]
    seed = r.cfg["seed"]
    set_seed(seed)
    dev = r.device

    if not g["train"] or r.cfg.get("_no_train"):
        log("  generator training disabled; using %s as-is", g["model"])
        return {"trained": False}

    # Check the environment before downloading a gigabyte of weights. peft
    # dispatches through torchao and raises on a version mismatch rather than
    # falling through, so an incompatible install fails *after* the download.
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError:
        log("  peft is not installed. Install it and re-run step 8:")
        log("    pip install -q --upgrade-strategy only-if-needed peft")
        return {"trained": False, "reason": "peft missing"}
    try:
        import peft.import_utils as _pu
        _pu.is_torchao_available()
    except ImportError as exc:
        log("  peft cannot start: %s", exc)
        log("  torchao is present but too old for this peft. peft does not")
        log("  need it here, so the simplest fix is to remove it:")
        log("    pip uninstall -y torchao")
        log("  then re-run:  python run_rag.py --only 8 --out <OUT>")
        raise RuntimeError("incompatible torchao; see the message above") from exc

    chunks = pd.read_parquet(r.path("data", "chunks.parquet"))
    queries = pd.read_parquet(r.path("data", "queries.parquet"))
    text_of = dict(zip(chunks.chunk_id, chunks.text))
    qtext = dict(zip(queries.query_id, queries.text))
    pairs = read_jsonl(r.path("remine", "train_pairs.jsonl"))

    n_ctx = g["passages"]
    all_chunk_ids = chunks.chunk_id.to_numpy()
    examples = []
    for row in pairs:
        q = qtext.get(row["query_id"])
        pos = [c for c in row["positive_chunk_ids"] if c in text_of]
        neg = [c for c in row["negative_chunk_ids"] if c in text_of]
        if not q or not pos or len(neg) < 2:
            continue
        rng = keyed_rng(seed, "gen", row["query_id"])

        def distractors(k: int) -> list[str]:
            """
            Build a context that resembles what the reranker will hand over
            at inference, not the retriever's hardest confusions.

            Filling every slot with re-mined negatives trains the generator
            on contexts strictly harder than any it will see, and it learns
            the only lesson such contexts support: that passages like these
            never answer anything. Mixing in ordinary corpus chunks restores
            the inference distribution.

            Both conditions draw from the same mixture. If the unanswerable
            examples used harder distractors, the model could separate them
            by difficulty alone and never learn to look for support.
            """
            n_hard = min(int(round(k * g["hard_distractor_fraction"])), len(neg))
            hard = [neg[int(j)] for j in
                    sorted(rng.choice(len(neg), n_hard, replace=False))]
            easy, guard = [], 0
            while len(easy) < k - n_hard and guard < 200:
                guard += 1
                cand = str(all_chunk_ids[int(rng.integers(len(all_chunk_ids)))])
                if cand not in pos and cand not in hard and cand not in easy:
                    easy.append(cand)
            return hard + easy

        unanswerable = rng.random() < g["unanswerable_fraction"]
        if unanswerable:
            ctx = distractors(n_ctx)
            rng.shuffle(ctx)
            target = g["refusal_token"]
        else:
            slot = int(rng.integers(n_ctx))
            gold = pos[int(rng.integers(len(pos)))]
            others = distractors(n_ctx - 1)
            rng.shuffle(others)
            ctx = others[:slot] + [gold] + others[slot:]
            # Keep the answer target close in length to the refusal. At 45
            # words against a two-token "INSUFFICIENT", cross-entropy is
            # minimised fastest by always refusing - the model finds that
            # degenerate solution long before it learns to answer.
            extract = " ".join(text_of[gold].split()[:g["answer_words"]])
            # Citation LAST, not first. With the gold passage at a random
            # slot, a leading "[k]" makes the first token of every answer a
            # 1-in-5 guess - high loss on every answer, zero loss on the
            # refusal. The gradient then says "do not start answering".
            # Putting copyable content first makes the easy tokens come
            # first and the hard one come last.
            # A shared "Answer:" prefix. Greedy decoding picks the argmax
            # first token, and 26% of targets opened with the identical
            # token "INS" while the rest spread across hundreds of different
            # words - so the refusal won position zero even when the model
            # had learned to answer. A common prefix concentrates the
            # answer mass onto one token that can actually compete.
            target = f"{g['answer_prefix']}{extract} [{slot + 1}]"
        block = "\n\n".join(f"[{i+1}] {text_of[c][:g['max_passage_chars']]}"
                             for i, c in enumerate(ctx))
        examples.append({
            "prompt": PROMPT.format(refusal=g["refusal_token"], passages=block,
                                    question=q),
            "target": target, "unanswerable": bool(unanswerable),
        })

    rng = np.random.default_rng(seed)
    rng.shuffle(examples)
    cap = r.cfg["smoke"]["gen_examples"] if r.smoke else g["max_examples"]
    examples = examples[:cap]
    n_unans = sum(e["unanswerable"] for e in examples)
    log("  %d examples (%d unanswerable, %.0f%%)",
        len(examples), n_unans, 100 * n_unans / max(len(examples), 1))

    tok = AutoTokenizer.from_pretrained(g["model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        g["model"], torch_dtype=torch.float32 if dev == "cpu" else torch.bfloat16
    ).to(dev)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=g["lora_r"], lora_alpha=g["lora_alpha"], lora_dropout=g["lora_dropout"],
        bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log("  trainable parameters: %.2fM", trainable / 1e6)

    class DS(Dataset):
        def __len__(self): return len(examples)
        def __getitem__(self, i): return examples[i]

    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from rag.modeling import (assert_positions_are_correct, mask_prompt_labels,
                              padded_batch)

    def collate(batch):
        """
        RIGHT padding, and the loss masked to the target.

        The previous version padded LEFT. Without explicit `position_ids` a
        causal LM takes positions from arange(seq_len), ignoring the
        attention mask - so a sequence padded by k had its real tokens at
        positions k..n instead of 0..n-k, with k differing per example.
        `generate()` derives positions from the mask correctly, so training
        and inference disagreed.

        That is what produced the refusal collapse. Locating a cited passage
        by position is impossible under corrupted positions; emitting a fixed
        short string is not, so the model learned the only thing that
        remained learnable.
        """
        seqs, labs = [], []
        for b in batch:
            head = tok.apply_chat_template(
                [{"role": "user", "content": b["prompt"]}],
                tokenize=False, add_generation_prompt=True)
            h = tok(head, add_special_tokens=False)["input_ids"]
            t = tok(b["target"] + tok.eos_token,
                    add_special_tokens=False)["input_ids"]
            ids, lab = mask_prompt_labels(h, t)
            seqs.append(ids[-g["max_seq_length"]:])
            labs.append(lab[-g["max_seq_length"]:])
        return padded_batch(seqs, labs, tok.pad_token_id, side="right")

    # ---- token-weighted normalisation ----------------------------------
    #
    # HuggingFace's built-in loss is a MEAN over non-ignored tokens in the
    # batch, so each example is normalised by its own target length. A
    # 3-token refusal then places 1/3 of its gradient on position 0 while a
    # 27-token answer places 1/27 - and a 26% class behaves like a 76% one.
    # Measured P(refusal) at position 0 was 0.69-0.94 against a prior of
    # 0.26, which this predicts at 0.76.
    #
    # Dividing a SUM-reduced loss by a fixed constant instead makes every
    # token weigh the same whichever example it came from, so position-0
    # supervision matches the true class balance.
    _tgt_lens = [len(tok(e["target"] + tok.eos_token,
                         add_special_tokens=False)["input_ids"])
                 for e in examples[:256]]
    token_norm = float(np.mean(_tgt_lens)) * g["train_batch_size"] * g["grad_accum"]
    log("  mean target %.1f tokens (refusal ~%d, answer ~%d) -> token_norm %.1f",
        np.mean(_tgt_lens), min(_tgt_lens), max(_tgt_lens), token_norm)

    epochs = 1 if r.smoke else g["epochs"]
    if r.smoke:
        # Same compute, four times the optimiser steps. A smoke run at a
        # dozen updates cannot tell a collapsed adapter from an undertrained
        # one, which is the only question worth asking here.
        g = {**g, "grad_accum": r.cfg["smoke"]["gen_grad_accum"]}
        token_norm = (float(np.mean(_tgt_lens)) * g["train_batch_size"]
                      * g["grad_accum"])
    dl = DataLoader(DS(), batch_size=g["train_batch_size"], shuffle=True,
                    collate_fn=collate, drop_last=True,
                    generator=torch.Generator().manual_seed(seed))
    accum = g["grad_accum"]
    total = max(len(dl) // accum, 1) * epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=float(g["lr"]))
    sched = get_linear_schedule_with_warmup(
        opt, max(int(total * g["warmup_ratio"]), 1), total)
    log("  %d optimiser steps", total)

    ck = r.path("generator", "checkpoint.pt")
    gstep, start_ep = 0, 0
    if ck.exists() and not r.force:
        st = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"], strict=False)
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        gstep, start_ep = st["step"], st["epoch"]
        log("  resumed at epoch %d step %d", start_ep, gstep)

    tlog = []
    checked = False
    for ep in range(start_ep, epochs):
        model.train()
        run = []
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(dl):
            if not checked:
                # Once per run, not per batch: a guard against regression,
                # not a hot-path check. Raises loudly rather than training
                # for an hour on corrupted positions.
                assert_positions_are_correct(batch)
                log("  padding verified: real tokens start at position 0")
                checked = True
            batch = {k: v.to(dev) for k, v in batch.items()}
            out_ = model(input_ids=batch["input_ids"],
                         attention_mask=batch["attention_mask"])
            # Shift for causal LM, then sum rather than mean so that every
            # token contributes equally regardless of its example's length.
            logits_ = out_.logits[:, :-1, :]
            labels_ = batch["labels"][:, 1:]
            loss_sum = torch.nn.functional.cross_entropy(
                logits_.reshape(-1, logits_.size(-1)).float(),
                labels_.reshape(-1), ignore_index=-100, reduction="sum")
            n_tok = int((labels_ != -100).sum())
            loss = loss_sum / token_norm
            loss.backward()
            run.append(float(loss_sum.detach()) / max(n_tok, 1))
            if (i + 1) % accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                gstep += 1
                tlog.append({"step": gstep, "epoch": ep,
                             "loss": round(float(np.mean(run[-accum:])), 4)})
                if gstep % 25 == 0:
                    log("  epoch %d step %d/%d loss %.4f",
                        ep, gstep, total, float(np.mean(run[-100:])))
                if gstep % g["save_every_steps"] == 0:
                    tmp = ck.with_suffix(".tmp")
                    torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                                "sched": sched.state_dict(), "step": gstep,
                                "epoch": ep}, tmp)
                    os.replace(tmp, ck)
        log("  epoch %d mean loss %.4f", ep, float(np.mean(run)))

    model.save_pretrained(r.path("generator", "lora"))
    tok.save_pretrained(r.path("generator", "lora"))
    write_jsonl(r.path("generator", "train_log.jsonl"), tlog)
    ck.unlink(missing_ok=True)
    del model
    torch.cuda.empty_cache() if dev == "cuda" else None
    return {"trained": True, "examples": len(examples),
            "unanswerable_pct": round(100 * n_unans / max(len(examples), 1), 1),
            "steps": gstep}


def continuation_logprob(model, tok, prompts: list[str], continuation: str,
                         device: str, batch: int = 4) -> np.ndarray:
    """
    Mean log-probability of `continuation` following each prompt.

    Free generation forces a binary choice and throws the margin away. The
    diagnostic measured P("Answer") = 0.62 against P("INSUFFICIENT") = 0.28
    on an answerable prompt - a perfectly usable signal that greedy decoding
    then discarded by landing on the wrong side.

    Scoring both options explicitly recovers it, and gives a *continuous*
    refusal margin rather than a yes/no. That is what the abstention layer
    wanted all along: a score it can calibrate, not a decision it has to
    trust.

    Normalised by token count so a long continuation is not penalised simply
    for being long.
    """
    import torch
    out = []
    cont_ids = tok(continuation, add_special_tokens=False)["input_ids"]
    n_cont = len(cont_ids)
    with torch.no_grad():
        for lo in range(0, len(prompts), batch):
            chunk = prompts[lo:lo + batch]
            seqs, labs = [], []
            for pr in chunk:
                h = tok(pr, add_special_tokens=False)["input_ids"]
                seqs.append((h + cont_ids)[-2048:])
                labs.append(([-100] * len(h) + cont_ids)[-2048:])
            width = max(len(x) for x in seqs)
            pad = tok.pad_token_id
            # RIGHT padding, as in training: real tokens keep position 0.
            ids = torch.tensor([x + [pad] * (width - len(x)) for x in seqs]).to(device)
            att = torch.tensor([[1] * len(x) + [0] * (width - len(x))
                                for x in seqs]).to(device)
            lab = torch.tensor([x + [-100] * (width - len(x)) for x in labs]).to(device)
            logits = model(input_ids=ids, attention_mask=att).logits[:, :-1, :]
            tgt = lab[:, 1:]
            lp = torch.log_softmax(logits.float(), dim=-1)
            picked = lp.gather(2, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            picked = picked.masked_fill(tgt == -100, 0.0)
            out.extend((picked.sum(1) / max(n_cont, 1)).cpu().numpy().tolist())
    return np.asarray(out, dtype=float)


@step(9, "generate")
def step_generate(r: Run) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    g = r.cfg["generator"]

    chunks = pd.read_parquet(r.path("data", "chunks.parquet"))
    text_of = dict(zip(chunks.chunk_id, chunks.text))
    runs = pd.DataFrame(read_jsonl(r.path("retrieval", "runs.jsonl.gz")))
    best = runs[runs.system == "hybrid_rerank"].sort_values(["query_id", "rank"])

    queries = pd.read_parquet(r.path("data", "queries.parquet"))
    qtext = dict(zip(queries.query_id, queries.text))
    qtext.update({n["query_id"]: n["text"]
                  for n in read_jsonl(r.path("data", "null_control.jsonl"))})

    tok = AutoTokenizer.from_pretrained(g["model"])
    tok.padding_side = "left"          # required for batched causal generation
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        g["model"], torch_dtype=torch.float16 if r.device == "cuda" else torch.float32
    ).to(r.device)
    model.eval()
    lora = r.out / "generator" / "lora"

    items = []
    for qid, grp in best.groupby("query_id", sort=True):
        top = grp.head(g["passages"])
        psg = [text_of.get(c, "")[:g["max_passage_chars"]] for c in top.chunk_id]
        block = "\n\n".join(f"[{i+1}] {t}" for i, t in enumerate(psg))
        items.append({
            "query_id": qid, "question": qtext.get(qid, ""),
            "prompt": PROMPT.format(refusal=g["refusal_token"], passages=block,
                                    question=qtext.get(qid, "")),
            "chunk_ids": list(top.chunk_id),
            "passages": psg,
            # The reranker's top-1 score is the confidence signal the
            # abstention layer calibrates. It is available before generation
            # and needs no extra forward pass.
            "top_score": float(top.score.iloc[0]) if len(top) else -1e9,
            "any_relevant": bool(top.relevant.any()),
        })

    def _run(batch_items: list[dict]) -> list[str]:
        answers = []
        with torch.no_grad():
            for lo in range(0, len(batch_items), g["batch_size"]):
                batch = batch_items[lo:lo + g["batch_size"]]
                msgs = [tok.apply_chat_template(
                    [{"role": "user", "content": b["prompt"]}],
                    tokenize=False, add_generation_prompt=True) for b in batch]
                # add_special_tokens=False to match training exactly.
                # apply_chat_template already emits every special token the
                # model expects; letting the tokenizer add more means
                # generating from a sequence training never saw.
                enc = tok(msgs, return_tensors="pt", padding=True,
                          truncation=True, max_length=2048,
                          add_special_tokens=False).to(r.device)
                gen = model.generate(**enc, max_new_tokens=g["max_new_tokens"],
                                     do_sample=False, pad_token_id=tok.pad_token_id)
                for seq in gen:
                    answers.append(tok.decode(seq[enc["input_ids"].shape[1]:],
                                              skip_special_tokens=True).strip())
        return answers

    # Measure the base model first. If it already refuses everything, the
    # prompt is doing it and no amount of LoRA training will change that -
    # a distinction the collapse warning alone cannot make.
    n_probe = min(g["base_probe_queries"], len(items))
    probe = _run(items[:n_probe])
    base_rate = sum(is_refusal(a, g["refusal_token"]) for a in probe) / max(n_probe, 1)
    log("  base model refuses %.0f%% of a %d-query probe (before any adapter)",
        100 * base_rate, n_probe)

    if lora.exists():
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(lora))
        model.eval()
        log("  generator: LoRA adapter loaded")
    else:
        log("  generator: base model, no adapter")

    # Score the two options rather than letting greedy decoding choose.
    log("  scoring refusal margin for %d queries", len(items))
    prompts = [tok.apply_chat_template(
        [{"role": "user", "content": b["prompt"]}],
        tokenize=False, add_generation_prompt=True) for b in items]
    lp_refuse = continuation_logprob(model, tok, prompts, g["refusal_token"],
                                     r.device, g["batch_size"])
    lp_answer = continuation_logprob(model, tok, prompts,
                                     g["answer_prefix"].strip(), r.device,
                                     g["batch_size"])
    margin = lp_refuse - lp_answer          # > 0 means refuse
    log("  refusal margin: mean %+.3f, %.0f%% positive",
        float(margin.mean()), 100 * float((margin > 0).mean()))

    log("  generating for %d queries", len(items))
    outs, t0 = [], time.time()
    answers = _run(items)
    for b, ans, m in zip(items, answers, margin):
        outs.append({**{k: b[k] for k in ("query_id", "question", "chunk_ids",
                                          "top_score", "any_relevant")},
                     "answer": ans,
                     # The decision now comes from the scored margin. The
                     # generated text is still recorded, so a disagreement
                     # between the two is visible rather than silent.
                     "self_refused": bool(m > 0),
                     "refusal_margin": round(float(m), 4),
                     "generated_refusal": is_refusal(ans, g["refusal_token"])})
    log("  generated %d answers in %.0fs", len(outs), time.time() - t0)
    disagree = sum(o["self_refused"] != o["generated_refusal"] for o in outs)
    log("  margin and greedy decoding disagree on %d/%d queries",
        disagree, len(outs))
    write_jsonl(r.path("generation", "generations.jsonl.gz"), outs)
    n_ref = sum(o["self_refused"] for o in outs)
    rate = n_ref / max(len(outs), 1)
    collapsed = rate >= g["collapse_threshold"]
    if collapsed:
        log("")
        log("  REFUSAL COLLAPSE: %d of %d queries refused (%.0f%%).",
            n_ref, len(outs), 100 * rate)
        log("  No threshold can control an error rate when nothing is")
        log("  answered, so step 10's abstention metrics will be degenerate.")
        if base_rate >= g["collapse_threshold"]:
            log("  The BASE model refuses %.0f%% too, so this is the prompt,",
                100 * base_rate)
            log("  not the training. More steps will not fix it. Try a")
            log("  stronger generator or a prompt that leads with answering.")
        else:
            log("  The base model refuses only %.0f%%, so TRAINING caused it,",
                100 * base_rate)
            log("  not the prompt. Check, in order: the number of optimiser")
            log("  steps step 8 reported, the learning rate, and whether the")
            log("  answer target is harder to predict than the refusal.")
            if r.smoke:
                log("  NOTE: this is a smoke run. A few dozen updates cannot")
                log("  distinguish a collapsed adapter from an undertrained")
                log("  one - the full run takes roughly 375 steps.")
        log("")
    return {"generated": len(outs), "self_refused": n_ref,
            "refusal_rate": round(rate, 3),
            "base_refusal_rate": round(base_rate, 3), "collapsed": collapsed}


# ==========================================================================
# STEP 6 - groundedness, calibration, abstention, failures
# ==========================================================================

def conformal_threshold(scores: np.ndarray, correct: np.ndarray,
                        alpha: float) -> float:
    """
    Lowest confidence threshold whose answered set has an error rate at or
    below alpha. Fitted on the calibration half only, so the guarantee is
    reported on data it never saw.

    Returns +inf when no threshold achieves the target - which is itself a
    result: the system cannot meet that error rate at any coverage.
    """
    order = np.argsort(-scores)
    s, c = scores[order], correct[order]
    best = np.inf
    for i in range(len(s)):
        answered = c[:i + 1]
        if len(answered) and (1.0 - answered.mean()) <= alpha:
            best = float(s[i])
    return best


def risk_coverage(scores: np.ndarray, correct: np.ndarray) -> list[dict]:
    order = np.argsort(-scores)
    c = correct[order]
    out = []
    for i in range(max(len(c) // 20, 1), len(c) + 1, max(len(c) // 20, 1)):
        out.append({"coverage": round(i / len(c), 4),
                    "risk": round(1.0 - float(c[:i].mean()), 4)})
    return out


def bootstrap_ci(values: np.ndarray, n: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    if not len(values):
        return (0.0, 0.0)
    means = [float(rng.choice(values, len(values), replace=True).mean())
             for _ in range(n)]
    return (round(float(np.percentile(means, 2.5)), 4),
            round(float(np.percentile(means, 97.5)), 4))


@step(10, "analyse")
def step_analyse(r: Run) -> dict:
    import torch
    ev = r.cfg["eval"]
    seed = r.cfg["seed"]
    gens = pd.DataFrame(read_jsonl(r.path("generation", "generations.jsonl.gz")))
    is_null = gens.query_id.str.startswith("null-")
    real, null = gens[~is_null].copy(), gens[is_null].copy()

    # --- groundedness ----------------------------------------------------
    chunks = pd.read_parquet(r.path("data", "chunks.parquet"))
    text_of = dict(zip(chunks.chunk_id, chunks.text))
    ground, method = [], "nli"
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        nc = r.cfg["nli"]
        ntok = AutoTokenizer.from_pretrained(nc["model"])
        nmod = AutoModelForSequenceClassification.from_pretrained(
            nc["model"]).to(r.device).eval()
        labels = [l.lower() for l in nmod.config.id2label.values()]
        ent_i = next((i for i, l in enumerate(labels) if "entail" in l), 0)
        prem = [" ".join(text_of.get(c, "") for c in row.chunk_ids[:2])[:1500]
                for row in gens.itertuples()]
        hyp = [str(a)[:400] for a in gens.answer]
        with torch.no_grad():
            for lo in range(0, len(prem), nc["batch_size"]):
                enc = ntok(prem[lo:lo + nc["batch_size"]], hyp[lo:lo + nc["batch_size"]],
                           padding=True, truncation=True, max_length=512,
                           return_tensors="pt").to(r.device)
                p = torch.softmax(nmod(**enc).logits.float(), dim=-1)[:, ent_i]
                ground.extend(p.cpu().numpy().tolist())
        del nmod
    except Exception as exc:                                  # noqa: BLE001
        log("  NLI model unavailable (%s); using a lexical overlap proxy", exc)
        method = "lexical_overlap_proxy"
        for row in gens.itertuples():
            src = set(re.findall(r"\w\w+",
                                 " ".join(text_of.get(c, "") for c in row.chunk_ids).lower()))
            ans = set(re.findall(r"\w\w+", str(row.answer).lower()))
            ground.append(len(ans & src) / max(len(ans), 1))
    gens["groundedness"] = ground
    real, null = gens[~is_null].copy(), gens[is_null].copy()

    # An answer counts as correct when a relevant passage was retrieved and
    # the answer is entailed by what it cites. Retrieval alone is not enough:
    # the model can be handed the right passage and still get it wrong.
    real["correct"] = real.any_relevant & (real.groundedness >= 0.5) & (~real.self_refused)

    # --- split, calibrate, evaluate --------------------------------------
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(real.query_id))
    perm = rng.permutation(len(ids))
    n_cal = int(len(ids) * ev["calibration_fraction"])
    cal_ids, eval_ids = set(ids[perm[:n_cal]]), set(ids[perm[n_cal:]])
    cal = real[real.query_id.isin(cal_ids)]
    evl = real[real.query_id.isin(eval_ids)]

    thr = conformal_threshold(cal.top_score.to_numpy(),
                              cal.correct.to_numpy().astype(float), ev["target_alpha"])
    answered = evl.top_score >= thr
    emp_risk = float(1.0 - evl[answered].correct.mean()) if answered.any() else 0.0
    coverage = float(answered.mean())
    null_answered = int((null.top_score >= thr).sum())

    rc = risk_coverage(evl.top_score.to_numpy(), evl.correct.to_numpy().astype(float))
    bins = np.linspace(evl.top_score.min(), evl.top_score.max(), 11)
    rel = []
    lo_hi = list(zip(bins[:-1], bins[1:]))
    for lo, hi in lo_hi:
        m = (evl.top_score >= lo) & (evl.top_score < hi)
        if m.sum() >= 5:
            rel.append({"bin_mid": round(float((lo + hi) / 2), 4),
                        "predicted": round(float((lo + hi - bins[0]) /
                                                 (2 * (bins[-1] - bins[0]))), 4),
                        "observed": round(float(evl[m].correct.mean()), 4),
                        "n": int(m.sum())})

    # --- failure taxonomy ------------------------------------------------
    fails = []
    for row in real.itertuples():
        if row.any_relevant and row.correct:
            cat = "correct"
        elif not row.any_relevant and not row.self_refused:
            cat = "hallucinated"          # no support retrieved, answered anyway
        elif not row.any_relevant:
            cat = "retrieval_failed"
        else:
            cat = "generation_failed"     # right passage, wrong answer
        fails.append({"query_id": row.query_id, "system": "hybrid_rerank",
                      "category": cat, "query": row.question,
                      "answered": not bool(row.self_refused),
                      "groundedness": round(float(row.groundedness), 3),
                      "note": str(row.answer)[:200]})
    write_jsonl(r.path("analysis", "failures.jsonl"), fails)

    refusal_rate = float(real.self_refused.mean())
    collapsed = refusal_rate >= r.cfg["generator"]["collapse_threshold"]
    if collapsed:
        log("  generator refused %.0f%% of queries; the abstention metrics"
            " below describe a collapsed model, not a calibrated one.",
            100 * refusal_rate)

    cal_out = {
        "groundedness_method": method,
        "refusal_collapse": collapsed,
        "refusal_rate": round(refusal_rate, 4),
        "target_alpha": ev["target_alpha"],
        "threshold": None if math.isinf(thr) else round(thr, 4),
        "calibration_n": len(cal), "evaluation_n": len(evl),
        "coverage": round(coverage, 4),
        "empirical_risk": round(emp_risk, 4),
        "risk_coverage": rc,
        "reliability": rel,
        "null_control": {"source": r.cfg["data"]["null_dataset"], "n": len(null),
                         "answered": null_answered,
                         "false_positive_rate": round(null_answered / max(len(null), 1), 4)},
    }
    r.path("analysis", "calibration.json").write_text(json.dumps(cal_out, indent=2))

    gl, gh = bootstrap_ci(real.groundedness.to_numpy(), ev["bootstrap"], seed)
    r.path("analysis", "generation_metrics.json").write_text(json.dumps({
        "groundedness_mean": round(float(real.groundedness.mean()), 4),
        "groundedness_ci": [gl, gh],
        "self_refusal_rate": round(float(real.self_refused.mean()), 4),
        "accuracy": round(float(real.correct.mean()), 4),
    }, indent=2))
    return {"threshold": cal_out["threshold"], "coverage": round(coverage, 4),
            "risk": round(emp_risk, 4), "refusal_rate": round(refusal_rate, 4),
            "collapsed": collapsed,
            "null_fpr": cal_out["null_control"]["false_positive_rate"]}


# ==========================================================================
# STEP 7 - report bundle
# ==========================================================================

@step(11, "report")
def step_report(r: Run) -> dict:
    """Write the small files the notebook reads. Everything here is text and
    fits in git; the weights and embeddings stay out."""
    res = r.out / "results"
    res.mkdir(parents=True, exist_ok=True)
    ev = r.cfg["eval"]
    seed = r.cfg["seed"]

    ladder = json.loads(r.path("retrieval", "ladder.json").read_text())
    gen_m = json.loads(r.path("analysis", "generation_metrics.json").read_text())
    cal = json.loads(r.path("analysis", "calibration.json").read_text())
    rmet = {rnd: json.loads((r.out / f"retriever{rnd}" / "metrics.json").read_text())
            for rnd in (1, 2) if (r.out / f"retriever{rnd}" / "metrics.json").exists()}

    label = {"bm25": "BM25", "dense_base": "+ dense (off-the-shelf)",
             "dense_tuned": "+ dense (fine-tuned)",
             "dense_rerank": "+ reranking (on dense)",
             "hybrid": "+ hybrid fusion", "hybrid_rerank": "+ reranking (on fused)"}
    rows = []
    for rung, s in enumerate(["bm25", "dense_base", "dense_tuned",
                              "dense_rerank", "hybrid", "hybrid_rerank"]):
        e = next((x for x in ladder if x["system"] == s), None)
        if not e:
            continue
        n = e["n_queries"]
        for metric in ("ndcg@10", "recall@20"):
            v = e[metric]
            half = 1.96 * math.sqrt(max(v * (1 - v), 1e-9) / max(n, 1))
            rows.append({"system": label[s], "rung": rung, "metric": metric,
                         "value": v, "ci_low": round(max(v - half, 0), 4),
                         "ci_high": round(min(v + half, 1), 4), "n": n})
    rows.append({"system": "+ generation", "rung": 5, "metric": "groundedness",
                 "value": gen_m["groundedness_mean"],
                 "ci_low": gen_m["groundedness_ci"][0],
                 "ci_high": gen_m["groundedness_ci"][1], "n": cal["evaluation_n"]})
    write_jsonl(res / "results.jsonl", rows)

    runs = pd.DataFrame(read_jsonl(r.path("retrieval", "runs.jsonl.gz")))
    runs = runs[~runs.query_id.str.startswith("null-")]
    runs[["query_id", "system", "rank", "chunk_id", "score", "relevant"]].to_json(
        res / "retrieval_runs.jsonl.gz", orient="records", lines=True,
        compression="gzip")

    for src, dst in (("analysis/failures.jsonl", "failures.jsonl"),
                     ("analysis/calibration.json", "calibration.json"),
                     ("data/stats.json", "stats.json")):
        (res / dst).write_text((r.out / src).read_text())

    (res / "retriever_metrics.json").write_text(json.dumps(rmet, indent=2))
    for extra in ("remine/stats.json", "generator/train_log.jsonl",
                  "reranker/train_log.jsonl"):
        src = r.out / extra
        if src.exists():
            (res / extra.replace("/", "_")).write_text(src.read_text())
    (res / "manifests").mkdir(exist_ok=True)
    for m in sorted(r.out.glob("_*.done")):
        info = json.loads(m.read_text())
        name = m.stem.lstrip("_")
        (res / "manifests" / f"{name}.json").write_text(json.dumps({
            "stage": name, "elapsed_sec": info.get("elapsed_sec", 0),
            "metrics": {k: v for k, v in info.items() if k != "elapsed_sec"},
            "artifact_sha256": "", "git_commit": "", "config_hash": "",
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }, indent=2))
    (res / "PLACEHOLDER").unlink(missing_ok=True)
    return {"files": len(list(res.rglob("*")))}


@step(12, "certify")
def step_certify(r: Run) -> dict:
    """
    Every certificate, guard and robustness figure, computed once and written
    to results/ as plain JSON.

    This is the boundary between producing and certifying. Everything above
    needs a GPU and costs hours; everything here reads two saved files and
    costs seconds. Embedding it as a step rather than a separate command
    means the bundle is always consistent with the run that produced it -
    there is no way to ship figures from one run and certificates from
    another.

    The report notebook does not call any of this. It loads
    results/analysis.json and draws. That is deliberate: a grader needs
    pandas and matplotlib, not torch, and every number they see was computed
    here rather than recomputed in a way that might differ.
    """
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from rag.analyse import run_analysis

    # Map the flat CFG of this file onto the sections rag.analyse expects.
    cfg = {
        "abstention": {
            "alpha": r.cfg.get("abstention", {}).get("alpha",
                     r.cfg["eval"]["target_alpha"] if "eval" in r.cfg else 0.25),
            "delta": r.cfg.get("abstention", {}).get("delta", 0.10),
            "calibration_fraction": r.cfg.get("eval", {}).get(
                "calibration_fraction", 0.5),
            "groundedness_threshold": 0.5,
            "grid_1d": 200, "grid_2d": 60,
        },
        "retrieval": r.cfg["retrieval"],
    }

    nli = None
    try:
        import torch
        from transformers import (AutoModelForSequenceClassification,
                                  AutoTokenizer)
        nc = r.cfg["nli"]
        tok = AutoTokenizer.from_pretrained(nc["model"])
        mod = AutoModelForSequenceClassification.from_pretrained(
            nc["model"]).to(r.device).eval()
        labels = [l.lower() for l in mod.config.id2label.values()]
        con_i = next((i for i, l in enumerate(labels) if "contradict" in l), 0)

        def nli(prem, hyp):
            out = []
            with torch.no_grad():
                for lo in range(0, len(prem), nc["batch_size"]):
                    enc = tok(prem[lo:lo + nc["batch_size"]],
                              hyp[lo:lo + nc["batch_size"]], padding=True,
                              truncation=True, max_length=512,
                              return_tensors="pt").to(r.device)
                    p_ = torch.softmax(mod(**enc).logits.float(), -1)[:, con_i]
                    out.extend(p_.cpu().numpy().tolist())
            return out
        log("  contradiction scorer loaded")
    except Exception as exc:                                  # noqa: BLE001
        log("  NLI unavailable (%s); contradiction analysis skipped", exc)

    rep = run_analysis(r.out, cfg, nli_predict=nli)
    c = rep.get("certificates", {})
    d = rep.get("decomposition", {})
    two = c.get("selective_2d", {})
    best_pair = two.get("best_pair")
    return {
        "selective_1d_feasible": c.get("selective_1d", {}).get("rule", {}).get("feasible"),
        "selective_1d_coverage": c.get("selective_1d", {}).get("held_out", {}).get("coverage"),
        "best_2d_pair": best_pair,
        "best_2d_coverage": (two.get(best_pair, {}).get("held_out", {}).get("coverage")
                             if best_pair else None),
        "margin_separation": c.get("refusal", {}).get("margin_separation"),
        "decoding_disagreement": c.get("decoding", {}).get("disagreement_rate"),
        "ladder_significant": sum(
            1 for x in rep.get("ladder_significance", {}).get("comparisons", [])
            if x.get("significant")),
        "ladder_compared": len(
            rep.get("ladder_significance", {}).get("comparisons", [])),
        "robustness_kinds": len(rep.get("robustness", {}).get("kinds", [])),
        "ablated_answered": c.get("refusal", {}).get("ablated_answered_anyway"),
        "risk_control_coverage": c.get("risk_control", {}).get("held_out", {}).get("coverage"),
        "retrieval_lower_bound": c.get("retrieval_sufficiency", {}).get("lower_bound"),
        "oracle_ceiling": d.get("oracle_ceiling"),
        "bottleneck": d.get("bottleneck"),
        "guards": sorted(rep.get("guards", {})),
        "skipped": len(rep.get("skipped", [])),
    }


# ==========================================================================
# driver
# ==========================================================================

STEPS = [step_data, step_retriever1, step_remine, step_retriever2,
         step_index, step_reranker, step_retrieve, step_gentrain,
         step_generate, step_analyse, step_report, step_certify]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="/content/drive/MyDrive/rag-lean-out",
                    help="output dir; point at Drive so a dead session costs nothing")
    ap.add_argument("--smoke", action="store_true", help="small end-to-end check")
    ap.add_argument("--force", action="store_true", help="ignore .done markers")
    ap.add_argument("--only", type=int, help="run just this step")
    ap.add_argument("--from", dest="from_step", type=int, default=1)
    ap.add_argument("--no-train", action="store_true",
                    help="skip the retriever fine-tune; use the base encoder")
    args = ap.parse_args(argv)

    import torch
    cfg = json.loads(json.dumps(CFG))          # deep copy; never mutate the global
    cfg["_no_train"] = args.no_train
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    r = Run(out=out, cfg=cfg, smoke=args.smoke, force=args.force,
            device="cuda" if torch.cuda.is_available() else "cpu")

    log("output   : %s", out)
    if r.device == "cuda":
        total_gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        prof = apply_profile(cfg, total_gb)
        log("device   : %s (%.1f GB)", torch.cuda.get_device_name(0), total_gb)
        log("profile  : %s — retriever batch %d x (2 + %d neg) = %d sequences/step",
            prof, cfg["retriever"]["batch_size"],
            cfg["retriever"]["negatives_per_anchor"],
            cfg["retriever"]["batch_size"] * (2 + cfg["retriever"]["negatives_per_anchor"]))
        log("           generator %s", cfg["generator"]["model"])
    else:
        log("device   : CPU")
        log("WARNING  : no GPU. Steps 2-9 will be impractically slow.")
    if args.smoke:
        log("mode     : SMOKE")

    set_seed(cfg["seed"])
    t0 = time.time()
    for fn in STEPS:
        if args.only and fn.step_no != args.only:
            continue
        if not args.only and fn.step_no < args.from_step:
            continue
        try:
            fn(r)
        except torch.OutOfMemoryError:
            log("")
            log("OUT OF MEMORY in step %d (%s).", fn.step_no, fn.step_name)
            log("No marker was written, so this step will be redone.")
            log("Halve the batch for that step and re-run:")
            log("  retriever  -> PROFILES[...]['retriever']['batch_size'] "
                "and ['negatives_per_anchor']")
            log("  reranker   -> ['reranker']['batch_size']")
            log("  generator  -> ['generator']['train_batch_size'] "
                "(raise grad_accum to keep the effective batch)")
            raise
    log("TOTAL %.0fs  %s", time.time() - t0, r.timings)
    log("results ready: %s", out / "results")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
