"""
Single source of truth, plus hardware profiles.

Memory per contrastive step is `batch * (2 + negatives_per_anchor)` sequences,
all holding activations until the backward pass. At 48 x 6 = 288 sequences of
256 tokens through a 768-hidden encoder that is roughly 14 GB, which a 15 GB
T4 does not have. Rather than pick one number and hope, the memory-bound
settings scale to the card that is actually present.
"""

from __future__ import annotations

import copy

CFG = {
    "seed": 20261129,

    "data": {
        "dataset": "fiqa",
        "ood_dataset": "nfcorpus",
        "ood_n": 200,
        "chunk_tokens": 200,
        "chunk_overlap": 20,
        "min_chunk_chars": 20,
        "min_chunk_tokens": 50,
        # Held-out queries whose relevant documents are REMOVED from the
        # index. Unanswerable, but in-domain and phrased like every other
        # query - a far tighter control than out-of-domain queries, which
        # are trivially refusable and only establish a floor.
        "ablated_n": 150,
    },

    "bm25": {"k1": 1.2, "b": 0.75, "top_k": 100, "skip_top": 3,
             "negatives_per_query": 16, "max_query_terms": 64},

    "retriever": {
        "base_model": "BAAI/bge-base-en-v1.5",
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "passage_prefix": "",
        "max_seq_length": 256,
        "batch_size": 32,
        "negatives_per_anchor": 2,
        "epochs": 2,
        "lr": 8.0e-6,
        "warmup_ratio": 0.1,
        "weight_decay": 0.01,
        "temperature": 0.04,
        "grad_clip": 1.0,
        "max_positives_per_query": 6,
        "eval_metric": "ndcg@10",
        "patience": 1,
        "save_every_steps": 100,
        "dev_corpus_size": 20000,
        "encode_batch": 128,
        "round2": {"lr": 5.0e-6, "epochs": 2},
    },

    "remine": {"depth": 120, "skip_top": 15, "negatives_per_query": 16},

    "reranker": {
        "model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "max_seq_length": 256, "batch_size": 32, "train": True,
        "lr": 1.0e-5, "epochs": 2, "negatives_per_query": 6,
        "warmup_ratio": 0.1, "save_every_steps": 200,
    },

    "generator": {
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "max_new_tokens": 96, "batch_size": 4, "passages": 5,
        "max_passage_chars": 650, "refusal_token": "INSUFFICIENT",
        "answer_prefix": "Answer: ", "answer_words": 25,
        "train": True, "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
        "lr": 5.0e-5, "warmup_ratio": 0.15, "epochs": 1,
        "train_batch_size": 1, "grad_accum": 16, "max_seq_length": 1024,
        "max_examples": 6000, "unanswerable_fraction": 0.25,
        "save_every_steps": 150, "collapse_threshold": 0.90,
        "base_probe_queries": 24,
        # Context slots filled with mined hard negatives; the rest are
        # ordinary corpus chunks. Filling every slot with the retriever's
        # hardest confusions trains on contexts strictly harder than any the
        # generator meets after reranking, and it learns the only lesson
        # such contexts support: refuse.
        "hard_distractor_fraction": 0.4,
    },

    "nli": {"model": "cross-encoder/nli-deberta-v3-small", "batch_size": 32},

    "retrieval": {"candidates": 50, "rrf_k": 60, "ks": [1, 5, 10, 20, 50]},

    "abstention": {
        "calibration_fraction": 0.5,
        "alpha": 0.25,           # tolerated error rate among answered queries
        "delta": 0.10,           # confidence that the bound holds
        "grid_1d": 200,
        "grid_2d": 60,
        "groundedness_threshold": 0.5,
        "bootstrap": 1000,
    },

    "smoke": {"corpus_docs": 3000, "train_queries": 200, "test_queries": 60,
              "ood_n": 20, "ablated_n": 20, "triples": 400, "epochs": 1,
              "dev_corpus_size": 4000, "rerank_pairs": 600,
              "gen_examples": 400, "gen_grad_accum": 4},
}

PROFILES = {
    "small": {   # <= 16 GB: T4, V100
        "retriever": {"batch_size": 32, "negatives_per_anchor": 2,
                      "encode_batch": 128},
        "reranker": {"batch_size": 32},
        "generator": {"model": "Qwen/Qwen2.5-0.5B-Instruct",
                      "train_batch_size": 1, "grad_accum": 16, "batch_size": 4},
        "nli": {"batch_size": 32},
    },
    "large": {   # > 16 GB: L4, A100
        "retriever": {"batch_size": 48, "negatives_per_anchor": 4,
                      "encode_batch": 192},
        "reranker": {"batch_size": 64},
        "generator": {"model": "Qwen/Qwen2.5-1.5B-Instruct",
                      "train_batch_size": 2, "grad_accum": 8, "batch_size": 8},
        "nli": {"batch_size": 64},
    },
}


def load(total_gb: float | None = None) -> tuple[dict, str]:
    """A fresh deep copy, scaled to the GPU. The global is never mutated."""
    cfg = copy.deepcopy(CFG)
    if total_gb is None:
        return cfg, "cpu"
    name = "small" if total_gb <= 17 else "large"
    for section, values in PROFILES[name].items():
        cfg[section].update(values)
    return cfg, name


def sequences_per_step(cfg: dict) -> int:
    r = cfg["retriever"]
    return r["batch_size"] * (2 + r["negatives_per_anchor"])
