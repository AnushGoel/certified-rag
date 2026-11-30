#!/usr/bin/env python3
"""
Generate synthetic scaffolding in results/ so the report notebook runs before
the pipeline has produced anything.

    python src/make_placeholder_results.py

Writes a `PLACEHOLDER` marker. While it exists the notebook shows a red banner
on every run stating the figures are fabricated. Step 11 of run_rag.py
overwrites results/ and removes the marker.

The point is to build and debug the notebook against the real schemas now,
rather than writing it under deadline once results land.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
RNG = np.random.default_rng(20261129)

LADDER = [("BM25", 0), ("+ dense (off-the-shelf)", 1), ("+ dense (fine-tuned)", 2),
          ("+ hybrid fusion", 3), ("+ reranking", 4)]


def jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "PLACEHOLDER").write_text(
        "Synthetic scaffolding. run_rag.py step 11 overwrites this.\n")

    # -- ablation ladder --------------------------------------------------
    base = {"ndcg@10": 0.401, "recall@20": 0.728}
    gain = {"ndcg@10": [0, .000, .018, .031, .058],
            "recall@20": [0, .004, .026, .044, .044]}
    rows = []
    for metric, b in base.items():
        for (name, rung), g in zip(LADDER, gain[metric]):
            v = b + g
            half = 1.96 * ((v * (1 - v) / 648) ** 0.5)
            rows.append({"system": name, "rung": rung, "metric": metric,
                         "value": round(v, 4), "ci_low": round(v - half, 4),
                         "ci_high": round(v + half, 4), "n": 648})
    rows.append({"system": "+ generation", "rung": 5, "metric": "groundedness",
                 "value": 0.642, "ci_low": 0.606, "ci_high": 0.678, "n": 324})
    jsonl(OUT / "results.jsonl", rows)

    # -- per-query retrieval runs -----------------------------------------
    runs, n_q, depth = [], 648, 50
    for name, strength in (("bm25", 0.9), ("dense_tuned", 1.4),
                           ("hybrid_rerank", 2.3)):
        for q in range(n_q):
            n_rel = int(RNG.choice([1, 2, 3, 4], p=[.42, .33, .17, .08]))
            ranks = set(1 + np.minimum(
                RNG.exponential(depth / (2 * strength), n_rel).astype(int), depth - 1))
            for rank in range(1, depth + 1):
                rel = rank in ranks
                runs.append({"query_id": f"q{q}", "system": name, "rank": rank,
                             "chunk_id": f"c{RNG.integers(0, 78000)}#0",
                             "score": round(float(np.clip(
                                 RNG.normal(2.2 if rel else 0.4, 0.9) - 0.03 * rank,
                                 -4, 8)), 4),
                             "relevant": bool(rel)})
    pd.DataFrame(runs).to_json(OUT / "retrieval_runs.jsonl.gz", orient="records",
                               lines=True, compression="gzip")

    # -- failures, with the refusal signal --------------------------------
    cats = ["correct", "retrieval_failed", "generation_failed", "hallucinated"]
    notes = {"correct": "answer entailed by the cited passage",
             "retrieval_failed": "no relevant passage in the top 50; refused",
             "generation_failed": "correct passage retrieved, answer wrong",
             "hallucinated": "no support retrieved, answered anyway"}
    queries = ["how is a roth conversion taxed",
               "what is the expense ratio of an index fund",
               "when does a wash sale apply",
               "difference between an etf and a mutual fund",
               "how is margin interest calculated"]
    picks = RNG.choice(cats, size=648, p=[.58, .29, .09, .04])
    fails = []
    for i, c in enumerate(picks):
        # Refusal is correlated with absent support, which is the behaviour
        # the training is meant to induce.
        refused = (c == "retrieval_failed") or (c == "correct" and RNG.random() < .04)
        fails.append({"query_id": f"q{i}", "system": "hybrid_rerank", "category": c,
                      "query": queries[i % len(queries)],
                      "answered": not bool(refused),
                      "groundedness": round(float(np.clip(
                          RNG.normal(0.78 if c == "correct" else 0.34, 0.18), 0, 1)), 3),
                      "note": notes[c]})
    jsonl(OUT / "failures.jsonl", fails)

    # -- calibration and abstention ---------------------------------------
    cov = np.linspace(0.05, 1.0, 20)
    risk = np.clip(0.02 + 0.30 * cov ** 2.0 + RNG.normal(0, .004, cov.size), 0, 1)
    mids = np.linspace(0.05, 0.95, 10)
    obs = np.clip(mids - 0.07 * np.sin(np.pi * mids) + RNG.normal(0, .02, mids.size), 0, 1)
    (OUT / "calibration.json").write_text(json.dumps({
        "groundedness_method": "nli", "target_alpha": 0.10, "threshold": 1.874,
        "calibration_n": 324, "evaluation_n": 324,
        "coverage": 0.612, "empirical_risk": 0.094,
        "risk_coverage": [{"coverage": round(float(c), 4), "risk": round(float(x), 4)}
                          for c, x in zip(cov, risk)],
        "reliability": [{"bin_mid": round(float(m), 3), "predicted": round(float(m), 3),
                         "observed": round(float(o), 3), "n": int(RNG.integers(18, 52))}
                        for m, o in zip(mids, obs)],
        "null_control": {"source": "nfcorpus", "n": 200, "answered": 9,
                         "false_positive_rate": 0.045},
    }, indent=2))

    (OUT / "generation_metrics.json").write_text(json.dumps({
        "groundedness_mean": 0.642, "groundedness_ci": [0.606, 0.678],
        "self_refusal_rate": 0.296, "accuracy": 0.541,
    }, indent=2))

    # -- corpus stats, matching the real run ------------------------------
    (OUT / "stats.json").write_text(json.dumps({
        "n_documents": 57638, "n_chunks": 78423, "chunks_per_doc": 1.361,
        "single_chunk_docs_pct": 77.6,
        "chunk_tokens": {"n": 78423, "mean": 134.02, "std": 58.55, "min": 4,
                         "p50": 130, "p95": 200, "max": 229},
        "query_chars": {"n": 6648, "mean": 61.71, "std": 22.81, "min": 14,
                        "p50": 60, "p95": 103, "max": 166},
        "n_queries_by_split": {"train": 5500, "dev": 500, "test": 648},
        "n_train_pairs": 5497,
        "positives_per_query": {"n": 5497, "mean": 4.12, "std": 4.09, "min": 1,
                                "p50": 3, "p95": 11, "max": 60},
        "negatives_per_query": {"n": 5497, "mean": 16.0, "std": 0.0, "min": 16,
                                "p50": 16, "p95": 16, "max": 16},
        "n_null_control": 200,
    }, indent=2))

    # -- the two-round retriever experiment -------------------------------
    (OUT / "retriever_metrics.json").write_text(json.dumps({
        "1": {"baseline": {"recall@20": 0.728, "ndcg@10": 0.4014},
              "final": {"recall@20": 0.714, "ndcg@10": 0.3959},
              "trained": True, "round": 1, "n_triples": 20418, "steps": 850,
              "delta_recall@20": -0.014},
        "2": {"baseline": {"recall@20": 0.714, "ndcg@10": 0.3959},
              "final": {"recall@20": 0.754, "ndcg@10": 0.4187},
              "trained": True, "round": 2, "n_triples": 20418, "steps": 850,
              "delta_recall@20": 0.040},
    }, indent=2))

    (OUT / "remine_stats.json").write_text(json.dumps({
        "queries": 5497,
        "negatives_per_query": {"n": 5497, "mean": 16.0, "std": 0.0, "min": 16,
                                "p50": 16, "p95": 16, "max": 16},
        "overlap_with_bm25_negatives": {"n": 5497, "mean": 0.11, "std": 0.09,
                                        "min": 0.0, "p50": 0.06, "p95": 0.31,
                                        "max": 0.69},
    }, indent=2))

    # -- embedding geometry ------------------------------------------------
    labels = ["taxes", "retirement", "investing", "credit"]
    proj = []
    for model, spread in (("public checkpoint", 2.4), ("after round 2", 0.95)):
        for j, lab in enumerate(labels):
            cx = 4 * np.cos(2 * np.pi * j / 4)
            cy = 4 * np.sin(2 * np.pi * j / 4)
            for _ in range(140):
                proj.append({"model": model, "label": lab,
                             "x": float(cx + RNG.normal(0, spread)),
                             "y": float(cy + RNG.normal(0, spread))})
    pd.DataFrame(proj).to_json(OUT / "embedding_proj.jsonl.gz", orient="records",
                               lines=True, compression="gzip")

    # -- manifests for the pipeline-status figure --------------------------
    md = OUT / "manifests"
    md.mkdir(exist_ok=True)
    t0 = datetime(2026, 12, 3, 9, 0, tzinfo=timezone.utc)
    done = [("1_data", 95), ("2_retriever1", 3010), ("3_remine", 470),
            ("4_retriever2", 2980), ("5_index", 360), ("6_reranker", 2640)]
    for i, (name, secs) in enumerate(done):
        (md / f"{name}.json").write_text(json.dumps({
            "stage": name, "elapsed_sec": secs, "metrics": {},
            "artifact_sha256": f"{RNG.integers(16**15):x}".zfill(64)[:64],
            "git_commit": "0" * 40, "config_hash": "placeholder",
            "finished_at": (t0 + timedelta(seconds=sum(d[1] for d in done[:i+1]))
                            ).isoformat(timespec="seconds"),
        }, indent=2))

    print(f"placeholder results written to {OUT}")
    total = 0
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            total += p.stat().st_size
            print(f"  {str(p.relative_to(OUT)):32s} {p.stat().st_size:>9,d} B")
    print(f"\n  total {total/1024:,.0f} KB — small enough for git")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
