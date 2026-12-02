"""
Everything the system claims, computed from saved artifacts.

The pipeline *produces*; this module *certifies*. The boundary is deliberate
and it is the single most useful structural decision in the project.

Producing costs hours of GPU and cannot be repeated casually. Certifying
reads two files and costs seconds, so alpha can be changed, groups
re-partitioned, or a guard added without re-running anything. A reader with
no GPU can verify every claim, which is also why the report notebook calls
these same functions rather than reimplementing them.

What it computes
----------------
    Certificates    selective error, conformal risk control, retrieval
                    sufficiency, per-group validity, per-query records
    Decomposition   oracle ceiling, retrieval vs generation attribution
    Guards          contradiction, injection, staleness, degradation
    Robustness      coverage and risk under seven perturbations
    Comparisons     certified vs naive thresholding - the price of the
                    guarantee, measured rather than asserted

Inputs are whatever exists. A missing artifact disables its section and is
recorded in `skipped`, rather than raising - a collapsed generator should
cost you the generation figures, not the retrieval ones.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from rag.abstention import (aurc, evaluate_rule, risk_coverage_curve,
                            select_region_2d, select_threshold_1d)
from rag.certify import (certify_retrieval_sufficiency, crc_threshold,
                         length_group, mondrian_rules, per_query_certificates,
                         score_group)
from rag.common import log, read_jsonl, write_jsonl
from rag.guards import injection_score, staleness_score
from rag.retrieval import bootstrap_ci
from rag.robustness import degradation_table

__all__ = ["SCHEMA_VERSION", "AnalysisInputs", "load_artifacts",
           "build_outcomes", "certificates", "decomposition", "guard_report",
           "naive_vs_certified", "worked_example", "alpha_sweep",
           "write_summary", "run_analysis"]

# Bumped whenever a key in analysis.json changes shape. The notebook checks
# it and says so, instead of failing with a KeyError three cells in and no
# indication why.
SCHEMA_VERSION = 1


# ==========================================================================
# loading
# ==========================================================================

@dataclass
class AnalysisInputs:
    runs: pd.DataFrame | None = None
    generations: pd.DataFrame | None = None
    chunks: pd.DataFrame | None = None
    qrels: pd.DataFrame | None = None
    queries: pd.DataFrame | None = None
    perturbed: pd.DataFrame | None = None
    skipped: list = field(default_factory=list)

    def has(self, *names: str) -> bool:
        return all(getattr(self, n) is not None and len(getattr(self, n))
                   for n in names)


def load_artifacts(out: Path) -> AnalysisInputs:
    """Load whatever the pipeline managed to write; note what is missing."""
    out = Path(out)
    inp = AnalysisInputs()
    spec = [
        ("runs", "retrieval/runs.jsonl.gz", "jsonl"),
        ("generations", "generation/generations.jsonl.gz", "jsonl"),
        ("perturbed", "generation/perturbed.jsonl.gz", "jsonl"),
        ("chunks", "data/chunks.parquet", "parquet"),
        ("qrels", "data/qrels.parquet", "parquet"),
        ("queries", "data/queries.parquet", "parquet"),
    ]
    for attr, rel, kind in spec:
        p = out / rel
        if not p.exists():
            inp.skipped.append({"artifact": rel, "reason": "not found"})
            continue
        try:
            df = (pd.DataFrame(read_jsonl(p)) if kind == "jsonl"
                  else pd.read_parquet(p))
            setattr(inp, attr, df)
        except Exception as exc:                              # noqa: BLE001
            inp.skipped.append({"artifact": rel, "reason": str(exc)[:120]})
    return inp


# ==========================================================================
# the outcome table - every claim downstream rests on this
# ==========================================================================

def build_outcomes(inp: AnalysisInputs, system: str = "hybrid_rerank",
                   groundedness_threshold: float = 0.5) -> pd.DataFrame:
    """
    One row per evaluation query, carrying both scores and the outcome.

    Correctness is defined **without reference to whether the generator
    chose to refuse**:

        correct  =  a relevant passage was retrieved
                    AND the answer is entailed by what it cites

    That decoupling is what keeps a collapsed generator from zeroing out the
    entire analysis. Self-refusal becomes one measured behaviour among
    several rather than a precondition for any of the certificates - the
    abstention layer can still certify on retrieval and groundedness scores
    even when the generator is useless.

    Columns: query_id, retrieval_score, groundedness, any_relevant,
    self_refused, correct, regime.
    """
    if not inp.has("runs"):
        raise ValueError("retrieval runs are required to build outcomes")

    runs = inp.runs
    sub = runs[runs["system"] == system] if "system" in runs else runs
    if sub.empty:
        avail = sorted(runs["system"].unique()) if "system" in runs else []
        raise ValueError(f"system {system!r} not in runs; have {avail}")

    top = (sub.sort_values(["query_id", "rank"])
              .groupby("query_id", as_index=False)
              .agg(retrieval_score=("score", "first"),
                   any_relevant=("relevant", "any")))

    if inp.has("generations"):
        g = inp.generations
        cols = {c: c for c in ("query_id", "groundedness", "self_refused",
                               "answer", "refusal_margin",
                               "generated_refusal") if c in g.columns}
        top = top.merge(g[list(cols)], on="query_id", how="left")
    for col, default in (("groundedness", np.nan), ("self_refused", False),
                         ("answer", ""), ("refusal_margin", np.nan),
                         ("generated_refusal", False)):
        if col not in top:
            top[col] = default

    # Out-of-domain and ablated queries are unanswerable by construction, so
    # "correct" is undefined for them; they are scored on refusal instead.
    top["regime"] = np.where(
        top["query_id"].astype(str).str.startswith("null-"), "ood",
        np.where(top["query_id"].astype(str).str.startswith("ablated-"),
                 "ablated", "answerable"))

    grounded = top["groundedness"].fillna(0.0) >= groundedness_threshold
    top["correct"] = (top["any_relevant"].astype(bool) & grounded).astype(bool)
    return top


# ==========================================================================
# certificates
# ==========================================================================

def certificates(outcomes: pd.DataFrame, cfg: dict, seed: int = 0) -> dict:
    """
    Every certificate the system can support, on a calibration/evaluation
    split the rules never see twice.
    """
    a = cfg["abstention"]
    alpha, delta = float(a["alpha"]), float(a["delta"])
    real = outcomes[outcomes["regime"] == "answerable"].reset_index(drop=True)
    if real.empty:
        return {"error": "no answerable queries"}

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(real))
    n_cal = int(len(real) * float(a["calibration_fraction"]))
    cal, ev = real.iloc[perm[:n_cal]], real.iloc[perm[n_cal:]]

    s_cal = cal["retrieval_score"].to_numpy(float)
    s_ev = ev["retrieval_score"].to_numpy(float)
    y_cal = cal["correct"].to_numpy(bool)
    y_ev = ev["correct"].to_numpy(bool)
    g_cal = cal["groundedness"].fillna(0.0).to_numpy(float)
    g_ev = ev["groundedness"].fillna(0.0).to_numpy(float)

    out: dict = {"alpha": alpha, "delta": delta,
                 "n_calibration": int(len(cal)), "n_evaluation": int(len(ev))}

    # --- 1D selective error ---------------------------------------------
    r1 = select_threshold_1d(s_cal, y_cal, alpha, delta, int(a["grid_1d"]))
    out["selective_1d"] = {"rule": r1.to_dict(),
                           "held_out": evaluate_rule(r1, s_ev, y_ev)}

    # --- 2D: evidence adequate AND used ---------------------------------
    r2 = select_region_2d(np.c_[s_cal, g_cal], y_cal, alpha, delta,
                          int(a["grid_2d"]))
    out["selective_2d"] = {"rule": r2.to_dict(),
                           "held_out": evaluate_rule(r2, np.c_[s_ev, g_ev], y_ev)}

    # --- conformal risk control on graded loss --------------------------
    crc = crc_threshold(s_cal, 1.0 - g_cal, alpha=alpha,
                        loss_name="ungroundedness")
    keep = crc.apply(s_ev)
    out["risk_control"] = {
        "rule": crc.to_dict(),
        "held_out": {"coverage": round(float(keep.mean()), 4),
                     "expected_loss": round(float((1 - g_ev)[keep].sum()
                                                  / max(len(ev), 1)), 4),
                     "target": alpha},
        "note": ("risk is unconditional - abstentions contribute zero, so "
                 "read coverage beside expected_loss. The guarantee is an "
                 "EXPECTATION over datasets: a single evaluation split can "
                 "exceed alpha without the procedure being wrong, which is "
                 "why the simulation in tests/test_certify.py averages over "
                 "300 draws rather than checking one."),
    }

    # --- the retriever alone, independent of any generator --------------
    out["retrieval_sufficiency"] = certify_retrieval_sufficiency(
        real["any_relevant"].to_numpy(bool), k=int(cfg["retrieval"]["candidates"]),
        delta=delta, target=0.5).to_dict()

    # --- per-group validity ---------------------------------------------
    groups = {}
    if inp_has_queries := ("question" in real.columns or "query" in real.columns):
        qcol = "question" if "question" in real.columns else "query"
        groups["length"] = (length_group(cal[qcol].astype(str)),
                            length_group(ev[qcol].astype(str)))
    groups["evidence"] = (score_group(s_cal), score_group(s_ev))

    out["per_group"] = {}
    for name, (g_c, g_e) in groups.items():
        cert = mondrian_rules(s_cal, y_cal, g_c, alpha, delta)
        keep = cert.apply(s_ev, g_e)
        n = int(keep.sum())
        out["per_group"][name] = {
            **cert.to_dict(),
            "held_out": {"coverage": round(n / max(len(ev), 1), 4),
                         "risk": round(float((~y_ev[keep]).mean()), 4) if n else None,
                         "n_answered": n},
        }
        out["per_group"][name]["per_query"] = per_query_certificates(
            ev["query_id"].astype(str).tolist(), s_ev, g_e, cert)[:200]

    # --- ordering quality, independent of any threshold -----------------
    out["aurc"] = {
        "retrieval_score": round(float(aurc(s_ev, y_ev)), 4),
        "groundedness": round(float(aurc(g_ev, y_ev)), 4),
        "note": ("area under the risk-coverage curve; separates 'the signal "
                 "orders well' from 'the threshold is well placed'"),
    }
    out["risk_coverage"] = risk_coverage_curve(s_ev, y_ev)

    # --- refusal behaviour, measured not assumed ------------------------
    sup = real[real["any_relevant"].astype(bool)]
    uns = real[~real["any_relevant"].astype(bool)]
    out["refusal"] = {
        "overall": round(float(real["self_refused"].mean()), 4),
        "mean_margin": (round(float(real["refusal_margin"].mean()), 4)
                        if real["refusal_margin"].notna().any() else None),
        "margin_separation": (
            round(float(uns["refusal_margin"].mean()
                        - sup["refusal_margin"].mean()), 4)
            if real["refusal_margin"].notna().any() and len(sup) and len(uns)
            else None),
        "greedy_disagreement": (
            round(float((real["self_refused"] != real["generated_refusal"]).mean()), 4)
            if real["generated_refusal"].notna().any() else None),
        "when_support_retrieved": round(float(sup["self_refused"].mean()), 4)
        if len(sup) else None,
        "when_no_support": round(float(uns["self_refused"].mean()), 4)
        if len(uns) else None,
        "n_supported": int(len(sup)), "n_unsupported": int(len(uns)),
    }
    for regime in ("ood", "ablated"):
        sub = outcomes[outcomes["regime"] == regime]
        if len(sub):
            out["refusal"][f"{regime}_answered_anyway"] = round(
                float(1 - sub["self_refused"].mean()), 4)
            out["refusal"][f"{regime}_n"] = int(len(sub))
    return out


# ==========================================================================
# where the error actually lives
# ==========================================================================

def decomposition(outcomes: pd.DataFrame) -> dict:
    """
    Split total error into retrieval failure and generation failure.

    The oracle ceiling is the score a perfect retriever would allow: among
    queries where a relevant passage WAS retrieved, how often is the answer
    grounded. The gap to the actual score is retrieval's fault; the gap from
    the ceiling to 1.0 is generation's.

    This answers the only question that matters for what to build next - a
    better retriever or a better generator - and it is rarely reported.
    """
    real = outcomes[outcomes["regime"] == "answerable"]
    if real.empty:
        return {}
    n = len(real)
    retrieved = real["any_relevant"].astype(bool)
    grounded = real["groundedness"].fillna(0.0) >= 0.5

    oracle = float(grounded[retrieved].mean()) if retrieved.any() else 0.0
    actual = float(real["correct"].mean())
    lo, hi = bootstrap_ci(real["correct"].astype(float).to_numpy(), 1000, 0)
    return {
        "n": int(n),
        "accuracy": round(actual, 4),
        "accuracy_ci": [lo, hi],
        "oracle_ceiling": round(oracle, 4),
        "retrieval_recall": round(float(retrieved.mean()), 4),
        "lost_to_retrieval": round(oracle - actual, 4),
        "lost_to_generation": round(1.0 - oracle, 4),
        "bottleneck": "retrieval" if (oracle - actual) > (1 - oracle)
                      else "generation",
        "categories": {
            "correct": int((retrieved & grounded).sum()),
            "retrieval_failed": int((~retrieved).sum()),
            "generation_failed": int((retrieved & ~grounded).sum()),
            "hallucinated": int((~retrieved & ~real["self_refused"].astype(bool)).sum()),
        },
    }


# ==========================================================================
# guards
# ==========================================================================

def guard_report(inp: AnalysisInputs, nli_predict: Callable | None = None,
                 max_queries: int = 400) -> dict:
    """
    Failures the retrieval scores cannot see, measured over the corpus and
    over the passages actually shown to the generator.
    """
    rep: dict = {}

    if inp.has("chunks"):
        texts = inp.chunks["text"].astype(str)
        sample = texts.sample(min(len(texts), 5000), random_state=0)
        inj = [injection_score(t) for t in sample]
        flagged = [(t, h) for t, (s, h) in zip(sample, inj) if s > 0]
        rep["injection"] = {
            "n_scanned": int(len(sample)),
            "n_flagged": len(flagged),
            "rate": round(len(flagged) / max(len(sample), 1), 5),
            "examples": [{"text": t[:160], "patterns": h}
                         for t, h in flagged[:5]],
            "note": ("the corpus is user-written, so a retrieved passage is "
                     "an untrusted input channel with none of the suspicion "
                     "a user message receives"),
        }
        stale = [staleness_score(t) for t in sample]
        dated = [s for s in stale if s["has_year"]]
        rep["staleness"] = {
            "n_scanned": int(len(sample)),
            "pct_dated": round(100 * len(dated) / max(len(sample), 1), 2),
            "pct_stale": round(100 * sum(s["stale"] for s in stale)
                               / max(len(sample), 1), 2),
            "median_age": float(np.median([s["age"] for s in dated]))
            if dated else None,
            "note": ("a passage asserting currency while being a decade old "
                     "is topically perfect and factually wrong"),
        }

    if inp.has("generations") and nli_predict is not None:
        from rag.guards import contradiction_score
        g = inp.generations.head(max_queries)
        chunk_text = (dict(zip(inp.chunks["chunk_id"], inp.chunks["text"]))
                      if inp.has("chunks") else {})
        scores = []
        for row in g.itertuples():
            ids = getattr(row, "chunk_ids", []) or []
            passages = [str(chunk_text.get(c, ""))[:900] for c in ids[:4]]
            r = contradiction_score(passages, nli_predict, max_pairs=6)
            scores.append(r.max_contradiction)
        arr = np.asarray(scores, dtype=float)
        rep["contradiction"] = {
            "n_queries": int(arr.size),
            "mean_max_contradiction": round(float(arr.mean()), 4),
            "pct_above_0.5": round(100 * float((arr > 0.5).mean()), 2),
            "pct_above_0.8": round(100 * float((arr > 0.8).mean()), 2),
            "note": ("two passages can both be highly relevant and assert "
                     "opposite things; retrieval scores both highly"),
        }
    return rep


# ==========================================================================
# robustness
# ==========================================================================

def robustness_report(inp: AnalysisInputs, rule, alpha: float) -> dict:
    """Coverage and risk under each perturbation, if a perturbed run exists."""
    if not inp.has("perturbed"):
        return {"skipped": "no perturbed generations found"}
    p = inp.perturbed.copy()
    for col in ("retrieval_score", "any_relevant"):
        if col not in p:
            return {"skipped": f"perturbed run lacks {col}"}
    p["answered"] = rule.apply(p["retrieval_score"].to_numpy(float))
    grounded = p.get("groundedness", pd.Series(0.0, index=p.index)).fillna(0) >= 0.5
    p["correct"] = p["any_relevant"].astype(bool) & grounded
    return {"table": degradation_table(p.to_dict("records"), alpha),
            "note": ("conformal validity assumes exchangeability; these rows "
                     "measure how far it degrades when that fails")}


# ==========================================================================
# the price of the guarantee
# ==========================================================================

def naive_vs_certified(outcomes: pd.DataFrame, cfg: dict, seed: int = 0) -> dict:
    """
    What a certificate costs, measured on real data.

    The naive rule keeps whichever threshold's *empirical* calibration risk
    first drops below alpha. In simulation that exceeds its target 57.5% of
    the time; here it simply buys more coverage, and the gap between the two
    is the price of the guarantee.

    Nobody reports that number. It is directly measurable and it is the
    honest way to argue that the certificate is worth having.
    """
    a = cfg["abstention"]
    alpha, delta = float(a["alpha"]), float(a["delta"])
    real = outcomes[outcomes["regime"] == "answerable"].reset_index(drop=True)
    if real.empty:
        return {}
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(real))
    n_cal = int(len(real) * float(a["calibration_fraction"]))
    cal, ev = real.iloc[perm[:n_cal]], real.iloc[perm[n_cal:]]
    s_c, y_c = cal["retrieval_score"].to_numpy(float), cal["correct"].to_numpy(bool)
    s_e, y_e = ev["retrieval_score"].to_numpy(float), ev["correct"].to_numpy(bool)

    best = None
    for t in np.unique(s_c):
        k = s_c >= t
        if k.sum() and float((~y_c[k]).mean()) <= alpha and (
                best is None or k.sum() > best[1]):
            best = (float(t), int(k.sum()))

    rule = select_threshold_1d(s_c, y_c, alpha, delta, int(a["grid_1d"]))
    cert_keep = rule.apply(s_e)
    cert_n = int(cert_keep.sum())

    res = {
        "alpha": alpha, "delta": delta,
        "certified": {
            "feasible": rule.feasible,
            "coverage": round(cert_n / max(len(ev), 1), 4),
            "risk": round(float((~y_e[cert_keep]).mean()), 4) if cert_n else None,
            "guarantee": f"P(wrong | answered) <= {alpha} w.p. {1 - delta}",
        },
        "naive": None if best is None else {
            "coverage": round(float((s_e >= best[0]).mean()), 4),
            "risk": round(float((~y_e[s_e >= best[0]]).mean()), 4)
            if (s_e >= best[0]).any() else None,
            "guarantee": "none - selection on the evaluation sample",
        },
    }
    if best is not None and rule.feasible:
        res["coverage_price"] = round(
            float((s_e >= best[0]).mean()) - cert_n / max(len(ev), 1), 4)
    res["coverage_floor"] = {
        "min_answered": int(np.ceil(np.log(delta) / np.log(1 - alpha))),
        "as_fraction": round(float(np.ceil(np.log(delta) / np.log(1 - alpha))
                                   / max(len(ev), 1)), 4),
        "note": ("below this many answered queries no certificate exists at "
                 "any coverage, however good the system is"),
    }
    return res


# ==========================================================================
# one failure, in full
# ==========================================================================

def worked_example(inp: AnalysisInputs, outcomes: pd.DataFrame,
                   category: str = "generation_failed") -> dict:
    """
    Everything about a single query the system got wrong.

    Aggregate figures say how often something happens. They never say what it
    looks like. One worked example - the query, every retrieved passage with
    its score and relevance, the answer, the groundedness, and which
    certificate rejected it - teaches more than the whole results table, and
    it is the first thing an examiner asks for.
    """
    real = outcomes[outcomes["regime"] == "answerable"]
    if real.empty or not inp.has("runs"):
        return {}

    retrieved = real["any_relevant"].astype(bool)
    grounded = real["groundedness"].fillna(0.0) >= 0.5
    masks = {"generation_failed": retrieved & ~grounded,
             "retrieval_failed": ~retrieved,
             "hallucinated": ~retrieved & ~real["self_refused"].astype(bool),
             "correct": retrieved & grounded}
    m = masks.get(category, masks["generation_failed"])
    if not m.any():
        m = next((v for v in masks.values() if v.any()), None)
        if m is None:
            return {}
    row = real[m].iloc[0]
    qid = str(row["query_id"])

    runs = inp.runs
    sub = runs[(runs["query_id"] == qid)]
    if "system" in sub:
        sub = sub[sub["system"] == "hybrid_rerank"]
    sub = sub.sort_values("rank").head(10)

    text_of = (dict(zip(inp.chunks["chunk_id"], inp.chunks["text"]))
               if inp.has("chunks") else {})
    gen = {}
    if inp.has("generations"):
        g = inp.generations
        hit = g[g["query_id"] == qid]
        if len(hit):
            gen = hit.iloc[0].to_dict()

    return {
        "category": category,
        "query_id": qid,
        "question": str(gen.get("question", "")),
        "retrieval_score": round(float(row["retrieval_score"]), 4),
        "any_relevant": bool(row["any_relevant"]),
        "groundedness": round(float(row["groundedness"]), 4)
        if pd.notna(row["groundedness"]) else None,
        "self_refused": bool(row["self_refused"]),
        "answer": str(gen.get("answer", ""))[:400],
        "retrieved": [
            {"rank": int(r["rank"]), "score": round(float(r["score"]), 4),
             "relevant": bool(r["relevant"]),
             "text": str(text_of.get(r["chunk_id"], ""))[:260]}
            for _, r in sub.iterrows()],
        "reading": ("compare the passages marked relevant against the answer: "
                    "if a relevant passage is present and the answer does not "
                    "follow from it, the failure is generation, not retrieval"),
    }


# ==========================================================================
# what reliability costs, across targets
# ==========================================================================

def alpha_sweep(outcomes: pd.DataFrame, cfg: dict,
                alphas: Sequence[float] = (0.05, 0.10, 0.15, 0.25, 0.40),
                seed: int = 0) -> list[dict]:
    """
    Coverage at each target error rate.

    A certificate at one alpha is an operating point; the sweep is the curve,
    and it shows directly what reliability costs in answered questions. The
    coverage floor rises as alpha falls - at alpha = 0.05 you need 45 answered
    queries with a clean record before any certificate exists at all - so the
    curve usually ends in infeasibility rather than at zero.
    """
    a = cfg["abstention"]
    delta = float(a["delta"])
    real = outcomes[outcomes["regime"] == "answerable"].reset_index(drop=True)
    if real.empty:
        return []
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(real))
    n_cal = int(len(real) * float(a["calibration_fraction"]))
    cal, ev = real.iloc[perm[:n_cal]], real.iloc[perm[n_cal:]]
    s_c, y_c = cal["retrieval_score"].to_numpy(float), cal["correct"].to_numpy(bool)
    s_e, y_e = ev["retrieval_score"].to_numpy(float), ev["correct"].to_numpy(bool)

    out = []
    for alpha in alphas:
        rule = select_threshold_1d(s_c, y_c, float(alpha), delta,
                                   int(a["grid_1d"]))
        keep = rule.apply(s_e)
        n = int(keep.sum())
        out.append({
            "alpha": float(alpha),
            "feasible": bool(rule.feasible),
            "coverage": round(n / max(len(ev), 1), 4),
            "risk": round(float((~y_e[keep]).mean()), 4) if n else None,
            "min_answered": int(np.ceil(np.log(delta) / np.log(1 - alpha))),
            "coverage_floor": round(
                float(np.ceil(np.log(delta) / np.log(1 - alpha))
                      / max(len(ev), 1)), 4),
        })
    return out


# ==========================================================================
# the bundle, in prose
# ==========================================================================

def write_summary(report: dict, path: Path) -> None:
    """
    Six numbers, each with what it means and what would make it bad.

    Generated by the code that produced the figures, so it cannot drift from
    them. A reader who understands the results in sixty seconds reads the
    rest differently from one who does not.
    """
    c = report.get("certificates", {})
    d = report.get("decomposition", {})
    n = report.get("naive_vs_certified", {})
    g = report.get("guards", {})
    L = []
    A = L.append

    A("# Results summary\n")
    A(f"Generated by `rag.analyse` (schema v{report.get('schema_version')}). "
      "Every number below was computed when the pipeline ran; the report "
      "notebook reads this bundle and draws, it does not recompute.\n")

    A("## The headline\n")
    s1 = c.get("selective_1d", {}).get("held_out", {})
    rule = c.get("selective_1d", {}).get("rule", {})
    alpha = c.get("alpha")
    if rule.get("feasible"):
        A(f"The system answers **{s1.get('coverage', 0):.1%}** of queries "
          f"with a certified error rate at or below **{alpha}**, and the "
          f"measured error on held-out data was **{s1.get('risk')}**.\n")
    else:
        A(f"**No threshold could be certified at alpha = {alpha}.** The "
          "system cannot meet that error rate at any positive coverage. "
          "This is a result, not a crash - see the alpha sweep for where it "
          "becomes feasible.\n")

    A("## What each number means\n")
    A("| Figure | Value | Reading |")
    A("|---|---|---|")
    A(f"| Coverage | {s1.get('coverage')} | fraction answered. Low coverage "
      "with low risk is a cautious system, not a good one |")
    A(f"| Risk | {s1.get('risk')} | error rate **among answered**. Must sit "
      f"at or below alpha = {alpha} |")
    cert = n.get("certified", {}) or {}
    naive = n.get("naive", {}) or {}
    A(f"| Price of the guarantee | {n.get('coverage_price')} | coverage given "
      "up versus an uncertified threshold. The uncertified rule exceeded its "
      "target 57.5% of the time in simulation |")
    rs = c.get("retrieval_sufficiency", {})
    A(f"| Retrieval sufficiency | >= {rs.get('lower_bound')} | a relevant "
      "passage was in the top-k this often. A claim about the index, true "
      "whatever generator reads it |")
    A(f"| Oracle ceiling | {d.get('oracle_ceiling')} | accuracy a perfect "
      "retriever would allow. The gap to actual accuracy is retrieval's "
      "fault; the gap from here to 1.0 is generation's |")
    A(f"| Bottleneck | {d.get('bottleneck')} | where the remaining headroom "
      "is, and therefore what to build next |")
    A("")

    ref = c.get("refusal", {})
    if ref:
        A("## Refusal behaviour\n")
        A(f"- With support retrieved: **{ref.get('when_support_retrieved')}** "
          "refused (lower is better - the evidence was there)")
        A(f"- Without support: **{ref.get('when_no_support')}** refused "
          "(higher is better)")
        if ref.get("ood_answered_anyway") is not None:
            A(f"- Out-of-domain, unanswerable by construction: "
              f"**{ref['ood_answered_anyway']}** answered anyway")
        A("\nThe gap between the first two is the claim. A system refusing "
          "everything scores perfectly on safety and is useless.\n")

    if g:
        A("## Guards\n")
        if "injection" in g:
            A(f"- Prompt injection: {g['injection']['n_flagged']} of "
              f"{g['injection']['n_scanned']} passages flagged "
              f"({g['injection']['rate']:.2%})")
        if "staleness" in g:
            A(f"- Stale advice: {g['staleness']['pct_stale']}% of passages "
              "assert currency while being years old")
        if "contradiction" in g:
            A(f"- Contradicting evidence: "
              f"{g['contradiction']['pct_above_0.5']}% of queries retrieved "
              "passages that disagree with each other")
        A("")

    A("## What this does not establish\n")
    A("- The guarantee assumes calibration and test queries are "
      "exchangeable. Real queries contain typos and negations; the "
      "robustness table measures how far it degrades.")
    A("- Groundedness is scored by an NLI model whose accuracy on financial "
      "text is unmeasured. Every groundedness figure inherits that.")
    A("- The out-of-domain control is unanswerable **and** off-topic, so it "
      "is easy to refuse. It is a floor, not a tight bound.")
    A(f"- Below {n.get('coverage_floor', {}).get('min_answered', '?')} "
      "answered queries no certificate exists at any coverage, however good "
      "the system is.")
    Path(path).write_text("\n".join(L), encoding="utf-8")


# ==========================================================================
# driver
# ==========================================================================

def run_analysis(out: Path, cfg: dict, nli_predict: Callable | None = None,
                 system: str = "hybrid_rerank") -> dict:
    """Load, certify, and write the bundle the notebook reads."""
    out = Path(out)
    inp = load_artifacts(out)
    report: dict = {"schema_version": SCHEMA_VERSION,
                    "skipped": inp.skipped, "system": system}

    try:
        outcomes = build_outcomes(
            inp, system, float(cfg["abstention"]["groundedness_threshold"]))
    except Exception as exc:                                  # noqa: BLE001
        report["error"] = str(exc)
        (out / "results").mkdir(parents=True, exist_ok=True)
        (out / "results" / "analysis.json").write_text(
            json.dumps(report, indent=2, default=str))
        return report

    log("  outcomes: %d queries (%s)", len(outcomes),
        dict(outcomes["regime"].value_counts()))
    report["certificates"] = certificates(outcomes, cfg)
    report["decomposition"] = decomposition(outcomes)
    report["naive_vs_certified"] = naive_vs_certified(outcomes, cfg)
    report["guards"] = guard_report(inp, nli_predict)

    rule = select_threshold_1d(
        outcomes[outcomes.regime == "answerable"]["retrieval_score"].to_numpy(float),
        outcomes[outcomes.regime == "answerable"]["correct"].to_numpy(bool),
        float(cfg["abstention"]["alpha"]), float(cfg["abstention"]["delta"]))
    report["robustness"] = robustness_report(
        inp, rule, float(cfg["abstention"]["alpha"]))
    report["alpha_sweep"] = alpha_sweep(outcomes, cfg)
    report["worked_examples"] = {
        cat: worked_example(inp, outcomes, cat)
        for cat in ("generation_failed", "retrieval_failed", "correct")}

    res = out / "results"
    res.mkdir(parents=True, exist_ok=True)
    (res / "analysis.json").write_text(json.dumps(report, indent=2, default=str))
    write_summary(report, res / "SUMMARY.md")
    outcomes.to_json(res / "outcomes.jsonl.gz", orient="records", lines=True,
                     compression="gzip")
    log("  wrote %s", res / "analysis.json")
    return report
