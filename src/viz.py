"""
Figures for the report notebook.

Every function here reads from `results/` and returns a matplotlib Figure.
None of them import torch, touch the network, or need a GPU: the notebook a
grader runs must render from committed files alone.

House style is set once in `use_house_style()`. Colours carry meaning and are
reused across figures, so the reader learns the palette once:

    teal    the system being built
    gray    baselines and neutral structure
    amber   warnings, abstention, things that cost coverage
    purple  outputs and terminal states
    coral   failures
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

__all__ = [
    "use_house_style", "PALETTE",
    "architecture_diagram", "pipeline_status",
    "corpus_profile", "ablation_ladder", "recall_curve",
    "rerank_separation", "risk_coverage", "reliability_diagram",
    "failure_breakdown", "embedding_projection", "placeholder_banner",
    "retriever_rounds", "negative_overlap", "refusal_behaviour",
    "manifest_table", "load_manifests", "significance_note", "failure_examples",
]

PALETTE = {
    "teal":   {"fill": "#E1F5EE", "edge": "#0F6E56", "text": "#04342C"},
    "gray":   {"fill": "#F1EFE8", "edge": "#5F5E5A", "text": "#2C2C2A"},
    "amber":  {"fill": "#FAEEDA", "edge": "#854F0B", "text": "#412402"},
    "purple": {"fill": "#EEEDFE", "edge": "#534AB7", "text": "#26215C"},
    "coral":  {"fill": "#FDECEA", "edge": "#A8341F", "text": "#4A1409"},
}
INK, MUTED, RULE = "#1A1A18", "#5F5E5A", "#D3D1C7"


def use_house_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": RULE,
        "axes.labelcolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#ECEAE3",
        "grid.linewidth": 0.8,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "font.size": 9,
    })


def _box(ax, x, y, w, h, title, sub, key, ts=8.2, ss=6.9, alpha=1.0):
    c = PALETTE[key]
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0",
        facecolor=c["fill"], edgecolor=c["edge"], linewidth=0.9, alpha=alpha))
    ty = y + h * (0.62 if sub else 0.5)
    ax.text(x + w / 2, ty, title, ha="center", va="center",
            fontsize=ts, color=c["text"], fontweight="bold", alpha=alpha)
    if sub:
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                fontsize=ss, color=c["edge"], alpha=alpha)


def _arrow(ax, x1, y1, x2, y2, color="#73726C", lw=0.9):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=9, color=color, linewidth=lw,
                                 shrinkA=0, shrinkB=0))


# ==========================================================================
# 1. architecture
# ==========================================================================

def architecture_diagram(candidates: int = 50, keep: int = 5) -> plt.Figure:
    """The serving path, from query to answer or refusal."""
    fig, ax = plt.subplots(figsize=(9.4, 2.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 26); ax.axis("off")
    ax.grid(False)

    Y, H = 11, 8
    _box(ax, 0.5, Y, 11, H, "Query", "", "gray")
    _arrow(ax, 11.5, Y + H / 2, 14.5, Y + H / 2)
    _box(ax, 15, Y, 20, H, "Hybrid retrieval", f"BM25 + dense, top {candidates}", "teal")
    _arrow(ax, 35, Y + H / 2, 38, Y + H / 2)
    _box(ax, 38.5, Y, 18, H, "Rerank", f"Cross-encoder, top {keep}", "teal")
    _arrow(ax, 56.5, Y + H / 2, 59.5, Y + H / 2)
    _box(ax, 60, Y, 17, H, "Generate", "0.5B + LoRA", "teal")
    _arrow(ax, 77, Y + H / 2, 80, Y + H / 2)
    _box(ax, 80.5, Y, 19, H, "Abstention gate", "Conformal threshold", "teal")

    ax.plot([90, 90], [Y, Y - 2], color="#73726C", lw=0.9)
    ax.plot([68, 90], [Y - 2, Y - 2], color="#73726C", lw=0.9)
    _arrow(ax, 68, Y - 2, 68, Y - 4.2)
    _arrow(ax, 90, Y - 2, 90, Y - 4.2)
    _box(ax, 57, Y - 10.2, 22, 6, "Answer with citations", "", "purple", ts=7.8)
    _box(ax, 81, Y - 10.2, 18, 6, "Refuse", "", "purple", ts=7.8)

    ax.text(50, Y + H + 2.4,
            "Ablation ladder:  BM25 only  |  + fine-tuned dense  |  + reranking  |  + abstention",
            ha="center", va="bottom", fontsize=7.2, color=MUTED)
    fig.tight_layout(pad=0.3)
    return fig


# ==========================================================================
# 2. pipeline status  (reads real manifests)
# ==========================================================================

STAGES = [
    ("1_data", "1", "data"),
    ("2_retriever1", "2", "retriev·1"),
    ("3_remine", "3", "remine"),
    ("4_retriever2", "4", "retriev·2"),
    ("5_index", "5", "index"),
    ("6_reranker", "6", "reranker"),
    ("7_retrieve", "7", "retrieve"),
    ("8_gentrain", "8", "gen·train"),
    ("9_generate", "9", "generate"),
    ("10_analyse", "10", "analyse"),
    ("11_report", "11", "report"),
]


def load_manifests(results_dir: Path) -> dict[str, dict]:
    """Collect each stage's _DONE.json copy. Missing stages are simply absent."""
    out: dict[str, dict] = {}
    mdir = Path(results_dir) / "manifests"
    if not mdir.is_dir():
        return out
    for p in sorted(mdir.glob("*.json")):
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
            out[m.get("stage", p.stem)] = m
        except Exception:                                    # noqa: BLE001
            continue
    return out


def pipeline_status(manifests: dict[str, dict]) -> plt.Figure:
    """
    Build-time pipeline with real run state.

    A stage that produced a manifest is drawn solid with its elapsed time and
    artefact hash; a stage that has not run is drawn faded. This is the figure
    that tells a reader which numbers in the report are backed by a real run.
    """
    fig, ax = plt.subplots(figsize=(10.0, 3.2))
    n = len(STAGES)
    ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")
    ax.grid(False)

    w, gap = 7.8, 1.0
    total = n * w + (n - 1) * gap
    x0 = (100 - total) / 2
    Y, H = 16, 11

    for i, (name, short, sub) in enumerate(STAGES):
        x = x0 + i * (w + gap)
        m = manifests.get(name)
        done = m is not None
        key = "teal" if done else "gray"
        alpha = 1.0 if done else 0.38
        _box(ax, x, Y, w, H, short, sub, key, ts=8.0, ss=5.4, alpha=alpha)
        if done:
            secs = m.get("elapsed_sec", 0)
            label = f"{secs/60:.0f} min" if secs >= 90 else f"{secs:.0f} s"
            ax.text(x + w / 2, Y - 2.6, label, ha="center", va="top",
                    fontsize=6.5, color=PALETTE["teal"]["edge"])
            ax.text(x + w / 2, Y - 6.0, m.get("artifact_sha256", "")[:8],
                    ha="center", va="top", fontsize=5.8, color=MUTED,
                    family="monospace")
        else:
            ax.text(x + w / 2, Y - 2.6, "not run", ha="center", va="top",
                    fontsize=6.5, color=MUTED, style="italic")
        if i < n - 1:
            _arrow(ax, x + w, Y + H / 2, x + w + gap, Y + H / 2,
                   color="#9C9A93" if done else "#D3D1C7", lw=0.8)

    done_n = sum(1 for s, *_ in STAGES if s in manifests)
    ax.text(50, 36, f"{done_n} of {n} stages complete",
            ha="center", va="center", fontsize=8.5, color=INK, fontweight="bold")
    fig.tight_layout(pad=0.3)
    return fig


def manifest_table(manifests: dict[str, dict]) -> pd.DataFrame:
    """Provenance table: what ran, from which commit, producing which bytes."""
    rows = []
    for name, *_ in STAGES:
        m = manifests.get(name)
        if not m:
            rows.append({"stage": name, "status": "not run", "commit": "",
                         "config": "", "artifact": "", "elapsed": "",
                         "finished": ""})
            continue
        secs = m.get("elapsed_sec", 0)
        rows.append({
            "stage": name,
            "status": "complete",
            "commit": m.get("git_commit", "")[:8],
            "config": m.get("config_hash", "")[:8],
            "artifact": m.get("artifact_sha256", "")[:12],
            "elapsed": f"{secs/60:.1f} min" if secs >= 90 else f"{secs:.1f} s",
            "finished": (m.get("finished_at") or "")[:16].replace("T", " "),
        })
    return pd.DataFrame(rows)


# ==========================================================================
# 3. corpus profile
# ==========================================================================

def corpus_profile(stats: dict[str, Any]) -> plt.Figure:
    """Chunk-length and per-query distributions from stage 1."""
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.7))
    tk = PALETTE["teal"]

    ct = stats.get("chunk_tokens", {})
    ax = axes[0]
    keys = ["min", "p50", "p95", "max"]
    vals = [ct.get(k, 0) for k in keys]
    ax.bar(keys, vals, color=tk["fill"], edgecolor=tk["edge"], linewidth=0.9)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5,
                color=tk["text"])
    ax.set_title("Chunk length (tokens)")
    ax.set_ylim(0, max(vals + [1]) * 1.25)

    ax = axes[1]
    split = stats.get("n_queries_by_split", {})
    if split:
        ks = list(split.keys()); vs = [split[k] for k in ks]
        ax.bar(ks, vs, color=PALETTE["gray"]["fill"],
               edgecolor=PALETTE["gray"]["edge"], linewidth=0.9)
        for i, v in enumerate(vs):
            ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=7.5,
                    color=INK)
        ax.set_ylim(0, max(vs) * 1.25)
    ax.set_title("Queries by split")

    ax = axes[2]
    pos = stats.get("positives_per_query", {})
    neg = stats.get("negatives_per_query", {})
    ax.bar(["positives", "negatives"],
           [pos.get("mean", 0), neg.get("mean", 0)],
           color=[PALETTE["purple"]["fill"], PALETTE["coral"]["fill"]],
           edgecolor=[PALETTE["purple"]["edge"], PALETTE["coral"]["edge"]],
           linewidth=0.9)
    ax.set_title("Mean per training query")

    fig.suptitle(
        f"{stats.get('n_documents', 0):,} documents  →  "
        f"{stats.get('n_chunks', 0):,} chunks  "
        f"({stats.get('single_chunk_docs_pct', 0):.0f}% single-chunk)",
        fontsize=9, color=MUTED, y=1.04, x=0.01, ha="left")
    fig.tight_layout()
    return fig


# ==========================================================================
# 4. ablation ladder
# ==========================================================================

def ablation_ladder(df: pd.DataFrame, metric: str = "ndcg@10") -> plt.Figure:
    """
    Each rung adds one component. Error bars are bootstrap 95% intervals;
    overlapping intervals are the point of drawing them.
    """
    d = df[df["metric"] == metric].sort_values("rung")
    if d.empty:
        raise ValueError(f"no rows for metric '{metric}'")

    fig, ax = plt.subplots(figsize=(8.2, 3.4))
    y = np.arange(len(d))
    tk = PALETTE["teal"]
    colors = [PALETTE["gray"]["fill"]] + [tk["fill"]] * (len(d) - 1)
    edges = [PALETTE["gray"]["edge"]] + [tk["edge"]] * (len(d) - 1)

    ax.barh(y, d["value"], color=colors, edgecolor=edges, linewidth=0.9, height=0.62)
    if {"ci_low", "ci_high"} <= set(d.columns):
        ax.errorbar(d["value"], y,
                    xerr=[d["value"] - d["ci_low"], d["ci_high"] - d["value"]],
                    fmt="none", ecolor=INK, elinewidth=1.0, capsize=3)
    for i, (v, lo, hi) in enumerate(zip(d["value"], d.get("ci_low", d["value"]),
                                        d.get("ci_high", d["value"]))):
        ax.text(hi + 0.012, i, f"{v:.3f}", va="center", fontsize=8, color=INK)

    ax.set_yticks(y, d["system"])
    ax.invert_yaxis()
    ax.set_xlabel(metric)
    ax.set_xlim(0, float(d.get("ci_high", d["value"]).max()) * 1.22)
    ax.set_title(f"Ablation ladder — {metric}")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def significance_note(df: pd.DataFrame, metric: str = "ndcg@10") -> str:
    """Plain-language read of which adjacent rungs actually separate."""
    d = df[df["metric"] == metric].sort_values("rung").reset_index(drop=True)
    if not {"ci_low", "ci_high"} <= set(d.columns) or len(d) < 2:
        return "Confidence intervals unavailable."
    lines = []
    for i in range(1, len(d)):
        a, b = d.iloc[i - 1], d.iloc[i]
        overlap = b["ci_low"] <= a["ci_high"]
        verdict = "within noise" if overlap else "separates"
        lines.append(f"  {a['system']} → {b['system']}: "
                     f"{b['value'] - a['value']:+.3f}  ({verdict})")
    return "\n".join(lines)


# ==========================================================================
# 5. retrieval behaviour
# ==========================================================================

def recall_curve(runs: pd.DataFrame, ks: Sequence[int] = (1, 3, 5, 10, 20, 50)
                 ) -> plt.Figure:
    """Recall@k by system. Where the curves cross is the interesting part."""
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    cols = ["gray", "teal", "purple", "amber", "coral"]
    for i, (system, g) in enumerate(runs.groupby("system", sort=False)):
        vals = []
        for k in ks:
            topk = g[g["rank"] <= k]
            hit = topk.groupby("query_id")["relevant"].any()
            total = g.groupby("query_id")["relevant"].any()
            vals.append(float(hit.sum()) / max(int(total.sum()), 1))
        c = PALETTE[cols[i % len(cols)]]["edge"]
        ax.plot(ks, vals, marker="o", markersize=4, linewidth=1.6,
                color=c, label=system)
    ax.set_xlabel("k"); ax.set_ylabel("Recall@k")
    ax.set_xscale("log"); ax.set_xticks(list(ks), [str(k) for k in ks])
    ax.set_ylim(0, 1.0)
    ax.set_title("Recall@k")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def rerank_separation(runs: pd.DataFrame, system: str = "reranked") -> plt.Figure:
    """
    Reranker score distributions for relevant and non-relevant passages.
    If these overlap heavily the reranker is not doing its job, whatever
    the aggregate metric says.
    """
    g = runs[runs["system"] == system]
    if g.empty:
        raise ValueError(f"no rows for system '{system}'")
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    bins = np.linspace(float(g["score"].min()), float(g["score"].max()), 36)
    for flag, key, label in ((False, "coral", "not relevant"),
                             (True, "teal", "relevant")):
        s = g[g["relevant"] == flag]["score"]
        c = PALETTE[key]
        ax.hist(s, bins=bins, color=c["fill"], edgecolor=c["edge"],
                linewidth=0.8, alpha=0.85, label=label, density=True)
    ax.set_xlabel("reranker score"); ax.set_ylabel("density")
    ax.set_title("Reranker score separation")
    ax.legend()
    fig.tight_layout()
    return fig


# ==========================================================================
# 6. calibration and abstention
# ==========================================================================

def risk_coverage(cal: dict[str, Any]) -> plt.Figure:
    """
    Error rate among answered queries as coverage increases. The target alpha
    is the promise; where the curve crosses it is the coverage you can keep.
    """
    pts = pd.DataFrame(cal["risk_coverage"]).sort_values("coverage")
    alpha = float(cal.get("target_alpha", 0.1))
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    tk = PALETTE["teal"]
    ax.plot(pts["coverage"], pts["risk"], linewidth=1.8, color=tk["edge"])
    ax.fill_between(pts["coverage"], pts["risk"], alpha=0.18, color=tk["edge"])
    ax.axhline(alpha, color=PALETTE["amber"]["edge"], linestyle="--",
               linewidth=1.2, label=f"target α = {alpha:.2f}")

    ok = pts[pts["risk"] <= alpha]
    if len(ok):
        c = float(ok["coverage"].max())
        ax.axvline(c, color=MUTED, linestyle=":", linewidth=1.0)
        ax.annotate(f"coverage {c:.0%} at α", xy=(c, alpha),
                    xytext=(c - 0.32, alpha + 0.06), fontsize=8, color=INK,
                    arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
    ax.set_xlabel("coverage (fraction answered)")
    ax.set_ylabel("risk (error rate among answered)")
    ax.set_xlim(0, 1); ax.set_ylim(0, max(float(pts["risk"].max()) * 1.25, alpha * 2))
    ax.set_title("Risk–coverage")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def reliability_diagram(cal: dict[str, Any]) -> plt.Figure:
    """Predicted confidence against observed accuracy. The diagonal is truth."""
    r = pd.DataFrame(cal["reliability"])
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    tk = PALETTE["teal"]
    ax.plot([0, 1], [0, 1], linestyle="--", color=MUTED, linewidth=1.0,
            label="perfect calibration")
    ax.plot(r["predicted"], r["observed"], marker="o", markersize=5,
            linewidth=1.6, color=tk["edge"], label="observed")
    for _, row in r.iterrows():
        ax.vlines(row["predicted"], row["predicted"], row["observed"],
                  color=PALETTE["coral"]["edge"], linewidth=1.0, alpha=0.55)
    ece = float(np.average(np.abs(r["observed"] - r["predicted"]),
                           weights=r.get("n", pd.Series(np.ones(len(r))))))
    ax.set_xlabel("predicted confidence"); ax.set_ylabel("observed accuracy")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_title(f"Reliability  (ECE = {ece:.3f})")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


# ==========================================================================
# 7. failures
# ==========================================================================

FAILURE_ORDER = ["correct", "retrieval_failed", "generation_failed", "hallucinated"]
FAILURE_COLOUR = {"correct": "teal", "retrieval_failed": "amber",
                  "generation_failed": "purple", "hallucinated": "coral"}


def failure_breakdown(failures: pd.DataFrame) -> plt.Figure:
    """
    Where each system loses, split by cause.

    `hallucinated` is the category the abstention layer exists to shrink:
    retrieval found nothing usable and the system answered regardless.
    """
    piv = (failures.groupby(["system", "category"]).size()
           .unstack(fill_value=0))
    for c in FAILURE_ORDER:
        if c not in piv.columns:
            piv[c] = 0
    piv = piv[FAILURE_ORDER]
    frac = piv.div(piv.sum(axis=1), axis=0)

    fig, ax = plt.subplots(figsize=(7.6, 0.72 * len(frac) + 1.8))
    left = np.zeros(len(frac))
    for cat in FAILURE_ORDER:
        c = PALETTE[FAILURE_COLOUR[cat]]
        vals = frac[cat].to_numpy()
        ax.barh(frac.index, vals, left=left, height=0.6,
                color=c["fill"], edgecolor=c["edge"], linewidth=0.9,
                label=cat.replace("_", " "))
        for i, (v, l) in enumerate(zip(vals, left)):
            if v > 0.045:
                ax.text(l + v / 2, i, f"{v:.0%}", ha="center", va="center",
                        fontsize=7.5, color=c["text"])
        left += vals
    ax.set_xlim(0, 1); ax.set_xlabel("share of queries")
    ax.invert_yaxis()
    ax.set_title("Failure breakdown")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout()
    return fig


def failure_examples(failures: pd.DataFrame, category: str, n: int = 3
                     ) -> pd.DataFrame:
    """A readable sample of one failure category, for the error-analysis prose."""
    d = failures[failures["category"] == category]
    cols = [c for c in ("query_id", "system", "query", "note") if c in d.columns]
    return d[cols].head(n).reset_index(drop=True)


# ==========================================================================
# 8. embedding geometry
# ==========================================================================

def embedding_projection(proj: pd.DataFrame) -> plt.Figure:
    """
    Two-dimensional projection of passage embeddings before and after
    fine-tuning. A direct continuation of Lab 5, where the same technique was
    applied to word vectors.
    """
    models = list(dict.fromkeys(proj["model"]))
    fig, axes = plt.subplots(1, len(models), figsize=(4.4 * len(models), 4.0),
                             squeeze=False)
    keys = ["teal", "coral", "purple", "amber", "gray"]
    for ax, model in zip(axes[0], models):
        d = proj[proj["model"] == model]
        for i, (label, g) in enumerate(d.groupby("label", sort=False)):
            c = PALETTE[keys[i % len(keys)]]
            ax.scatter(g["x"], g["y"], s=11, alpha=0.75,
                       color=c["edge"], edgecolors="none", label=str(label))
        ax.set_title(model)
        ax.set_xticks([]); ax.set_yticks([])
        ax.grid(False)
    axes[0][-1].legend(loc="upper right", markerscale=1.6)
    fig.tight_layout()
    return fig


# ==========================================================================
# 9. honesty banner
# ==========================================================================

def placeholder_banner(results_dir: Path):
    """
    If `results/PLACEHOLDER` exists, every figure below is synthetic scaffolding
    and must not be read as a result. Returns an IPython display object in a
    notebook, a plain string elsewhere, and None once real results exist.

    This must never raise: a warning banner that breaks the report is worse
    than no banner at all.
    """
    marker = Path(results_dir) / "PLACEHOLDER"
    if not marker.exists():
        return None

    text = ("PLACEHOLDER DATA - NOT RESULTS. These figures are rendered from "
            "synthetic scaffolding so the notebook is runnable before the "
            "pipeline has been executed. Every number below is fabricated. "
            "Running src/s6_evaluate.py overwrites results/ and removes this "
            "banner.")
    try:
        from IPython.display import HTML
    except ImportError:
        return "!! " + text
    return HTML(
        '<div style="border:2px solid #A8341F;background:#FDECEA;'
        'color:#4A1409;padding:12px 16px;border-radius:8px;'
        'font-family:system-ui,sans-serif;font-size:14px;line-height:1.5">'
        '<b>PLACEHOLDER DATA \u2014 NOT RESULTS.</b><br>'
        'These figures are rendered from synthetic scaffolding so the notebook '
        'is runnable before the pipeline has been executed. Every number below '
        'is fabricated. Running <code>src/s6_evaluate.py</code> overwrites '
        '<code>results/</code> and removes this banner.'
        '</div>')


# ==========================================================================
# 10. two-round retrieval training  (the project's central experiment)
# ==========================================================================

def retriever_rounds(metrics: dict[str, Any], metric: str = "recall@20"
                     ) -> plt.Figure:
    """
    The public checkpoint, after round 1, and after round 2.

    Round 1 trains against BM25 negatives. Those are lexically hard but
    semantically easy for a dense model, which already separates them - so
    the objective carries little gradient while the learning rate erodes a
    converged checkpoint. Round 2 trains against negatives mined with the
    round-1 model: the passages it genuinely confuses.

    A drop at round 1 followed by a recovery at round 2 is the finding. A
    drop at both is a negative result worth reporting as one.
    """
    labels, values = [], []
    r1 = metrics.get("1") or metrics.get(1) or {}
    r2 = metrics.get("2") or metrics.get(2) or {}
    if r1.get("baseline"):
        labels.append("public\ncheckpoint"); values.append(r1["baseline"].get(metric, 0))
    if r1.get("final"):
        labels.append("after round 1\n(BM25 negatives)"); values.append(r1["final"].get(metric, 0))
    if r2.get("final"):
        labels.append("after round 2\n(mined negatives)"); values.append(r2["final"].get(metric, 0))
    if len(values) < 2:
        raise ValueError("need at least two rounds of retriever metrics")

    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    base = values[0]
    cols = []
    for v in values:
        if v > base + 1e-9:
            cols.append("teal")
        elif v < base - 1e-9:
            cols.append("coral")
        else:
            cols.append("gray")
    for i, (v, key) in enumerate(zip(values, cols)):
        c = PALETTE[key]
        ax.bar(i, v, color=c["fill"], edgecolor=c["edge"], linewidth=1.0, width=0.6)
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9, color=c["text"])
        if i:
            d = v - base
            ax.text(i, v / 2, f"{d:+.3f}", ha="center", va="center",
                    fontsize=8.5, color=c["edge"], fontweight="bold")
    ax.axhline(base, color=MUTED, linestyle="--", linewidth=1.0, zorder=0)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylabel(metric)
    ax.set_ylim(0, max(values) * 1.22)
    ax.set_title(f"Retriever training rounds — {metric}")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def negative_overlap(remine_stats: dict[str, Any]) -> plt.Figure:
    """
    How much the re-mined negatives differ from the BM25 ones.

    This diagnoses round 2 before you read its result. High overlap means the
    retriever confuses the same passages BM25 ranked highly, so the second
    round has little new to teach. Low overlap means the two methods disagree
    about what is hard, which is the condition under which re-mining helps.
    """
    o = remine_stats.get("overlap_with_bm25_negatives", {})
    if not o:
        raise ValueError("no overlap statistics in remine stats")
    keys = ["min", "p50", "mean", "p95", "max"]
    vals = [o.get(k, 0) for k in keys]
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    c = PALETTE["amber"]
    ax.barh(keys, vals, color=c["fill"], edgecolor=c["edge"], linewidth=0.9, height=0.6)
    for i, v in enumerate(vals):
        ax.text(v + 0.012, i, f"{v:.2f}", va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, max(max(vals) * 1.25, 0.2))
    ax.invert_yaxis()
    ax.set_xlabel("share of re-mined negatives also found by BM25")
    ax.set_title("Did re-mining find different negatives?")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


# ==========================================================================
# 11. learned refusal  (the central claim)
# ==========================================================================

def refusal_behaviour(failures: pd.DataFrame) -> plt.Figure:
    """
    Refusal split by whether the evidence was actually there.

    A model that refuses everything scores perfectly on safety and is
    useless; one that never refuses is the system this project exists to
    improve on. What matters is the gap between the two bars: refusing when
    support is absent, answering when it is present.
    """
    d = failures.copy()
    d["supported"] = d["category"].isin(["correct", "generation_failed"])
    d["refused"] = ~d["answered"].astype(bool)
    grp = d.groupby("supported")["refused"].agg(["mean", "size"])

    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    order = [(False, "no relevant passage\nretrieved", "teal"),
             (True, "relevant passage\nretrieved", "coral")]
    for i, (flag, label, key) in enumerate(order):
        if flag not in grp.index:
            continue
        v, n = float(grp.loc[flag, "mean"]), int(grp.loc[flag, "size"])
        c = PALETTE[key]
        ax.bar(i, v, color=c["fill"], edgecolor=c["edge"], linewidth=1.0, width=0.55)
        ax.text(i, v, f"{v:.1%}", ha="center", va="bottom", fontsize=10,
                color=c["text"], fontweight="bold")
        ax.text(i, -0.045, f"n = {n}", ha="center", va="top", fontsize=8, color=MUTED)
    ax.set_xticks(range(len(order)), [o[1] for o in order])
    ax.set_ylabel("refusal rate")
    ax.set_ylim(0, 1.0)
    ax.set_title("Refusal, by whether the evidence was there")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig
