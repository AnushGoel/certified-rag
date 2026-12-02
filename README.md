# Retrieval-Augmented QA with Learned Refusal

A RAG pipeline over FiQA-2018 that **declines to answer when the retrieved
evidence will not support one** — and measures how often it gets that choice
wrong in both directions.

> AAI 6620 Applied Natural Language Processing · Anush Goel

---

## The problem

A conventional RAG system answers whatever it is asked, including questions
its corpus cannot support. The generator stays fluent either way, so an
unsupported answer closely resembles a correct one to a reader who cannot
check it. Where someone acts on the output, that failure is worse than
returning nothing.

This system can refuse. The refusing is **learned**, not prompted: roughly a
third of the generator's training examples were built by removing every
relevant passage from the context, with a refusal as the target.

```mermaid
flowchart LR
  Q[Query] --> H[Hybrid retrieval<br/>BM25 + dense]
  H -->|top 50| R[Cross-encoder<br/>rerank]
  R -->|top 5| G[Generator<br/>1.5B + LoRA]
  G --> T{Abstention gate<br/>conformal τ}
  T -->|≥ τ| A[Answer + citation]
  T -->|&lt; τ| X[Refusal]
  style A fill:#EEEDFE,stroke:#534AB7
  style X fill:#EEEDFE,stroke:#534AB7
  style T fill:#FAEEDA,stroke:#854F0B
```

Both terminal states are valid outputs. A refusal is a controlled decision,
not a failure.

## Read the report — no GPU required

```bash
git clone https://github.com/AnushGoel/rag-refusal.git
cd rag-refusal
pip install -r requirements-report.txt
jupyter lab notebooks/project_report.ipynb
```

Run All. A fresh kernel completes in under a minute. Every figure renders from
files committed to `results/` — no GPU, no API key, no network.

## Run the pipeline

```python
from google.colab import drive; drive.mount('/content/drive')
!pip uninstall -q -y torchao      # Colab ships a version peft rejects
!pip install -q --upgrade-strategy only-if-needed peft

!python run_rag.py --smoke --out /content/drive/MyDrive/rag-smoke   # ~10 min
!python run_rag.py --out /content/drive/MyDrive/rag-refusal-out        # ~5 h
```

Eleven steps, each resumable. A session that dies costs the current step, not
the run. Full instructions in [docs/SETUP.md](docs/SETUP.md).

## What the project found

**Fine-tuning the retriever made it worse, and the diagnosis was the useful
part.** Round 1 trained against BM25-mined negatives and came out *below* the
public checkpoint it started from — Recall@20 fell 0.728 → 0.714.

The training logs explained it: in-batch accuracy was **0.531 at step 25**
against a chance rate of 1/96 ≈ 0.01. The model could already solve the
contrastive task. BM25 negatives are lexically hard but semantically easy for
a dense retriever, so the objective carried almost no gradient while the
learning rate eroded a converged checkpoint.

Round 2 re-mines negatives using the trained retriever itself — the passages
it genuinely confuses. §3 of the notebook shows whether that worked, and the
re-mining overlap statistic predicts it before you read the result.

## Repository

```
rag/                validated core — abstention, retrieval, modeling
run_rag.py          the 11-step pipeline (steps 1-7 proven end to end)
diagnose_generator.py   the probe that found the padding bug
src/viz.py          13 report figures
notebooks/          the submission notebook
results/            ~1 MB, what the notebook reads
tests/              54 offline tests
docs/               the documents below
```

## Certified abstention

The system does not merely decline when unsure — it **certifies** the error
rate among the answers it gives:

    P(answer is wrong | we chose to answer)  <=  alpha

with probability 1 - delta, on future data rather than on the data used to
pick the rule.

Candidates are ordered most-selective-first and tested in that fixed order
with an exact Clopper-Pearson bound, halting at the first failure.
Fixed-sequence testing controls family-wise error at delta with no
multiplicity correction. Simulated against a distribution with closed-form
true risk:

| | feasible | mean true risk | P(violate) | target |
|---|---|---|---|---|
| fixed-sequence + Clopper-Pearson | 260/600 | 0.055 | **0.018** | ≤ 0.10 |
| uncorrected empirical risk | 600/600 | 0.106 | **0.575** | ≤ 0.10 |

See `rag/abstention.py` and `docs/REBUILD.md`.

| Document | Contents |
|---|---|
| [PRD.md](docs/PRD.md) | problem, goals, non-goals, requirements |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | serving path, build pipeline, step contract |
| [DESIGN.md](docs/DESIGN.md) | fourteen decisions with the evidence behind them |
| [DATASET.md](docs/DATASET.md) | FiQA-2018, preprocessing, schema, null control |
| [IMPLEMENTATION.md](docs/IMPLEMENTATION.md) | code structure and the pieces worth reading |
| [SETUP.md](docs/SETUP.md) | running the report and the pipeline |
| [TESTING.md](docs/TESTING.md) | what is tested and what is not |
| [DEBUGGING.md](docs/DEBUGGING.md) | every bug found, how it presented, what it cost |
| [FEATURES.md](docs/FEATURES.md) | built, deliberately not built, and next |
| [HYPOTHESES.md](docs/HYPOTHESES.md) | 15 predictions with decision rules, fixed before the run |
| [GUARANTEES.md](docs/GUARANTEES.md) | what is certified, and what is not |

## Components

| | Model | Trained here |
|---|---|---|
| Sparse retrieval | BM25, implemented in-repo | fitted |
| Dense retrieval | `BAAI/bge-base-en-v1.5` | two rounds |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` | yes |
| Generation | `Qwen/Qwen2.5-1.5B-Instruct` | LoRA |
| Groundedness | `cross-encoder/nli-deberta-v3-small` | no |

No vector database, no orchestration framework. Dense search over 78K × 768 is
an exact matmul — fast enough, and one less dependency.

## Lineage

Each component descends from something built from scratch earlier in the
course:

| Component | Origin |
|---|---|
| BM25 | Lab 3 — TF-IDF, with saturation and length normalisation added |
| Dense retrieval | Lab 5 — embedding geometry, trained contrastively |
| Cross-encoder | Lab 9 — the NLI classifier, reading `[CLS] q [SEP] p` |
| Generation | Lab 8 — decoding conditioned on retrieved context |
| Evaluation | Labs 7, 8 — span F1 and automatic metrics by hand |

The labs built these in isolation at toy scale. The contribution is assembling
them, training what the labs held fixed, and measuring where the assembly
fails in ways the parts did not.

## Licence

MIT. FiQA-2018 is distributed under CC BY-SA 4.0 through BEIR.
