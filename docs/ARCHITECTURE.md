# Architecture

## 1. Two runtimes, deliberately separated

The system has a **build time** and a **serve time**, and they share almost no
dependencies. Keeping the boundary sharp is what lets the report run on a
grader's laptop with no GPU.

```mermaid
flowchart LR
  subgraph BUILD["Build time — Colab L4, ~5 h, once"]
    direction TB
    B1[run_rag.py<br/>11 steps]
    B2[(Google Drive<br/>~1.4 GB)]
    B1 --> B2
  end
  subgraph SERVE["Serve time — any machine, &lt;60 s"]
    direction TB
    S1[project_report.ipynb]
    S2[(results/<br/>~1 MB, in git)]
    S2 --> S1
  end
  B2 -->|step 11 exports| S2
  style BUILD fill:#E1F5EE,stroke:#0F6E56
  style SERVE fill:#EEEDFE,stroke:#534AB7
```

| | Build time | Serve time |
|---|---|---|
| Needs | GPU, torch, transformers, peft | pandas, numpy, matplotlib |
| Runs | once, across sessions | every time the notebook opens |
| Artefacts | weights, embeddings, indexes | JSON and JSONL |
| Size | ~1.4 GB on Drive | ~1 MB in git |

The hard boundary is **step 11**. Everything upstream is heavy and runs twice
in the project's life. Everything downstream must open in a browser.

## 2. Serving path

A question enters, and one of two things leaves.

```mermaid
flowchart TD
  Q[Query] --> H
  subgraph H["Hybrid retrieval"]
    direction LR
    BM[BM25<br/>sparse, lexical] --- RRF{{Reciprocal<br/>rank fusion}}
    DE[Dense bi-encoder<br/>bge-base, round 2] --- RRF
  end
  H -->|top 50| RR[Cross-encoder rerank<br/>MiniLM, fine-tuned]
  RR -->|top 5| GEN[Generator<br/>Qwen2.5-1.5B + LoRA]
  GEN --> GATE{Abstention gate<br/>conformal threshold}
  GATE -->|score ≥ τ| A[Answer with citation]
  GATE -->|score &lt; τ| R[Refusal]
  style A fill:#EEEDFE,stroke:#534AB7
  style R fill:#EEEDFE,stroke:#534AB7
  style GATE fill:#FAEEDA,stroke:#854F0B
```

Both terminal states are valid outputs. A refusal is a controlled decision,
not a failure — that is the whole argument the project makes.

### Why each piece is there

**Hybrid, not dense alone.** BM25 catches exact matches on rare terms — ticker
symbols, product names, specific figures — that embeddings blur together.
Reciprocal rank fusion combines the two by *rank*, so their incomparable score
scales never have to be reconciled.

**Retrieve 50, rerank to 5.** The bi-encoder is fast but approximate; the
cross-encoder is accurate but quadratic in candidates. Wide-then-narrow is the
standard resolution and gives a clean ablation: what does reranking buy over
the top 5 from retrieval alone?

**The gate sits after generation.** You need to see what the model produced
before judging whether the passages support it. Checking before generation
only tells you about retrieval; checking after also catches the case where
retrieval succeeded and the model wandered off.

**The threshold is fitted, not chosen.** It is set on a calibration split to
control the error rate at a target level, which makes abstention a stated
guarantee rather than a constant tuned until the output looked reasonable.

## 3. Build pipeline

```mermaid
flowchart TD
  S1[1 data] --> S2[2 retriever R1]
  S2 --> S3[3 remine]
  S3 --> S4[4 retriever R2]
  S4 --> S5[5 index]
  S5 --> S6[6 reranker]
  S6 --> S7[7 retrieve]
  S7 --> S8[8 gentrain]
  S8 --> S9[9 generate]
  S9 --> S10[10 analyse]
  S10 --> S11[11 report]
  S1 -.training pairs.-> S6
  S1 -.corpus.-> S5
  S3 -.mined negatives.-> S6
  S3 -.mined negatives.-> S8
  style S3 fill:#FAEEDA,stroke:#854F0B
  style S8 fill:#FAEEDA,stroke:#854F0B
  style S11 fill:#EEEDFE,stroke:#534AB7
```

The two amber steps are where the project's contributions live. Step 3
re-mines negatives with the trained retriever; step 8 teaches the generator to
refuse. Everything else is standard RAG construction.

## 4. The step contract

Every step obeys the same rule, and it exists because Colab sessions die when
a laptop closes.

```mermaid
stateDiagram-v2
  [*] --> Check
  Check --> Skip: marker present
  Check --> Run: marker absent
  Run --> Write: body succeeds
  Run --> NoMarker: body raises
  Write --> Marker: write _N_name.done LAST
  Marker --> [*]
  Skip --> [*]
  NoMarker --> [*]: next run redoes this step
```

The marker is written **last**. A step killed mid-write leaves no marker, so
the next run redoes it rather than building on half-written output. Training
steps additionally checkpoint optimiser and scheduler state, so a resumed run
does not silently restart its learning-rate schedule.

## 5. Component inventory

| Component | Model | Params | Trained here | Where |
|---|---|---|---|---|
| Sparse retriever | BM25, implemented in-repo | — | fitted | step 1, 5 |
| Dense retriever | `BAAI/bge-base-en-v1.5` | 109M | yes, 2 rounds | steps 2, 4 |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | 23M | yes | step 6 |
| Generator | `Qwen/Qwen2.5-1.5B-Instruct` | 1.5B | LoRA | step 8 |
| Groundedness judge | `cross-encoder/nli-deberta-v3-small` | 44M | no | step 10 |

The generator is adapted with LoRA rather than fully fine-tuned: 1.5B
parameters will not train in the compute budget, and the behaviour being
taught — cite or decline — is a narrow enough change that a low-rank adapter
carries it.
