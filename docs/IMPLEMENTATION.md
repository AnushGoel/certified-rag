# Implementation

## Layout

```
rag-refusal/
├── run_rag.py                      the entire pipeline, 11 steps
├── src/
│   ├── viz.py                      13 report figures
│   └── make_placeholder_results.py scaffolding so the notebook runs early
├── notebooks/
│   └── project_report.ipynb        the submission; reads, never trains
├── results/                        ~1 MB, committed, what the notebook reads
├── tests/test_pipeline.py          offline logic tests
└── docs/
```

One pipeline file. The earlier design split it into seven scripts with a
shared library, a per-stage config hash and a Hub artefact store. That
machinery protected against session death and cost more in friction than it
saved — see DESIGN.md D12 and D13.

## The step decorator

Every step is one function wearing one decorator:

```python
@step(3, "remine")
def step_remine(r: Run) -> dict:
    ...
    return {"queries": len(pairs), "mean_overlap_with_bm25": 0.11}
```

The decorator skips a finished step, times a running one, writes the returned
dict into `_3_remine.done`, and — on an exception — writes nothing, so the
next run redoes the step rather than trusting partial output.

That returned dict is also what the notebook's pipeline-status figure reads,
so a step reports its own headline numbers once and they surface in the
report without further plumbing.

## Step by step

| # | Step | Reads | Writes | L4 |
|---|---|---|---|---|
| 1 | `data` | BEIR zips | chunks, queries, qrels, pairs, null control | 2 min |
| 2 | `retriever1` | step 1 | `retriever1/encoder/` | 50 min |
| 3 | `remine` | steps 1, 2 | `remine/train_pairs.jsonl` | 8 min |
| 4 | `retriever2` | steps 1, 3 | `retriever2/encoder/` | 50 min |
| 5 | `index` | steps 1, 4 | embeddings, BM25 index | 6 min |
| 6 | `reranker` | steps 1, 3 | `reranker/model/` | 45 min |
| 7 | `retrieve` | steps 1, 5, 6 | `retrieval/runs.jsonl.gz`, ladder | 12 min |
| 8 | `gentrain` | steps 1, 3 | `generator/lora/` | 90 min |
| 9 | `generate` | steps 7, 8 | `generation/generations.jsonl.gz` | 30 min |
| 10 | `analyse` | steps 1, 9 | calibration, failures | 6 min |
| 11 | `report` | all | `results/` | 1 min |

## The pieces worth reading

### `SparseBM25`

BM25 weighting applied once to a sparse matrix, so querying is a single
matmul:

```python
dl   = X.sum(axis=1)                       # document lengths
idf  = log(1 + (N - df + 0.5) / (df + 0.5))
rows = repeat(arange(N), diff(X.indptr))   # row index per nonzero
norm = k1 * (1 - b + b * dl[rows] / avgdl)
X.data = idf[X.indices] * X.data * (k1 + 1) / (X.data + norm)
W = X.T                                    # (vocab, docs)
```

Then `scores = Q @ W`, batched so the dense score matrix never exceeds a few
hundred megabytes. Fits 78K chunks in 7.3 s; scores 5.5K queries in 13 s.

### `BiEncoder`

```python
out = self.backbone(**inputs)
return F.normalize(out.last_hidden_state[:, 0], p=2, dim=-1)
```

**CLS pooling, not mean pooling.** bge pools the CLS token then normalises.
Mean pooling silently degrades the model to roughly untrained quality and the
loss curve looks completely normal while it happens.

`**inputs` rather than a fixed signature: BERT tokenizers emit
`token_type_ids` alongside `input_ids` and `attention_mask`, and which keys
appear varies by model family. A fixed signature crashes on the first encode.

### The contrastive objective

```python
cands  = cat([positives, negatives])       # B + B*n_neg
logits = (anchors @ cands.T) / temperature
loss   = cross_entropy(logits, arange(B))
```

Each anchor's positive sits at its own index; every other positive in the
batch acts as an in-batch negative, and the mined hard negatives are shared
across the batch. **Batch size is the negative count**, which is why it is
pushed as high as the card allows.

`in_batch_acc` is logged every step and is the diagnostic that matters. Loss
can fall while accuracy stays flat if the temperature is wrong — and an
accuracy that starts far above chance means the task is too easy, which is
exactly what happened in round 1.

### Generator training data

The part that makes refusal learned:

```python
unanswerable = rng.random() < 0.30
if unanswerable:
    ctx    = sample(negatives, 5)          # no relevant passage at all
    target = "INSUFFICIENT"
else:
    slot   = rng.integers(5)               # gold at a random position
    ctx    = others[:slot] + [gold] + others[slot:]
    target = f"[{slot+1}] {extract}"
```

The gold passage is placed at a random slot so the model cannot learn
"always cite [1]". Loss is masked to the target only — the prompt is context,
not something to reproduce:

```python
labels = [-100] * len(prompt_ids) + target_ids
```

### Conformal threshold

```python
order = argsort(-scores)
for i in range(len(order)):
    if (1 - correct[order][:i+1].mean()) <= alpha:
        best = scores[order][i]
```

The lowest threshold whose answered set meets the target error rate. Returns
`+inf` when none does — a result, not a bug: the system cannot meet that α at
any coverage.

Fitted on the calibration half, reported on the evaluation half.

## Reproducibility

**Keyed RNGs.** `keyed_rng(seed, step, query_id)` derives the generator from a
hash of the key, so query *q*'s negatives are identical regardless of batching
or iteration order.

**Atomic checkpoints.** Written to `.tmp`, then `os.replace`. A process killed
mid-write cannot leave a truncated checkpoint that loads with garbage weights.

**Markers last.** A step's completion marker is its final write.

**Deep-copied config.** `CFG` is never mutated; `--smoke` edits a copy.

## Dependencies

| Package | Used for | Where |
|---|---|---|
| `transformers` | tokenizers, encoders, generator | steps 1–9 |
| `torch` | training and inference | steps 2–9 |
| `peft` | LoRA | step 8 |
| `scikit-learn` | `CountVectorizer` for BM25 | steps 1, 5 |
| `pandas`, `pyarrow` | tabular artefacts | all |
| `matplotlib` | figures | step 11, notebook |

No FAISS, no LangChain, no sentence-transformers. Dense search is a matmul
over 78K × 768 — exact, fast enough, and one less dependency to pin.
