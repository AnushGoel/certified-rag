# Feature development

What is built, what is deliberately not, and what would come next. Ordered by
value per hour rather than by interest.

## Built

| Feature | Where | Note |
|---|---|---|
| Sparse retrieval | `SparseBM25` | implemented in-repo, not imported |
| Dense retrieval | steps 2, 4 | bge-base, two training rounds |
| Negative re-mining | step 3 | the fix for the round-1 result |
| Hybrid fusion | step 7 | reciprocal rank |
| Cross-encoder reranking | steps 6, 7 | trained on mined negatives |
| Learned refusal | step 8 | 30% unanswerable training examples |
| Conformal abstention | step 10 | fitted on a disjoint split |
| Null control | steps 1, 10 | NFCorpus against the financial corpus |
| Failure taxonomy | step 10 | four categories, retrieval vs generation |
| Resumable execution | `@step` | marker written last |
| Report bundle | step 11 | ~1 MB, committed, GPU-free |

## Deliberately not built

**Vector database.** 78K × 768 is a matmul. FAISS, Chroma or Pinecone would
add a dependency and an index-build step to make an exact search approximate.

**An orchestration framework.** LangChain or LlamaIndex would hide the three
places this project actually intervenes — negative mining, refusal training,
and the abstention threshold.

**Multi-hop retrieval.** FiQA questions are answerable from a single passage.
Multi-hop would be machinery without a question to apply it to.

**Query rewriting.** Plausible gain, but it adds a generation pass before
retrieval and confounds the ablation: a rewrite gain would be
indistinguishable from a retriever gain.

**A served API.** The deliverable is a report, not a service.

## Next, in order

### 1. In-domain null control

**Why first.** The current control uses biomedical queries against a financial
corpus — unanswerable *and* out of domain, so easy to refuse. It establishes a
floor, not a bound.

**How.** Take real FiQA test queries and delete their relevant documents from
the index. Same query distribution, genuinely unanswerable. The false-positive
rate on those is the number that matters.

**Cost.** ~1 hour. Mostly bookkeeping.

### 2. Validate the groundedness judge

**Why.** Every groundedness figure depends on an NLI model whose accuracy on
financial text is unmeasured.

**How.** Hand-label 100 answer–passage pairs, report agreement, state the
error band on every groundedness number.

**Cost.** ~2 hours, no GPU.

### 3. Larger training batch

**Why.** Batch size *is* the in-batch negative count. At 48 the contrastive
task is easy, which is what caused the round-1 result.

**How.** GradCache: compute representations without a graph, then recompute
per sub-batch for the backward pass. Decouples batch from memory.

**Cost.** ~4 hours implementation, then reruns.

### 4. Reranker distillation into the retriever

**Why.** The cross-encoder knows more than the bi-encoder. Distilling its
scores as soft labels is the standard route past hard-negative training.

**Cost.** ~3 hours plus a retrain.

### 5. Per-query abstention thresholds

**Why.** One global threshold assumes a single difficulty regime. Short
ambiguous queries and long specific ones are not alike.

**How.** Condition the threshold on query features via Mondrian conformal
prediction, which preserves the coverage guarantee per group.

**Cost.** ~4 hours.

## Rejected

| Idea | Why not |
|---|---|
| Larger generator (7B) | fits only quantised; LoRA on 1.5B already teaches the behaviour |
| Ensemble retrievers | compute for a gain the confidence intervals would not separate |
| Synthetic query augmentation | risks training on paraphrases of the test set |
| RLHF on refusal | enormously more compute than the supervised version, for a behaviour already learned |

## How to add a step

```python
@step(12, "mynewstep")
def step_mynewstep(r: Run) -> dict:
    data = pd.read_parquet(r.path("data", "chunks.parquet"))
    ...
    r.path("mynewstep", "output.json").write_text(json.dumps(out))
    return {"rows": len(out)}          # lands in _12_mynewstep.done
```

Then append it to `STEPS`. The decorator handles skipping, timing, marking and
failure. The returned dict shows up in the notebook's pipeline-status figure
without further plumbing.
