# Testing and QA

## Philosophy

Machine learning code fails quietly. A wrong pooling strategy, an off-by-one
in a sliding window, a threshold fitted on the data it is reported against —
none of these raise. They produce plausible numbers.

So the tests target **the logic that would otherwise fail silently**, and the
pipeline carries runtime assertions at the points where a bad artefact would
propagate.

Three layers:

| Layer | Catches | Cost |
|---|---|---|
| Unit tests | ranking maths, windowing, sampling determinism | seconds, offline |
| `--smoke` | integration, shapes, model loading, OOM | ~10 min |
| Runtime assertions | corrupt artefacts crossing a step boundary | free |

## Unit tests

```bash
pytest tests/ -q
```

No network, no GPU, no model downloads.

### What is covered and why

**BM25 ranking.** Exact lexical match ranks first; a term appearing in every
document produces a flat score distribution (zero IDF signal); a short
document matching once outranks a long one matching once (length
normalisation); `topk` never returns more rows than the corpus has.

A BM25 implementation that drops length normalisation still returns plausible
rankings. The third test is the one that catches it.

**Chunk windowing.** A short document emits exactly one chunk; a long one
splits with the stated overlap; a 366-token document's six-token tail is
absorbed into its predecessor **and no content is lost** — the merged chunk
still reaches the last token; `overlap >= size` raises rather than looping.

**Document-level metrics.** nDCG@10 is checked against hand computation:
1.0000 for a perfect rank, 1/log₂3 = 0.6309 for gold at rank 2, 1.0000 for two
gold at ranks 1 and 2, 0 for nothing retrieved. Sibling chunks collapse to one
document before scoring.

**Conformal threshold.** α = 0 admits exactly the correct prefix; a larger α
extends coverage; an unachievable α returns `+inf` rather than silently
returning the lowest score.

**Sampling determinism.** `keyed_rng(seed, step, "q42")` returns the same
draw twice and a different draw for `"q43"`. Guards against results depending
on iteration order.

**Reciprocal rank fusion.** An item both lists rank highly beats one only a
single list ranks highly; the fusion is symmetric in its inputs.

### Current status

```
13 passed, 0 failed
```

## Smoke test

```bash
python run_rag.py --smoke --out ./smoke
```

Runs all eleven steps on 3,000 documents, 200 training queries, 40 test
queries, 400 triples, one epoch each. About ten minutes.

This exists because the expensive bugs are integration bugs: a tensor shape
that only appears at batch > 1, a tokenizer emitting an unexpected key, an
OOM in step 8. Finding them at minute 3 instead of minute 180 is the single
highest-value thing in the test strategy.

**Run it before every long run**, not just the first.

## Runtime assertions

Step 1 validates its own output before writing a completion marker:

```python
assert chunks.chunk_id.is_unique
assert pairs
assert set(p["positive_chunk_ids"]) <= known_chunk_ids
assert not set(p["positive_chunk_ids"]) & set(p["negative_chunk_ids"])
```

The last one matters most. A query whose positive also appears among its
negatives trains the model to contradict itself, and nothing downstream would
reveal it.

## Checks the numbers must pass

Statistical correctness is not something a unit test catches. These are
verified by reading the output:

| Check | Expected | What a failure means |
|---|---|---|
| Off-the-shelf bge nDCG@10 on FiQA | ≈ 0.40 | pooling or query prefix is wrong |
| BM25 nDCG@10 on FiQA | ≈ 0.24 | BM25 implementation is wrong |
| `in_batch_acc` at step 25 | near chance (1/B) | the task is too easy; negatives are wrong |
| Chunk max tokens | > 200 | tail merge is not firing |
| Calibration and evaluation query sets | disjoint | the guarantee is a description |

The third one is how the round-1 failure was diagnosed: accuracy at 0.531
against a chance rate of 0.01 said the model had solved the task before
training began.

## Known limitations

**Steps 2–10 have no unit tests.** They need a GPU and a model. They are
covered by `--smoke` and by the runtime assertions, which is weaker.

**No end-to-end regression test.** There is no stored expected output to diff
against. Markers and seeds make a run reproducible, but nothing automatically
detects a silent change in results.

**The groundedness judge is unvalidated.** An NLI model decides whether an
answer is entailed by its cited passage, and its own accuracy on this domain
is unmeasured. Every groundedness number inherits that uncertainty.
