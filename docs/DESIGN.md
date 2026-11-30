# Design decisions

Each section states the decision, the alternative, and what evidence drove it.
Decisions marked **revised** changed during the build in response to a result.

## D1 — Chunk in the retriever's own token space

**Decision.** Tokenise with `bge-base`'s tokenizer and window at 200 tokens
with 20 overlap.

**Alternative.** Split on characters or sentences.

**Why.** "200 tokens" has to mean 200 tokens *to the model that encodes them*,
or the budget is fiction and passages truncate unpredictably at encode time.

**Observed.** 57,638 documents produced 78,423 chunks — 1.361 per document,
with 77.6% emitting exactly one. The window only engages on the tail.

## D2 — Merge short chunk tails  **revised**

**Decision.** A final window shorter than 50 tokens merges into its
predecessor.

**Why it changed.** The first full run reported a minimum chunk length of
**6 tokens**. A 366-token document windows at 0, 180, 360 — and that last
window is six tokens. It passed the 20-character filter and entered the index,
where it occupied a retrieval slot while carrying no usable content.

**Result.** Maximum chunk length moved from exactly 200 to 229, confirming
tails are being absorbed rather than emitted. No content is lost: the merged
window still reaches the document's last token.

## D3 — Exclude every chunk of a judged document from negatives

**Decision.** When mining negatives for query *q*, exclude all chunks of all
documents judged relevant to *q*, not just the matched chunk.

**Why.** A sibling chunk of a relevant document is usually relevant too.
Training against it teaches the retriever the opposite of the intended thing.

## D4 — Skip the top BM25 hits when mining negatives

**Decision.** Discard the top 3 BM25 hits (15 when mining with a trained
retriever) before sampling negatives.

**Why.** FiQA judges roughly 3% of its corpus. The very top hits are
disproportionately **unlabelled positives**. Using them as negatives injects
false supervision, and the effect grows as the retriever improves — hence the
larger skip in step 3.

## D5 — Implement BM25 rather than import it

**Decision.** Sparse term-document matrix, BM25 weighting applied once to the
matrix data, querying as a single sparse matmul.

**Alternative.** `rank_bm25` (too slow at 78K × 14K) or Pyserini (needs Java).

**Why.** It is the TF-IDF of Lab 3 with term saturation and length
normalisation added — on-theme, dependency-light, and testable.

**Observed.** Fits over 78,423 chunks in 7.3 seconds; scores 5,497 queries in
13 seconds.

## D6 — Two rounds of retriever training  **revised**

**Decision.** Train against BM25 negatives, re-mine negatives with the trained
model, train again.

**Why it changed.** Round 1 alone produced a retriever **worse than the public
checkpoint it started from**: Recall@20 fell 0.728 → 0.714 and continued
falling across epochs. Early stopping fired correctly and still kept a model
below baseline.

**Diagnosis.** In-batch accuracy was **0.531 at step 25**, against a chance
rate of 1/96 ≈ 0.01. The model could already solve the contrastive task before
training began. BM25 negatives are lexically hard but semantically easy for a
dense model, so the objective carried almost no gradient while the learning
rate eroded a converged checkpoint.

**Response.** Three changes, in order of expected effect:

| Change | From | To | Reason |
|---|---|---|---|
| Negative source | BM25 only | re-mined with trained model | the model's own confusions carry gradient |
| Learning rate | 2e-5 | 8e-6 (R1), 5e-6 (R2) | 2e-5 is a from-scratch rate for a converged model |
| Hard negatives per anchor | 1 | 4 | more signal per step |

Step 3 reports `mean_overlap_with_bm25_negatives`. If that is high, round 2
has little new to teach, and the report says so.

## D7 — Fused retrieval by rank, not score

**Decision.** Reciprocal rank fusion over BM25 and dense rankings.

**Why.** BM25 scores and cosine similarities live on incomparable scales.
Fusing by rank sidesteps normalisation entirely and is robust to one system
producing outliers.

## D8 — Train the reranker on retriever-mined negatives

**Decision.** The cross-encoder trains on the negatives step 3 mined, not on
BM25's.

**Why.** At inference the reranker only ever sees candidates the *retriever*
surfaced. Training it to reject BM25's mistakes teaches it to solve a problem
it will not face.

## D9 — The abstention gate runs after generation

**Decision.** Generate first, then decide whether to show the answer.

**Alternative.** Refuse before generating when retrieval looks weak.

**Why.** Pre-hoc checking only tells you about retrieval. Post-hoc also
catches the case where retrieval succeeded and the model still wandered off —
which the failure taxonomy counts separately as `generation_failed`.

**Cost.** Generation is spent on queries that are ultimately refused. At ~30 s
per 848 queries that is acceptable.

## D10 — Refusal is learned, not prompted

**Decision.** 30% of the generator's LoRA training examples are built by
removing **every** relevant passage from the context, with the refusal token
as the target.

**Why.** Prompted refusal is an instruction the model may ignore, and its rate
is a property of the prompt rather than of the system. Trained refusal is
measurable behaviour: the report can state what the model does when support is
absent and what it costs when support is present.

**Risk.** Over-refusal. The report measures both directions — §6 of the
notebook splits refusal rate by whether a relevant passage was retrieved.

## D11 — Conformal threshold, fitted on a disjoint split

**Decision.** Split the 648 test queries evenly. Fit the threshold on one
half, report on the other.

**Why.** A threshold tuned on the data it is reported against is not a
guarantee, it is a description.

**What the output means.** `conformal_threshold` returns +∞ when no threshold
achieves the target error rate. That is a result, not a bug: the system cannot
meet that α at any coverage.

## D12 — Per-step completion markers, written last  **revised**

**Decision.** Each step writes `_N_name.done` as its final action.

**Why it changed.** The first architecture hashed the whole config file per
stage, so tuning the reranker invalidated the corpus preparation. It was also
built as a context manager, which cannot skip its own body — a completed stage
raised instead of being skipped.

**Now.** A plain function, a marker file, and no hashing. Simpler, and it
fails in the direction that costs least: a failed step leaves no marker, so
the next run redoes it rather than trusting it.

## D13 — Results in git, weights on Drive  **revised**

**Decision.** Step 11 exports ~1 MB of JSON and JSONL into `results/`, which
is committed. Weights and embeddings stay on Drive.

**Why it changed.** The first design published every artefact to the Hugging
Face Hub. That added a token, a namespace, and a publish step — and the
publish failed silently when the namespace was wrong, leaving 20 minutes of
training in an ephemeral container with no warning.

**Now.** Files are written directly to Drive as they are produced. There is no
upload step to forget.

## D14 — Keyed sampling, not sequential

**Decision.** `keyed_rng(seed, step, query_id)` derives the RNG from the key.

**Why.** Negatives for query *q* must be identical regardless of batching,
ordering, or parallelism. Sequential seeding makes results depend on iteration
order, which breaks silently under any refactor.
