# Debugging

A log of what broke during the build, how it presented, and what it cost.
Most of these were found by the smoke test or by reading output that looked
fine.

## Failures that raised

### `BiEncoder.forward() got an unexpected keyword argument 'token_type_ids'`

**Cause.** `forward(self, input_ids, attention_mask)` — but BERT-family
tokenizers also emit `token_type_ids`.

**Fix.** `forward(self, **inputs)`, passing the tokenizer's output through
untouched. Which keys appear varies by model family, so enumerating them is
the wrong shape of solution.

**Cost.** Two failed runs, caught at the first encode.

### `403 Forbidden: no rights to create a dataset under namespace "AnushGoel"`

**Cause.** The GitHub username was used as the Hugging Face namespace. They
differed.

**Compounding problem.** The publish ran *after* the work completed, so the
traceback appeared over 73 seconds of finished compute and looked like a total
failure.

**Fix.** Two changes. Publish failures are now logged with the command that
recovers them rather than raising, and a `publish_stage.py` republishes
finished work without re-running it. Later removed entirely with the move to
Drive (DESIGN.md D13).

### `error: Your local changes to configs/run.yaml would be overwritten by merge`

**Cause.** Setting the Hub namespace with `sed -i` on a tracked file made the
working tree dirty. `git pull` aborted — **and the run continued with stale
code**, reproducing the error it was supposed to fix.

**Fix.** Read the namespace from an environment variable, leaving the tracked
file clean. Then removed by moving to Drive.

**Lesson.** A `git pull` that fails inside a `!` cell does not stop the next
cell. Verify the fix actually landed before re-running:

```python
!grep -n "def forward" run_rag.py
```

### `_AlreadyDone` escaping a context manager

**Cause.** The first step contract was a context manager that raised inside
`__enter__` to skip a completed stage. Python never calls `__exit__` when
`__enter__` raises, so a *cached* stage crashed.

**Fix.** A plain function taking the body as a callable. A context manager
cannot skip its own body, and skipping completed work is the entire point of a
resumable pipeline.

**Caught by.** A unit test asserting the body runs exactly once across two
calls.

## Failures that did not raise

These are the expensive ones.

### Six-token chunks in the index

**Presented as.** `"min": 6.0` in the chunk-length statistics. Everything else
looked normal.

**Cause.** The sliding window leaves a stub. A 366-token document windows at
0, 180, 360 — the last is six tokens. It cleared the 20-character filter and
entered the index.

**Why it mattered.** A six-token chunk is useless for retrieval but still
occupies a candidate slot and competes for rank.

**Fix.** Merge a final window under 50 tokens into its predecessor.

**Verification.** Maximum chunk length moved from exactly 200 to 229. A test
asserts no stub survives *and* that the merged chunk still reaches the
document's last token.

### Fine-tuning made the retriever worse

**Presented as.** Recall@20 falling 0.728 → 0.714 → 0.712 → 0.708 across
epochs, while loss fell cleanly 2.90 → 1.46. Early stopping fired correctly
and still kept a model below baseline.

**Diagnosis.** `in_batch_acc` was **0.531 at step 25**, against a chance rate
of 1/96 ≈ 0.01. The model could already solve the contrastive task. BM25
negatives are lexically hard but semantically easy for a dense model, so the
objective carried no gradient while 2e-5 eroded a converged checkpoint.

**Response.** Negative re-mining with the trained model, a lower learning
rate, and four hard negatives per anchor (DESIGN.md D6).

**Lesson.** Loss falling is not evidence of learning. The accuracy diagnostic
is what distinguished "training is working" from "the task is already solved."

### Silent publish

**Presented as.** Nothing. The log ended normally and the artefact was not on
the Hub. Discovered by listing the repository by hand.

**Cause.** `publish()` returned early when no namespace was configured, with
no message.

**Fix.** Warn loudly. Returning silently is how twenty minutes of training ends
up existing only in an ephemeral container.

### Notebook rendering as one paragraph

**Presented as.** Nothing, in testing — the harness joined source lines with
`\n` and every cell executed fine.

**Cause.** `source` entries in `.ipynb` had no trailing newlines. `nbformat`
concatenates them directly, so markdown would have rendered as run-together
text in Jupyter.

**Fix.** `splitlines(keepends=True)`.

**Lesson.** A test harness that normalises away the bug is worse than no test.

### Config hash too broad

**Presented as.** Stage 1 rebuilding after a change to the *reranker* config.

**Cause.** The hash covered the whole config file, so unrelated sections
invalidated finished work.

**Fix.** Scope the hash to the sections a stage reads. Later dropped entirely
with the move to plain markers.

### CUDA out of memory in step 2

**Presented as.** `torch.OutOfMemoryError: Tried to allocate 128.00 MiB` after
the baseline evaluation succeeded, on the very first training step.

**Cause.** Arithmetic. Batch 48 anchors, each carrying a query, a positive and
four hard negatives, is **288 sequences** of 256 tokens through a 768-hidden
encoder — all holding activations until the backward pass. Roughly 14 GB on a
15 GB T4.

The configuration had been sized against an earlier run that used bge-*small*
at the same sequence count. Tripling the hidden size while quadrupling the
negatives is what tipped it.

**Fix.** Two changes.

*Gradient checkpointing* on the encoder during training: recompute activations
in the backward pass rather than storing them. Costs ~30% compute, saves ~70%
of activation memory — a good trade when batch size *is* the in-batch negative
count.

*Hardware profiles.* The heavy knobs now scale to the detected card:

| | T4 (≤16 GB) | L4 (>16 GB) |
|---|---|---|
| Retriever batch | 32 × (2+2) = 128 seq | 48 × (2+4) = 288 seq |
| Generator | Qwen2.5-0.5B | Qwen2.5-1.5B |
| Reranker batch | 32 | 64 |

`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is also set before torch
imports. Contrastive training allocates and frees large blocks every step, so
fragmentation can trigger an OOM with gigabytes nominally free.

**Lesson.** Memory per step is `batch × (2 + negatives_per_anchor)` sequences.
Compute it before running, not after.

### peft raised on torchao after downloading a gigabyte

```
ImportError: Found an incompatible version of torchao.
Found version 0.10.0, but only versions above 0.16.0 are supported
```

**Cause.** Not this project's code. `peft` dispatches LoRA layer creation
through a chain of handlers, one of which calls `is_torchao_available()` —
and that function *raises* on a version mismatch rather than returning False.
Colab ships torchao 0.10.0; the installed peft wants newer.

**What made it expensive.** The check happens during `get_peft_model()`, which
runs *after* `from_pretrained()` has pulled a 1 GB model.

**Fix.** Two parts. The environment check moved to the top of step 8, before
any download, and it prints the remedy:

```
pip uninstall -y torchao
```

Removing torchao is cleaner than upgrading it: peft only needs it for
quantised layers, which this project does not use, and upgrading risks
dragging torch along with it.

**Lesson.** Validate the environment before spending bandwidth or GPU time on
something it cannot finish.

### The learning-rate schedule advancing on skipped steps

**Presented as.** A warning on every run:

```
Detected call of lr_scheduler.step() before optimizer.step()
```

**Cause.** `GradScaler` skips the optimiser step when it sees inf or nan in
the gradients. The scheduler was stepping unconditionally, so on a skipped
step the learning rate advanced without any weights moving.

**Fix.** Step the schedule only when the scaler actually applied the update:

```python
scale_before = scaler.get_scale()
scaler.step(opt); scaler.update()
if scaler.get_scale() >= scale_before:
    sched.step()
```

**Impact.** Small in practice — a handful of skipped steps early in training
while the scaler calibrates. But it desynchronises the schedule from the steps
actually taken, and it is the kind of thing that is invisible in results.

### Model selection saturating on recall@20

**Presented as.** `delta: 0.0` for both retriever rounds in the smoke run,
with recall@20 pinned at exactly 0.900 while nDCG@10 moved 0.6511 → 0.679.

**Cause.** recall@20 is a hit-or-miss measure. Once a strong retriever is near
ceiling it ties often — and a tie counts as "no improvement", so early
stopping fires on a model that was still learning.

**Fix.** Select on nDCG@10, which is rank-sensitive and separates where recall
cannot. recall@20 is still reported; it just no longer decides.

### The generator refused everything

**Presented as.** Step 9 reporting `{'generated': 60, 'self_refused': 60}` —
a 100% refusal rate — which cascaded into step 10 producing
`threshold: None, coverage: 0.0`.

Those zeros are not a bug. They are a faithful report: no threshold can
control an error rate among answered queries when nothing is ever answered.

**Cause, part one.** Seven optimiser steps. The smoke run trained on 120
examples; the real run uses 6,000, roughly 375 steps.

**Cause, part two, and the real one.** A length asymmetry in the targets.
`INSUFFICIENT` is about two tokens; the answer targets were 45 words. Refusals
were only 28% of the training examples, yet cross-entropy is minimised fastest
by always emitting the short cheap target. The model found the degenerate
solution long before it could learn to answer.

**Fix.** Three parts:

| Change | From | To |
|---|---|---|
| Answer target length | 45 words | 25 words |
| Unanswerable share | 30% | 25% |
| Collapse detection | none | warn above 90% refusal |

The collapse check matters most. A model that refuses everything scores
perfectly on every safety metric and is useless, and nothing in the
abstention analysis would reveal it — the risk–coverage curve of a model that
never answers is simply empty. Steps 9 and 10 now flag it explicitly and
`calibration.json` carries a `refusal_collapse` field.

**That was not enough.** The next smoke run still refused 100%, so step 9 was
given a probe: generate for a sample with the **base** model before loading
the adapter.

```
base model refuses 42% of a 24-query probe (before any adapter)
...
REFUSAL COLLAPSE: 60 of 60 queries refused (100%)
The base model refuses only 42%, so TRAINING caused it, not the prompt.
```

That one number separates two very different problems. Had the base model
also refused everything, the prompt would have been at fault and no amount of
training would have helped.

**The real cause.** The answer target was formatted `[3] some text`, with the
gold passage at a **random** slot — deliberately, so the model could not learn
"always cite [1]". But that makes the first token of every answer target a
1-in-5 guess: high loss on the opening token of every answer, zero loss on
`INSUFFICIENT`. The gradient was saying *do not start answering*.

**Fix.** Citation moved to the end — `some text [3]` — so the copyable
content comes first and the hard token comes last. Learning rate halved to
5e-5 with longer warmup, since 1e-4 over a few hundred steps drives a LoRA
adapter to whatever degenerate solution is nearest.

**Lesson.** Two, both general. When a system is trained toward a safe output,
check it has not learned to produce only that — the metric that looks best is
the one to distrust. And when the loss is being minimised in a way you did not
intend, look at *which token* is expensive, not just at the total.

### Left padding corrupted every rotary position

**The one that caused the refusal collapse.** Three hypotheses had already
failed, so instead of a fourth, `diagnose_generator.py` measured the actual
probabilities:

| | P(refusal) at position 0 |
|---|---|
| answerable prompts | 0.69, 0.85, 0.85 |
| unanswerable prompts | 0.94, 0.84, 0.90 |

The model *had* learned the discrimination — unanswerable scores higher. But
the whole distribution sat far above 0.5, so answerable prompts lost the
argmax anyway. And the direction was the giveaway: with 26% of first-token
targets being the refusal, the Bayes-optimal output is 0.26. The model had
moved decisively **against** the prior, which class imbalance cannot produce.
The gradient itself had to be wrong.

**Cause.** The training collator left-padded without passing `position_ids`.
In `modeling_qwen2.py`:

```python
if cache_position is None:
    cache_position = torch.arange(0, inputs_embeds.shape[1])
if position_ids is None:
    position_ids = cache_position.unsqueeze(0)      # attention_mask unused
```

A sequence padded by *k* has its real tokens at positions *k…n* instead of
*0…n−k*, and *k* differs per example. `generate()` *does* derive positions
from the mask, so training and inference disagreed.

The symptom follows exactly. Locating a cited passage by position is
impossible under corrupted positions; emitting a fixed short string is not.
The model learned the only thing that remained learnable.

**Fix.** Right padding for training, left for generation.
`assert_positions_are_correct` raises if a training batch has real tokens
starting anywhere but index 0.

**Lesson.** No error, no warning, and a loss curve that fell from 0.78 to
0.22. It looked like successful training throughout.

### Training contexts were harder than inference contexts

**Cause.** At inference the generator receives the five passages that
survived hybrid retrieval and reranking. In training the context was built
from four of the **hardest re-mined negatives** plus the gold — by
construction the most confusable passages in the corpus.

Worse, unanswerable examples drew from the same hard negatives, so difficulty
correlated perfectly with the label. The model could separate the two
conditions without ever learning to look for support.

**Fix.** Context slots are a mixture — 40% mined negatives, 60% ordinary
corpus chunks — drawn identically for both conditions, so the only difference
between them is whether the gold passage is present.

**Lesson.** "Hardest available" is correct for a retriever, which must rank
the whole corpus. It is wrong for a generator, which only ever sees what
reranking passed along. I applied one component's recipe to another with a
different job.

### The conformal code was selection on its own evaluation data

**Cause.** The original threshold search kept whichever threshold's
*empirical* risk first dropped below alpha. With n calibration points there
are up to n candidates, and the minimum of n noisy estimates is biased
downward — the rule that looks safest is systematically the luckiest.

**Measured.** Simulated against a distribution with closed-form true risk, so
"true risk" means the real thing rather than a noisy test-set estimate:

| | feasible | mean true risk | P(violate) | target |
|---|---|---|---|---|
| fixed-sequence + Clopper-Pearson | 260/600 | 0.055 | 0.018 | ≤ 0.10 |
| uncorrected empirical risk | 600/600 | 0.106 | **0.575** | ≤ 0.10 |

**Fix.** `rag/abstention.py`. Candidates ordered most-selective-first, tested
in that fixed order with an exact Clopper-Pearson bound, halting at the first
failure. Fixed-sequence testing controls family-wise error at delta with no
multiplicity correction.

Getting there took three wrong turns, each recorded in the module:

*Bonferroni was vacuous.* At 200 candidates and delta = 0.1 each test runs at
0.0005, requiring ~73 answered queries with zero errors. Zero feasible rules
in 300 trials — correct, and useless.

*The walk started in the wrong place.* Certifying any risk needs
`n >= ln(delta)/ln(1-alpha)` answered queries, 22 at alpha = delta = 0.1.
Starting at the single most confident query halts immediately on a bound of
0.9 and reports infeasible for a healthy system.

*The 2D path ordering cost 3.5x coverage.* Ordering a grid by rank sum
reaches degenerate slivers partway along and halts. Matched quantiles form a
one-parameter family with monotone risk.

**Lesson.** A guarantee that has not been simulated is a hope. The failure
mode here was silent and the numbers looked entirely reasonable.

### A test harness that hid a broken test

**Presented as.** 54 passing locally, one failure the first time the suite
ran under real pytest in Colab:

```
TypeError: expected exception must be a BaseException type, not 'UnionType'
```

**Cause.** The test said `pytest.raises(ZeroDivisionError | ValueError)`.
pytest wants a tuple; the `|` union type is not accepted. My local runs used
a hand-written pytest shim that never validated its argument, so the broken
test passed everywhere except where it mattered.

**And the test was papering over something.** `chunk_corpus` had no explicit
check on the overlap. An overlap equal to the window size produced stride 0
and `range()` raised by accident; an overlap *larger* than the window
produced a negative stride, which yields an empty range - **no chunks, no
error**, discovered three steps later as an empty corpus.

**Fix.** Explicit validation at the top of the function, and a test that
checks all three cases rather than catching whatever happened to be thrown.

**Lesson.** This is the second time a harness that normalised away a bug was
worse than no harness - the notebook line-endings were the first. Run the
real tool in the real environment before trusting a green result.

### Per-example mean loss made a 26% class behave like a 76% one

**The actual cause of the refusal collapse**, found only after the padding
fix changed nothing at all - loss 0.4670 against 0.4695 before, refusal still
100%.

**Why the padding fix was inert.** The T4 profile uses
`train_batch_size: 1`. With one sequence per batch there is nothing to pad,
so left and right are identical. The padding bug is real and bites on the L4
profile at batch 2, but it was never active in any run observed here.

**The real mechanism.** `CrossEntropyLoss` averages over non-ignored tokens
*in the batch*, so at batch size 1 each example is normalised by its own
target length:

| | share | target tokens | weight on position 0 |
|---|---|---|---|
| refusal | 0.26 | 3 | 0.26 / 3 = **0.0867** |
| answer | 0.74 | 27 | 0.74 / 27 = **0.0274** |

A 3-token refusal concentrates a third of its gradient on position 0; a
27-token answer spreads the same total across twenty-seven. The ratio is
3.2 : 1 in favour of refusing.

Predicted P(refusal) at position 0: **0.76**.
Measured by `diagnose_generator.py`: **0.69 - 0.94**.

That is what had been invisible through four rounds of hypotheses. The class
balance was 26/74 and the *gradient* balance was 76/24.

**Fix.** Sum-reduce the loss and divide by a fixed `token_norm` instead of
letting each example normalise itself. Every token then carries equal
weight whichever example it came from, and position-0 supervision matches
the true 26/74 prior. The logged value is `loss_sum / n_tok`, a per-token
mean that stays comparable across batches of different target length.

**Lesson.** Two. When a model moves decisively *against* the class prior, the
gradient is wrong, not the data - class imbalance cannot produce that and the
arithmetic says so in one line. And a fix that changes nothing is evidence:
it rules out a cause, which is worth as much as confirming one.

## Dependency problems

### pip downgrading Colab's environment

```
gradio 6.31.0 requires huggingface-hub>=1.16.0, but you have 0.36.2
```

**Cause.** `transformers~=4.46` and `datasets~=3.1` pulled `huggingface_hub`
backwards, breaking Colab's preinstalled packages.

**Fix.** Floors only, no upper pins, and `--upgrade-strategy only-if-needed`.
Stage 1 needs nothing installed at all — Colab already ships every package it
touches.

**Note.** `pip` reporting a conflict does not mean the install failed. Check
whether the code actually runs before changing anything.

## Playbook

| Symptom | First check |
|---|---|
| A step re-runs when it should skip | is `_N_name.done` present? a failed step leaves none |
| A step skips when it should re-run | `--force`, or delete the marker |
| OOM in step 8 | lower `generator.train_batch_size`, raise `grad_accum` |
| Retrieval metrics near zero | query prefix and CLS pooling |
| Loss falls, metrics do not move | `in_batch_acc` — is the task too easy? |
| `conformal_threshold` returns `inf` | no threshold meets α; this is a result |
| Notebook fails preflight | run the pipeline, or the placeholder generator |
| A fix appears not to apply | did `git pull` actually succeed? |

## Reading a run

```bash
cat OUT/_3_remine.done                    # step headline numbers
cat OUT/retriever2/metrics.json           # before and after
head OUT/retriever1/train_log.jsonl       # in_batch_acc at step 25
cat OUT/analysis/calibration.json         # threshold, coverage, null control
ls OUT/*/checkpoint.pt                    # present ⇒ that step did not finish
```

A `checkpoint.pt` left in a step's folder means that step was interrupted.
Successful steps delete theirs.
