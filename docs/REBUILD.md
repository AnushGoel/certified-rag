# Retrieval-Augmented QA with Certified Abstention

A RAG system that declines to answer when the evidence will not support one,
and **certifies** the error rate among the answers it does give.

> AAI 6620 Applied Natural Language Processing

## Status

This is a rebuild. The previous version worked through retrieval but its
generator collapsed to refusing every query, and three attempts to patch it
by hypothesis all failed. Writing a diagnostic instead found two bugs that no
amount of hyperparameter tuning would have fixed.

**Done and validated (31 tests, all offline):**

| Module | What | Tests |
|---|---|---|
| `rag/abstention.py` | selective prediction with a finite-sample guarantee | 16 |
| `rag/retrieval.py` | BM25, rank fusion, document-level metrics | 10 |
| `rag/modeling.py` | encoders and collation, with the padding fix | 5 |
| `rag/common.py` | step contract, keyed RNGs, IO | — |
| `rag/config.py` | configuration and hardware profiles | — |

**Next:** `rag/data.py`, the pipeline steps, the report notebook. The
retrieval half of the old pipeline (steps 1–7) is proven and ports directly.

## The two bugs

### Left padding corrupted every rotary position

A causal LM trained with left padding and no explicit `position_ids` gets
positions from `arange(seq_len)`, which ignores the attention mask. A
sequence padded by *k* has its real tokens at positions *k…n* instead of
*0…n−k*, and *k* differs per example. `generate()` derives positions
correctly from the mask, so training and inference disagreed.

The symptom was specific and misleading. Locating a cited passage by position
is impossible under corrupted positions; emitting a fixed short string is
not. **The model learned the only thing that remained learnable** — refusing.

Train right-padded, generate left-padded. `assert_positions_are_correct`
enforces it.

### Training contexts were harder than inference contexts

At inference the generator sees the top five passages after reranking. In
training I built the context from four of the *hardest re-mined negatives*
plus the gold — by construction the most confusable passages in the corpus.

Worse, unanswerable examples drew from the same hard negatives, so difficulty
correlated perfectly with the label. The model could separate the conditions
without ever learning to look for support.

"Hardest available" is right for a retriever, which ranks the whole corpus,
and wrong for a generator, which only sees what survived reranking.

## The contribution

Selective prediction with a guarantee that survives being checked.

**The problem with the obvious approach.** Sweeping thresholds and keeping
the one whose empirical risk first drops below α is selection on the
evaluation sample. The minimum of *n* noisy estimates is biased downward, so
the rule that looks safest is the luckiest. In simulation it exceeds its
target **57.5%** of the time.

**What this does.** Candidates are ordered most-selective-first and tested in
that fixed order with an exact Clopper-Pearson bound. The search halts at the
first failure, and the last rule that passed is returned. Fixed-sequence
testing controls family-wise error at δ with **no multiplicity correction** —
a rule is examined only if every more selective rule already passed.

Bonferroni was tried first and is useless here: at 200 candidates and δ = 0.1
each test runs at 0.0005, requiring ~73 answered queries with zero errors
before certifying anything. Correct, and vacuous.

**Validated by simulation** against a distribution whose true risk is known in
closed form, so "true risk" means the real thing rather than a noisy estimate:

| | feasible | mean true risk | P(violate) | target |
|---|---|---|---|---|
| fixed-sequence + Clopper-Pearson | 260/600 | 0.055 | **0.018** | ≤ 0.10 |
| uncorrected empirical risk | 600/600 | 0.106 | **0.575** | ≤ 0.10 |

### A quantity worth knowing

To certify any risk you need

    n  >=  ln(delta) / ln(1 - alpha)

answered queries with a perfect record — **22** at α = δ = 0.1, **45** at
α = 0.05. Below that no guarantee exists at any coverage, because the sample
cannot distinguish a 10% error rate from 0%.

This is not a detail. Starting the search at the single most confident query
halts immediately on a bound of 0.9 and reports infeasible for a healthy
system. That was a real bug, and `min_certifiable_n` is its regression test.

### Two scores, when one will not do

Retrieval confidence and groundedness fail independently: evidence present
but unused, or absent but agreed with. With P(correct) = s_r · s_g,
thresholding either score alone cannot push risk below 0.5 however much
coverage it sacrifices. Two scores reach α = 0.25; one cannot.

The region family is matched quantiles rather than arbitrary rectangles, and
the simulation says why:

| ordering | feasible | coverage | violations |
|---|---|---|---|
| by rank sum | 55/120 | 0.0096 | 0 |
| by min rank | 61/120 | 0.0139 | 0 |
| **matched quantiles** | **66/120** | **0.0350** | 0 |

Ordering a grid by rank sum reaches degenerate slivers partway along the
path, and one halts the search before any good balanced region is reached.
Matched quantiles form a one-parameter family with monotone risk — three and
a half times the coverage for the same guarantee.

## Tests

```bash
pytest tests/ -q      # 31 tests, no network, no GPU
```

They target what fails silently. A BM25 missing length normalisation still
returns plausible rankings; left padding still produces a falling loss curve;
a threshold fitted on its own evaluation data still produces a number.
