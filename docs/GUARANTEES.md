# What this system certifies, and what it does not

Five certificates, each answering a question the others cannot. All share one
machinery — an exact Clopper-Pearson bound and a fixed-sequence search — and
differ only in the loss and the partition.

## The four claims

| Certificate | Claim | Module |
|---|---|---|
| Selective error | `P(wrong \| answered) <= alpha` w.p. `1-delta` | `abstention.select_threshold_1d` |
| Risk control | `E[ungroundedness] <= alpha` | `certify.crc_threshold` |
| Retrieval sufficiency | `P(relevant in top-k) >= bound` w.p. `1-delta` | `certify.certify_retrieval_sufficiency` |
| Per-group | the first claim, **within each group** | `certify.mondrian_rules` |

## Why not just one

**Selective error is binary.** An answer contradicting its passage and one
that paraphrases loosely both count as wrong. Risk control extends the bound
to a graded loss.

**Risk control is unconditional.** Abstentions contribute zero, so answering
one query in three hundred with a maximally ungrounded answer still shows an
average loss of 0.003. The guarantee is kept by covering little, not by
answering well. **Always read `coverage` beside `cal_risk`.** Selective error
is what bounds the conditional rate.

**Retrieval sufficiency is about the index, not the model.** It holds
whatever generator consumes the passages, so it travels — and beside the
end-to-end certificate it separates "evidence missing" from "evidence present
and unused".

**A global rule hides who pays for it.** In simulation a global rule was
*infeasible* while the easier group certified at 48.7% coverage. Per-group
certification recovered coverage the global rule could not reach at all, and
named the group it could not certify instead of folding it in silently.

## The hard floor

Certifying any risk requires

    n  >=  ln(delta) / ln(1 - alpha)

answered queries with a perfect record — **22** at `alpha = delta = 0.1`,
**45** at `alpha = 0.05`. Below that no guarantee exists at any coverage,
because the sample cannot distinguish a 10% error rate from 0%.

On 324 evaluation queries that is a **floor of 6.8% coverage**, independent of
how good the system is. Mondrian partitioning pays this cost per group, which
is why a partition that is too fine certifies nothing.

## Validated, not asserted

Simulated against a distribution whose true risk is known in closed form, so
"true risk" means the real thing rather than a noisy test-set estimate:

| | feasible | true risk | P(violate) | target |
|---|---|---|---|---|
| fixed-sequence + Clopper-Pearson | 260/600 | 0.055 | **0.018** | <= 0.10 |
| uncorrected empirical risk | 600/600 | 0.106 | **0.575** | <= 0.10 |
| conformal risk control | 400/400 | 0.2475 (E) | — | <= 0.25 |

The second row is what this project had before. Picking the threshold whose
empirical risk first drops below alpha is selection on the evaluation sample:
the minimum of n noisy estimates is biased downward, so the rule that looks
safest is the luckiest.

## What no certificate covers

**Input the calibration set never contained.** Conformal validity assumes
exchangeability. `robustness.py` measures the degradation under seven
perturbations and separates the meaning-changing ones — a system holding its
coverage under negation is confidently answering a question nobody asked.

**A corpus that is wrong.** Every certificate assumes retrieved passages are
trustworthy. On user-written text they may contradict each other, carry
instructions, or be a decade stale. `guards.py` surfaces each as a signal for
the abstention layer rather than a silent veto.

**A component that is absent.** `guards.with_fallback` degrades and records
it. Numbers produced by a substituted component no longer describe the
pipeline the reader believes they describe, so every substitution is in the
results bundle.
