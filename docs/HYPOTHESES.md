# Pre-registered hypotheses

Written **before** the full run, with numeric decision rules fixed in
advance. Every prediction below is derived from smoke runs on 3,000
documents or from simulation — none from the 57,638-document corpus.

The point is that a prediction made afterwards is not a prediction. Where
the outcome contradicts what is written here, the report states so rather
than quietly adjusting the claim.

| | Hypothesis | Prediction | Rejected if |
|---|---|---|---|
| **H1** | Off-the-shelf `bge-base` beats BM25 on FiQA | nDCG@10 ≈ 0.40 vs ≈ 0.24 | dense ≤ BM25 |
| **H2** | Re-mined negatives differ from BM25's | mean overlap < 0.15 | overlap ≥ 0.15 |
| **H3** | Round 1 improves on the public checkpoint | Δ nDCG@10 > 0 | Δ ≤ 0 |
| **H4** | Round 2 improves on round 1 | Δ nDCG@10 > 0 | Δ ≤ 0 |
| **H5** | Equal-weight fusion hurts | w=0.5 worse than w=0 on dev | equal weight is best |
| **H6** | Reranking helps on the stronger base | `dense_rerank` > `dense_tuned` | no improvement |
| **H7** | Refusal is learned, not prompted | trained rate ≫ base rate (0%) | trained ≈ base |
| **H8** | Refusal rate tracks the training prior | 0.15 ≤ rate ≤ 0.45 (prior 0.25) | outside that band |
| **H9** | The model separates supported from unsupported | margin separation > 0.10 | ≤ 0.10 |
| **H10** | Greedy decoding discards the margin | disagreement > 0.20 | ≤ 0.20 |
| **H11** | The in-domain control is harder to refuse than the OOD one | ablated answered > OOD answered | ablated ≤ OOD |
| **H12** | A threshold is certifiable at α = 0.25 | `selective_1d.feasible` is true | infeasible |
| **H13** | Certification costs coverage | naive coverage > certified | certified ≥ naive |
| **H14** | Two scores beat one | best 2D coverage > 1D coverage | 2D ≤ 1D |
| **H15** | The guarantee degrades on meaning-changing perturbations | risk exceeds α on negation | holds under negation |

## What the experiment can and cannot resolve

**648 test queries.** For a binomial proportion near 0.4, the 95% interval
half-width is about ±0.038. So a ladder gap smaller than roughly **0.04
nDCG@10 is not resolvable** at this sample size, whatever the point estimates
say. H6 and H4 are both at risk of landing inside that band, and if they do
the report says "not distinguishable" rather than naming a winner.

**Paired comparison helps.** Adjacent rungs are evaluated on the *same*
queries, so a paired bootstrap on per-query reciprocal rank is far more
sensitive than comparing two independent intervals. The ladder reports both;
the paired test is the one that decides.

**324 evaluation queries after the calibration split.** At α = δ = 0.1 the
minimum certifiable answered set is 22, a **coverage floor of 6.8%**. Below
that no certificate exists however good the system is, which bounds what H12
can show.

**150 ablated and 200 out-of-domain controls.** A false-answer rate below
about 2% is indistinguishable from zero on 150 queries.

## Predictions I expect to be wrong

Stated now so that being wrong costs something.

**H4 (round 2 improves).** Smoke showed −0.003 to −0.006 at 12 optimiser
steps, which is noise, but it has never once been positive. I expect this to
come out near zero and be reported as not distinguishable.

**H9 (separation > 0.10).** Smoke measured **+0.020** at 50 steps. The real
run has roughly 7× more, but I have no evidence that scaling closes a gap
this small, and the generator is 0.5B on a T4.

**H14 (two scores beat one).** The second dimension costs multiplicity, and
on 324 evaluation queries that cost may exceed what the extra freedom buys.
Simulation showed 2D winning only when a single score provably cannot reach
the target.

## Rules fixed before seeing results

1. α = 0.25, δ = 0.10, calibration fraction 0.5 — not tuned afterwards.
2. The ladder is reported with paired bootstrap intervals; gaps whose
   interval includes zero are reported as *not distinguishable*, never as a
   winner.
3. `hybrid_rerank` remains the system fed to generation regardless of whether
   `dense_rerank` scores higher, so the generation and abstention results are
   not selected post hoc.
4. A hypothesis rejected by its stated rule is reported as rejected. No rule
   is revised after the run.
