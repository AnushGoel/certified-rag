# `results/analysis.json`

Written by step 12. The report notebook reads this and draws; it computes
nothing. `schema_version` is bumped whenever a key changes shape, and the
notebook checks it rather than failing with a `KeyError` three cells in.

## Top level

| Key | Contents |
|---|---|
| `schema_version` | integer, currently 1 |
| `certificates` | every guarantee the system can support |
| `ladder_significance` | paired, Holm-corrected comparison of adjacent rungs |
| `decomposition` | oracle ceiling and where the error lives |
| `naive_vs_certified` | what the guarantee costs in coverage |
| `robustness` | coverage and risk under each perturbation |
| `guards` | injection, staleness, contradiction |
| `alpha_sweep` | coverage at each target error rate |
| `worked_examples` | one full query per failure category |
| `skipped` | artefacts that were missing, and why |

## `certificates`

| Key | Claim |
|---|---|
| `selective_1d` | `P(wrong \| answered) <= alpha` w.p. `1-delta` |
| `selective_2d` | the same, over a pair of scores; `best_pair` names the winner |
| `risk_control` | `E[ungroundedness] <= alpha` — **unconditional**, so read `coverage` beside it |
| `retrieval_sufficiency` | a lower bound on how often the evidence was there at all |
| `per_group` | the first claim, certified separately within each group |
| `aurc` | how well a score *orders* correct ahead of wrong, independent of any threshold |
| `refusal` | refusal rates split by whether support was retrieved, plus margin distributions |
| `decoding` | scored margin vs greedy generation, and how often they disagree |

Each certificate carries `rule` (fitted on calibration) and `held_out`
(measured on a disjoint split). The two agreeing is the evidence that the
guarantee means something.

## Four query populations

| `regime` | What it is | What it tests |
|---|---|---|
| `answerable` | the FiQA test split | normal operation |
| `ablated` | real test queries with their relevant documents filtered out of retrieval | **in-domain** unanswerable — the tight bound |
| `ood` | NFCorpus queries against the financial corpus | out-of-domain unanswerable — a floor only |
| `perturbed` | test queries under typos, negation, entity swap, distractors, truncation | whether the guarantee survives non-exchangeable input |

The `ablated` population is the one that matters. The `ood` queries are
unanswerable *and* off-topic, so refusing them is easy; ablated queries are
phrased identically to answerable ones and drawn from the same distribution,
so answering one means answering with no support at all.

## `ladder_significance`

Adjacent rungs only — each adds exactly one component, so the adjacent
difference is what that component did.

Paired on the same queries, because query difficulty is shared variance that
cancels in the difference. In simulation the paired interval came out six
times tighter and detected a real +0.019 that marginal intervals called "no
difference". Holm-corrected across the comparisons: uniformly more powerful
than Bonferroni at the same family-wise error rate, and valid under the
dependence adjacent rungs obviously have.

`verdict` is `improves`, `degrades`, or `unclear`. It is deliberately
conservative: a difference whose adjusted p-value clears 0.05 but whose
interval contains zero is called unclear.

## Reading it correctly

**Coverage beside risk, always.** A risk of 0.02 at 3% coverage is a system
that almost never answers, not a good one.

**`feasible: false` is a result.** It means no threshold meets the target at
any positive coverage. `alpha_sweep` shows where it becomes achievable.

**Risk control is in expectation.** A single evaluation split can exceed
alpha without the procedure being wrong; the simulation in
`tests/test_certify.py` averages over 300 draws for exactly that reason.

**Below `ln(delta)/ln(1-alpha)` answered queries no certificate exists** —
22 at `alpha = delta = 0.1`. That is a hard floor independent of system
quality.
