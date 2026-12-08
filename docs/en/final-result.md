# Final result

Generated on 2026-10-23 05:35 by `tools/resultado_final.py` (commit `18d7624`). (English translation of docs/resultado_final.md) Test 2024, `ever` label (delinquent = 2 installments in any of the following 12 months), **current (performing) customers**, 5 paired seeds.

## Result
**Mean Gini of the final configuration: 0.7239** (standard deviation across seeds 0.0018; 95% CI of the mean across seeds 0.7216 to 0.7261; 95% CI by loan bootstrap, average of the seeds: 0.7023 to 0.7458).
The requester's target (Gini 0.72): **reached on average** (+0.0039). Note: the 95% CI by loan bootstrap (the uncertainty of the test set) includes values below 0.72, so the target is reached on average, not with certainty. Total improvement over the original baseline: **+0.0304**.

**Paired decomposition on the test (5 seeds):**
- Exclude 2020 from training (moratoria): **+0.0033** (standard error 0.0010, p = 0.027). Confirms what was seen in validation (split B: +0.0285).
- Add the `ltv` family (accepted in validation with +0.0058): **+0.0001** (standard error 0.0009, p = 0.954). **Not confirmed on the test**: it provides no measurable effect over the model without it. For parsimony it would be better to leave it out; the final configuration was not changed with this finding (deciding with the test would be reusing the holdout).

| Configuration | Mean Gini | Deviation | 95% CI of the mean (across seeds) | 95% CI loan bootstrap (average) |
|---|---|---|---|---|
| Original baseline (30% of loans, depth 5, spw ~90) | 0.6935 | 0.0160 | — | — |
| Final model, 42 base variables, trains 2020-01→2022-12 | 0.7206 | 0.0023 | 0.7177 to 0.7234 | 0.6977 to 0.7440 |
| Final model, 42 base variables, trains from 202101 | 0.7238 | 0.0031 | 0.7200 to 0.7276 | 0.7020 to 0.7470 |
| Final model + accepted families (ltv), trains from 202101 | 0.7239 | 0.0018 | 0.7216 to 0.7261 | 0.7023 to 0.7458 |

Batch 2 iterates on the diagnosis (refi, macro and burnout use the level of the rate or of unemployment, which changes regime between training and test): `macro_rel` uses deviations from the national average of the same month and `ltv_mas` extends the accepted family; `ltv_mas` is compared against `ltv`. Neither is accepted.

The improvement from the model change alone (no new variables and training on 2020-2022) over the original baseline is **+0.0271**: it is most of the progress.

## New variable families (evaluated in validation; Holm across 4 in batch 1 and across the 6 tests in batch 2)
| Family | Delta Gini | Adjusted p | Accepted |
|---|---|---|---|
| ltv | 0.0058 | 0.0242 | yes |
| refi | -0.0139 | 0.0242 | no |
| macro | -0.0146 | 0.0105 | no |
| burnout | -0.0168 | 0.0118 | no |
| macro_rel (batch 2) | -0.0005 | 1.0 | no |
| ltv_mas (batch 2) | -0.0010 | 1.0 | no |

Measurement details in `docs/measurement.md`; label audit in `docs/label-audit.md`; guards validated by mutation in `tests/`.

## Test queries (since the spec)
Log in `docs/holdout_log.jsonl`; limit 3. Queries prior to the spec (baseline, batch 01, "all versus current") contaminate the test for old decisions; the decisions of this spec were made in validation.

## Limits
- A single test set (2024) and 5 seeds; the 95% CI across seeds with 5 replicates is wide.
- The external series use the latest published version, not the real-time one (revisions cannot be reconstructed).
- The horizon definition was confirmed verbally with the requester ("next 12 months"); we did not see their code or their variable list, so the comparison with the requester's 0.72 is of the same stated definition, not verified.
- The model improvements were chosen in validation (another period, another delinquency rate) and confirmed on the test.
- Production cost and stability beyond 2024 were not evaluated.
