# Label audit (F1)

Generated on 2026-10-23 04:43 by `tools/auditoria_etiqueta.py`. Everything on current (performing) customers; final model configuration; paired seeds.

## 1. Censoring policy (loans that end before the horizon)
38% of loans end before the end of the panel; among them, 2.38% have a delinquency >= 2 in their last row (0.5% among those still alive). With the current policy (**discard**) those rows have no label; with `terminal_delinquent_as_bad` they are labeled as bad if they were already delinquent.

| | Labeled rows | % of positives |
|---|---|---|
| Discard (current) | 8,294,180 | 1.929% |
| terminal_delinquent_as_bad | 8,322,412 | 2.262% |

Gini in validation (5 seeds): mean delta **+0.0004** (standard error 0.0018): indistinguishable from noise (less than 2 standard errors).
Warning: the two labels are different populations, so the delta is not a model improvement but a change of the question. It serves to know how much the difficulty changes.

## 2. Effect of the 2020-2021 moratoria (moratoria)
Development split B (trains 2020-01→2021-12, test 2023-01→2023-06), 3 seeds. Training **with** 2020 is compared against **without** 2020.
Gini with 2020: 0.7104; without 2020: 0.7388; mean delta **+0.0285** (standard error 0.0006): exceeds 2 standard errors.

## 3. Sensitivity to the horizon definition
| Definition | Mean Gini (validation, 3 seeds) |
|---|---|
| `ever`: in any month of t+1..t+12 | 0.6623 |
| `point`: exactly at t+12 | 0.6901 |
They are different questions; the delta (+0.0278) only informs the difference in difficulty. The requester confirmed "next 12 months" (G-07): `ever` is used.

## Limits
- Three seeds in the moratoria and the sensitivity: low power.
- A hazard/survival model for prepayment was not tested (left for the future).
