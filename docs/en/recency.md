# Training recency and test length (validation)

Round `rec` (`tools/barridos/rec.json`), 30 trainings, 5 paired seeds, final model, 42 variables, current (performing) customers, `ever` label. It does not touch the 2024 test: the test is 2023 (dev C: 2023-07→12; dev B: 2023-01→06 and 2023-01→12). Data in `evidencias/recencia.json`.

## Question
Training ends in 2022-12 because the label looks 12 months ahead and the test starts in 2024-01 (`test_start >= train_end + horizonte`). How much is lost by not using more recent data?

## Result (test 2023-07→12, 5 seeds)
| Configuration | Trains | Gini | Delta versus `ref` | p |
|---|---|---|---|---|
| `viejo12` | 2020-07→2021-06 (12 m) | 0.7140 | −0.0100 (SE 0.0017) | 0.004 |
| `ref` | 2021-01→2021-12 (12 m) | 0.7240 | — | — |
| `rec12` | 2021-07→2022-06 (12 m) | 0.7316 | +0.0077 (SE 0.0010) | 0.002 |
| `rec18` | 2021-01→2022-06 (18 m) | 0.7326 | +0.0086 (SE 0.0013) | 0.003 |

- With a fixed-length window (12 months), each 6 months more recent contributes on the order of +0.008 to +0.010 of Gini; all exceed the MDE (0.0049) and keep the sign in all 5 seeds.
- Adding 6 months of older data to `rec12` (`rec18`) adds only +0.0010: what matters is proximity, not volume.

## Test length (trains 2021-01→12)
| Test | Gini | 95% bootstrap CI (width) |
|---|---|---|
| 6 months (2023-01→06) | 0.7354 | 0.0469 |
| 12 months (2023-01→12) | 0.7299 | 0.0428 |

Going from 12 to 6 months of test widens the CI by only ~10%: the width is dominated by the number of loans, not the months. The Gini difference between the two (−0.0055, p = 0.136) is due to the period, not the method.

## What it implies
- A model trained up to 2023-06 and tested on 2024-07→12 would probably perform about +0.008 better than the 2022-12 one; in production it is retrained with the latest labeled month, so the 0.724 is conservative for that use.
- It is not confirmed on the test: doing so would spend holdout queries (budget of 3 exhausted).
- Limits: 6-month test window, a single period, MDE taken from the A/A test of split A, and `viejo12` includes 2020 (moratoria), which enlarges its drop.
