# Noise measurement (F0)

Generated on 2026-10-23 03:51 by `tools/medicion_resultado.py`. Context: **validation** split, current model configuration, current (performing) customers, `ever` label.

## A/A test
Base versus base plus a **placebo** variable (deterministic noise per loan and month, unrelated to the label), 10 paired seeds. Expected: mean difference ≈ 0.

| Measure | Value |
|---|---|
| Mean difference (placebo − base) | -0.0009 (standard error 0.0012) |
| σ of the paired difference (σ_d) | **0.0039** |
| σ of the Gini across seeds (base, sample and model vary at the same time) | 0.0101 |
| Implied paired correlation ρ | 0.92 |

## Minimum detectable effect (MDE)
With α = 0.05 two-tailed and 80% power (normal approximation, MDE = 2.8·σ_d/√n):

| Paired seeds | Gini MDE |
|---|---|
| 3 | 0.0063 |
| 5 | **0.0049** |
| 10 | 0.0035 |

To detect **+0.004**, ≈ 8 paired replicates would be needed; to detect **+0.010**, ≈ 2. That is why variable families are tested (larger expected effect) and not individual variables.

## Which variance dominates (fixed split versus variable split)
- Fixed loan sample (fixed split), only the model seed varies: σ = **0.0023** (5 runs).
- Sample and model vary at the same time: σ = **0.0101** (10 runs).
- Dominant: **the loan sample (data)**.

Reading: if data variance dominates, fixing the split lowers the noise but the conclusion remains conditioned on that sample; that is why it is accompanied by a 95% CI by loan bootstrap in the final results.

## Limits
- σ_d was measured with a placebo variable, which does not touch the mechanism of a real variable (a useful variable changes the model more); it is a noise floor, not a ceiling.
- It is a normal approximation with few replicates; the MDE has its own uncertainty.
