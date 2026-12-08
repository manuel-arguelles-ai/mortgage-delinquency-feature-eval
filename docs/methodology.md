# Methodology

This document explains *how* the evaluation is built. Full detail is in
[`en/measurement.md`](en/measurement.md), [`en/label-audit.md`](en/label-audit.md),
[`en/external-series.md`](en/external-series.md) and [`en/spec.md`](en/spec.md) (Spanish originals sit next to the `en/` folder).

## Problem

Classify mortgages that will become delinquent. The data is a loan-month panel (Fannie Mae Single-Family
Loan Performance, Jan 2020 – Dec 2025: 267,361 loans, 11,377,904 rows, one row per loan and month).

- **Label (`ever`).** A loan-month is positive if the loan reaches 2 or more missed payments in *any* month
  of the next 12. Positive rate 1.93 % of labelled rows (0.50 % among loans that are current at t).
- **Population.** Always loans that are current at the observation month.
- **Metric.** Gini on the test year (Gini = 2·AUC − 1). PR-AUC is also reported, because with ~1 % positives AUC reads optimistically.
- **Split.** Temporal: train 2020-01 → 2022-12, test 2024-01 → 2024-12, with a 12-month gap. A random split would mix eras whose base rate moves from 2.15 % (2020) to 0.55 % (2024) and would leak across the repeated rows of one loan.
- **Censoring.** `meses_seguimiento` marks rows without 12 months of follow-up; only rows with full follow-up have a valid label, and the column itself is forbidden as a feature.

## Step 1. Measure the instrument before the idea

With ~0.5 % positives among current loans, two near-identical runs can differ by chance. Before testing any idea:

1. **A/A test.** Run the base configuration against itself plus a *placebo* feature (deterministic noise per loan and month, unrelated to the label), 10 paired seeds. Expected difference ≈ 0; observed −0.0009 ± 0.0012.
2. **Noise of the paired difference.** σ_d = 0.0039.
3. **Minimum detectable effect.** MDE = 2.8·σ_d/√n: 0.0063 (3 seeds), **0.0049 (5 seeds)**, 0.0035 (10 seeds). Smaller effects cannot be told from noise.
4. **Which variance dominates.** Loan sampling (σ 0.0101) over the model seed (σ 0.0023). So final numbers carry a bootstrap over loans, not only a seed interval.

Consequence: test families of features (larger expected effect), not single variables.

## Step 2. Never compare levels, compare pairs

Every comparison uses the same seeds in both arms and averages the paired *difference*. Selection happens on a **validation** period; the **test** year is consulted at most 3 times since the specification was frozen, each logged in [`holdout_log.jsonl`](holdout_log.jsonl).

## Step 3. Keep the future out

Two independent layers, each validated by mutation (inject a known defect and require the check to fail):

- **Static guard** ([`../guarda.py`](../guarda.py)). Rejects `LEAD`/`FOLLOWING`, forbidden future-looking columns (the `malo_peor_mes_*` family, `meses_seguimiento`), windows without temporal order, and non-temporal orderings. Catches 9 of 9 seeded leaks and lets 4 of 4 legitimate features through. The first version caught 3 of 7.
- **Shifted cutoff-T audit** ([`../agent/corte_t.py`](../agent/corte_t.py)). Recomputes each feature on data truncated at a month T and requires identical values for the past. Covers external series, including a T that falls mid-quarter. The first version had low power (a quarterly price index leaking at a quarter-end T went unseen) and was fixed.

External series are built **as-of**: the value for month t uses only what had been published before t (mortgage rate +1 month, state unemployment +2, state house prices +3 after quarter end). Limitation: the latest vintage is used, not real-time vintages.

## Step 4. Accept features as families, with correction

Candidate features are grouped into hypothesis families (`ltv`, `refi`, `macro`, `burnout`, then `ltv_mas`, `macro_rel`). A family is accepted only if its paired validation gain survives a **Holm** correction across the family tests of that batch. Every candidate leaves a JSON **card** (hypothesis, configuration, result, verdict, evidence), validated against [`../agent/tarjeta.schema.json`](../agent/tarjeta.schema.json); coverage is checked to be 100 %.

An agent that proposes features operates inside this: only within accepted families, under a cost cap (at most 15 candidates, 40 trainings per round, stop after 3 rounds without acceptance), and its proposals pass the same guard and the same paired measurement.

## Step 5. Report the decomposition, not just the score

On the test year, over 5 paired seeds: re-tuning the model +0.027, excluding 2020 +0.003, the `ltv` family +0.0001 (accepted on validation, **not confirmed on test**), `refi`/`macro`/`burnout` −0.014 to −0.017 because they use rate or unemployment *levels* that shift between training (3 % rates, 2020–21) and test (5–7 %). A relative version (`macro_rel`) designed to fix that also did not help. See [`results.md`](results.md).

## What this design does not claim

- It does not prove that no useful feature exists, only that none was found here that survives a clean measurement.
- With one test year and 5 seeds, the bootstrap interval around 0.724 still contains 0.72.
- It does not cover production cost, drift beyond 2024, or fairness.
