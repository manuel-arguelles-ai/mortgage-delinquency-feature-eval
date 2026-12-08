# ML problem: detect mortgages that will fall into delinquency

Origin: request from an external reviewer (chat of 2026-10-20): "classification model from US banks to detect delinquents".
The panel is a prepared version of the public Fannie Mae dataset; the dictionary marks which columns come already built.

## Data (verified on 2026-10-22)
- `~/Downloads/behavioral_panel_es.parquet` (110 MB; the " (1)" copy is identical, same md5) and `diccionario_behavioral_panel.xlsx` (also identical).
- Fannie Mae Single-Family Loan Performance: **11,377,904 rows, 267,361 mortgages, 44 columns, January 2020 to December 2025 (72 months)**.
  One row per mortgage and month (`id_prestamo`, `mes`).
- Columns: `cuotas_atrasadas` (dq), balance, rates, LTV, DTI, credit score, state, property type, etc.; 9 of them with relevant gaps (spouse 55%, insurance 55%).

## Label (closed with the requester on 2026-10-22-23)
- **It does not come in the file.** Current definition: `moroso = cuotas_atrasadas >= 2` (the requester's threshold) **in some month of the next 12** (`ever` mode; "next 12 months", confirmed by the requester). Positives: **1.93%** of the labeled rows.
- Alternative reference definition (`point`, only month t+12): 0.83% positives; it is kept as a sensitivity (`docs/label-audit.md`). The 90-day standard (3 installments) is not used.
- `meses_seguimiento` marks the censoring: only the rows with 12 months of follow-up (8,294,180) have a valid label. **It cannot be used as a variable** (the guard rejects it).
- **Population and metric (requester):** the model is always on current clients; the metric is **Gini on the test** (not AUC); split by years (train on the earlier ones, test on the last).

## Baseline and target
- **Requester's target: Gini 0.72** (on current clients, 2024 test). They had said 0.70 first.
- **Own baseline (Oct 23): Gini 0.694 ± 0.016** across seeds (5 seeds, original XGBoost). The 0.712 figure from seed 42 was the most favorable.
- Gini = 2·AUC − 1: 0.72 is equivalent to AUC ≈ 0.86. With ~1.9% positives the AUC looks optimistic; PR-AUC is also reported.
- The data and exact variables with which the requester measured their figure are unknown ("the variables are already built"); the comparison is by declared definition, not verified.

## Findings that condition the design
- **Strong imbalance:** bad = **0.83%** of the labeled rows. Among those current at t (dq = 0), 0.50%. Use PR-AUC, not accuracy.
- **The rate changes over time:** 2.15% (2020 snapshots), 0.92% (2021), 0.72% (2022), 0.68% (2023), 0.55% (2024). A random split would mix eras; a **temporal split** is needed, as in the PF.
- **Leakage:** the columns `malo_peor_mes_3 … 12` already look at the future. **They cannot be variables.**
- **Repeated mortgages:** each mortgage contributes up to 60 nearly identical rows. The split must separate by mortgage or by time so as not to leak between training and test.

## Why it fits the feature engineering agent
The raw variables are almost all static at origination. What predicts delinquency is in the **dynamics** (lags and trends of overdue installments, balance change, current rate vs original, age), which must be built with windows prior to t. That is exactly what the agent must propose and validate.
