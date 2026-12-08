# Open decisions

None is made. Each one is closed with a data point, not with a preference.

## 1. What the "feature engineering solution" is
- **A. Agent that proposes variables.** Reads schema and profile of the tables, proposes variables as SQL with cutoff T and validates them on its own.
- **B. Feature store in Unity Catalog** (Databricks Feature Engineering): versioned variables and point-in-time queries.
- **C. Automatic generation** (Featuretools/tsfresh) and filtering by importance, without an LLM.
- **Combinations:** A+B is the most complete; C serves as a baseline to measure whether the agent contributes anything.

## 2. How to measure that a variable helps
PR-AUC delta on the test cut against the model without that variable, with bootstrap (as in the PF: IC95 of the difference).
A variable that does not improve out of sample is discarded.

## 3. Mandatory guards
- Leakage: every variable declares its window and can only use `fecha < T`; it is checked by running with T shifted.
- Traceability: each variable stores who proposed it, its SQL, the run and the data version.
- Cost: cap on model calls per run.

## 4. Starting pending items
- ~~Dataset and ML problem~~ → defined in `docs/problem.md` (Fannie Mae panel, 12-month delinquency). Threshold closed (2 installments, by the requester); **the horizon still needs confirming** and the baseline (Gini 0.72 ≈ AUC 0.86).
- ~~Panel load and catalog~~ → done on Oct 22: `pffeat` created (`infra/01_catalogo.sql`), panel in `bronze.panel_raw` (11,377,904 rows, 267,361 loans, 202001–202512, partitioned by `mes`), validated with 4 blocking rules at 0 failures. Job `pf_feat_pipeline` (parameterizable load). **Not yet tested** with another file or with `rename_json`.
- Choose the agent's model and where it runs (Foundry, Databricks Model Serving or external API).
