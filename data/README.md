# Data

**No loan-level data is committed to this repository.**

| Path | What it is | In the repo |
|---|---|---|
| `data/externas/` | Public monthly series used by the macro / refi / burnout families: Freddie Mac PMMS mortgage rate, state unemployment (BLS via FRED), state house-price index (FHFA). Rebuild with `python3 ingestion/series_externas.py --descargar --construir`. | yes (1.3 MB) |
| loan-level panel | Fannie Mae Single-Family Loan Performance, Jan 2020 – Dec 2025: 11,377,904 rows, 267,361 loans, 44 columns (one row per loan-month). Real, public, pseudonymised data. | **no** |

## Getting the panel

1. Register and accept the terms at Fannie Mae Data Dynamics ("Single-Family Loan Performance Data").
2. Download the acquisition and performance files and build the loan-month panel.
3. The column contract the pipeline expects is in [`contracts/panel_es.json`](../contracts/panel_es.json).
   Column names are Spanish: the work used a prepared, translated panel with some columns already
   derived (for example `cuotas_atrasadas`, `ltv`, `dti`). `ingestion/load_panel.py` accepts
   `rename_json` to map other column names onto the contract.

The panel file (about 110 MB as parquet) is not redistributed here: it is a derivative prepared by a
third party, and it exceeds GitHub's 100 MB per-file limit.

## Reproducibility, stated plainly

- The tests of the leakage guard and of the cutoff-T audit (`tests/`) run locally with no panel and no cloud account.
- Reproducing the Gini figures requires the panel and an Azure Databricks workspace (the pipeline is Databricks SQL + XGBoost).
- Raw run results are in `evidencias/`, so the reported figures can be audited without re-running anything.
