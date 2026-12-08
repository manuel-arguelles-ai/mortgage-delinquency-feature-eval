# External series (F3 phase families)

Downloaded on **2026-10-23** with `python3 ingestion/series_externas.py --descargar --construir --cargar`. The final tables (one row per key and month, with the latest data available in that month) are in `data/externas/` and in `pffeat.bronze.ext_*`.

| Table | Source | What it contains | **Publication** rule (the value of month t uses only what has already been published) |
|---|---|---|---|
| `ext_tasa_mercado` | Freddie Mac, Primary Mortgage Market Survey (`PMMS_history.csv`, 30-year fixed rate, monthly average of the weekly values) | `tasa_mercado`, `tasa_mercado_prom12m` | data for month m available from m+1 |
| `ext_desempleo_estado` | U.S. Bureau of Labor Statistics (BLS), seasonally adjusted state unemployment rate, via FRED (series `<ESTADO>UR`) | `desempleo`, 6- and 12-month change | data for month m available from m+2 |
| `ext_precios_estado` | FHFA, quarterly House Price Index by state, "all-transactions" (`hpi_master.csv`) | `indice_precios`, `precios_cambio_12m` | the quarter ending in m available from m+3 |

**License and terms:** these are public data from U.S. agencies (Freddie Mac, BLS, FHFA); here they are used for internal work, with attribution, and are not redistributed. I did not review the terms text of each site; before publishing the data outside this project they must be read.

## Known limits
- **Versions:** the latest version of each series is used, not the one known at each date (state unemployment is revised every year; the HPI is revised). The revisions cannot be reconstructed. Risk: small optimistic bias. The lag rule mitigates most of it, not all.
- **October 2025:** BLS did not publish unemployment for that month (the survey was not collected); the series carries forward the last available data point.
- **Disbursement date:** the updated LTV uses the price level of the disbursement date as it was available on that date (with the same lag), so as not to use later information.
- **Little national macro variation:** the panel runs from 2020 to 2025; the market rate is the same for all loans in a month, so it discriminates between months, not between loans.

## Tests
- `tests/test_corte_t.py` validates by mutation the shifted cutoff T test.
- `agent/auditar_variables.py --familias ...` rebuilds each series using only data available up to T and requires that the values with month <= T do not change (result in `pffeat.gold.auditoria_corte_t`).
