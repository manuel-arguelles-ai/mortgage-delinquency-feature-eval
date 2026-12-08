# Documentation index

English is the reference language. The Spanish originals stay next to them because the scripts in `tools/` regenerate them.

| English | Spanish original | What it covers |
|---|---|---|
| [methodology.md](methodology.md) | n/a | How the evaluation is designed: noise floor, pairing, leak guards, families, decomposition |
| [results.md](results.md) | n/a | Final numbers, decomposition, candidate families, audits, limits |
| [en/final-result.md](en/final-result.md) | [resultado_final.md](resultado_final.md) | Full generated report |
| [en/measurement.md](en/measurement.md) | [medicion.md](medicion.md) | A/A placebo, minimum detectable effect, variance sources |
| [en/label-audit.md](en/label-audit.md) | [auditoria_etiqueta.md](auditoria_etiqueta.md) | `ever` vs `point`, censoring, forbearance |
| [en/external-series.md](en/external-series.md) | [series_externas.md](series_externas.md) | Public as-of series and publication lags |
| [en/recency.md](en/recency.md) | [recencia.md](recencia.md) | Training-recency and test-length round |
| [en/problem.md](en/problem.md) | [problema.md](problema.md) | Problem, data and label definition |
| [en/spec.md](en/spec.md) | [spec.md](spec.md) | Specification and 36 acceptance criteria (`python3 tools/criterios.py estado`) |
| [en/decisions.md](en/decisions.md) | [decisions.md](decisions.md) | Design decisions |
| [en/plan.md](en/plan.md) | [plan.md](plan.md) | Plan |
| [en/feature-agents-research.md](en/feature-agents-research.md) | [investigacion-feature-agents.md](investigacion-feature-agents.md) | Literature review on AutoFE and feature-engineering agents |
| [holdout_log.jsonl](holdout_log.jsonl) | | Every query to the test year |

`docs/spec.md` and `docs/criterios.json` are generated from each other by `tools/criterios.py`; `en/spec.md` is a static translation and is not regenerated.
