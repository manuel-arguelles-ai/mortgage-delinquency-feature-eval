<div align="center">

# Mortgage Delinquency: Leakage-Safe Evaluation of Automated Feature Engineering

**Does automated feature engineering really improve a credit-risk model, or does it only look like it does?**
A measurement-first study on 11.4 M loan-months of Fannie Mae data, with every run, every negative result and every audit published.

[![CI](https://github.com/manuel-arguelles-ai/mortgage-delinquency-feature-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/manuel-arguelles-ai/mortgage-delinquency-feature-eval/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/model-XGBoost-EB5B25)
![Databricks](https://img.shields.io/badge/runs%20on-Azure%20Databricks-FF3621?logo=databricks&logoColor=white)

[Results](#results) · [What is different here](#what-is-different-here) · [Evidence](#evidence) · [Run the checks](#run-the-checks-no-data-no-cloud) · [Limitations](#limitations) · [Docs](docs/README.md)

</div>

---

## Results

Test year 2024, performing loans only, label `ever` (2+ missed payments in any of the next 12 months), 5 paired seeds.

| | Gini |
|---|---|
| Original baseline (30 % of loans, depth 5, positives reweighted ×90) | 0.694 |
| **Final configuration** | **0.724** |
| 95 % CI across seeds | 0.722 – 0.726 |
| 95 % CI, bootstrap over loans | 0.702 – 0.746 |
| Target set by the requester | 0.72 |

The target is met **on average, not with certainty**: the loan-level bootstrap interval includes values below 0.72.

### Where the +0.030 came from

![Paired change in test Gini by component](docs/img/gini-decomposition.png)

| Change | Δ Gini (test, paired) | Verdict |
|---|---|---|
| Re-tuning the model (depth 3, no class weighting, 100 % of loans) | **+0.027** | most of the gain: the baseline was over-fitted |
| Excluding 2020 from training (forbearance period) | +0.003 (p = 0.027) | real, small |
| `ltv` feature family | +0.0001 (p = 0.95) | passed validation (+0.0058), **not confirmed on test** |
| `refi`, `macro`, `burnout` families | −0.014 to −0.017 | hurt: they use rate or unemployment *levels*, which shift between regimes |

> **The honest reading.** Almost all of the improvement came from fixing an over-fitted baseline. The new
> features added close to nothing, and three families made the model worse. The contribution of this
> repository is the **measurement machinery** that makes that statement trustworthy, and a guard that
> keeps an automated feature generator from fooling itself.

## What is different here

Most AutoFE write-ups report the best number. This one reports what the number is worth.

| Practice | What was done | Where |
|---|---|---|
| **Noise floor first** | A/A test with a placebo feature, 10 seeds. σ of the paired difference 0.0039; minimum detectable effect with 5 seeds 0.0049. Sampling of loans (σ 0.0101) dominates model seed (σ 0.0023). | [`docs/en/measurement.md`](docs/en/measurement.md) |
| **Paired comparisons** | Every comparison reuses the same seeds in both arms; the *difference* is averaged, not the levels. | [`docs/methodology.md`](docs/methodology.md) |
| **Leakage guard, tested by mutation** | Seeds known leaks and checks they are caught: 9/9 (the first version caught 3/7). Rejects `LEAD`/`FOLLOWING`, future-looking columns, non-temporal orderings. | [`guarda.py`](guarda.py), [`tests/test_guarda.py`](tests/test_guarda.py) |
| **Shifted cutoff-T audit** | Recomputes each feature with data truncated at T and demands the same past values. Validated by mutation; the first version missed quarterly-index leaks and was fixed. | [`agent/corte_t.py`](agent/corte_t.py), [`tests/`](tests) |
| **As-of public series** | Mortgage rate (+1 month), state unemployment (+2), house prices (+3 after quarter end): each only after its real publication lag. | [`docs/en/external-series.md`](docs/en/external-series.md) |
| **Multiple-testing control** | Holm correction across candidate families; loan-level bootstrap on the final number. | [`docs/en/final-result.md`](docs/en/final-result.md) |
| **A spent-holdout budget** | At most 3 queries to the test year, every one logged. | [`docs/holdout_log.jsonl`](docs/holdout_log.jsonl) |
| **Candidate cards** | Each evaluated feature has a JSON card (hypothesis, config, result, verdict, evidence); schema-validated, 100 % coverage. | [`agent/`](agent) |
| **Label audit** | `ever` vs `point` horizon, 38 % right-censoring (no effect), forbearance. | [`docs/en/label-audit.md`](docs/en/label-audit.md) |
| **Everything is recorded** | 168 training runs in [`evidencias/`](evidencias): a controlled sequence of hypotheses, negative results included, not a blind sweep. | |

## Evidence

### The measurement bench

With ~0.5 % positives among performing loans, two near-identical runs can differ by chance, so the instrument was built before any idea was tested.

- **Paired seeds.** Both arms of a comparison use the same seeds; the *difference* is averaged, not the levels.
- **A/A with a placebo.** Same configuration plus a pure-noise feature: observed difference −0.0009 ± 0.0012 (σ of the paired difference 0.0039).
- **Minimum detectable effect.** 2.8 · σ / √n = 0.0049 with 5 seeds. Smaller effects cannot be told from noise.
- **Noise source.** Sampling of loans dominates (σ 0.010), not the model seed (σ 0.002).
- **Holm correction** when several families are tested together, and a **bootstrap over loans** on the final number (95 % CI 0.702 – 0.746).
- **Test-year budget.** 3 queries since the specification was frozen, all logged in [`docs/holdout_log.jsonl`](docs/holdout_log.jsonl).

### Candidate feature families

Public series enter with their real publication lag (mortgage rate +1 month, unemployment +2, house prices +3 after quarter end).
Only one family passed validation, and it did not survive the test year.

| Family | Idea | Δ Gini (validation) | Holm-adjusted p | Decision |
|---|---|---|---|---|
| `ltv` | LTV updated with state house prices | +0.0058 | 0.024 | accepted on validation; **no effect on test (+0.0001)** |
| `refi` | Refinancing incentive (loan rate − market rate) | −0.0139 | 0.024 | hurts |
| `macro` | State unemployment and its changes | −0.0146 | 0.011 | hurts |
| `burnout` | History of refinancing opportunities | −0.0168 | 0.012 | hurts |
| `ltv_mas` (batch 2) | Extension of `ltv` | −0.0010 vs `ltv` | 1.0 | no evidence |
| `macro_rel` (batch 2) | Macro relative to the national mean of the month | −0.0005 | 1.0 | no evidence |

**Why the macro-type families fail:** in training (2020–21) mortgage rates sit near 3 %, in the test year at 5–7 %. The trees never saw that range, so this is a regime shift. The relative version, designed to correct it, did not help either.

### Anti-leakage

- **Static guard** ([`guarda.py`](guarda.py)): rejects `LEAD`/`FOLLOWING`, forbidden future-looking columns (the `malo_peor_mes_*` family and `meses_seguimiento`), windows without temporal order and non-temporal orderings. It catches **9 of 9** seeded leaks and lets 4 of 4 legitimate features through. The first version caught only 3 of 7.
- **Shifted cutoff-T audit** ([`agent/corte_t.py`](agent/corte_t.py)): recomputes each feature on data truncated at a month T and requires identical past values. It is validated by mutation: a leak is injected and the test must fail. The first version had low power (a quarterly price index leaking at a quarter-end T went unseen) and was fixed.

### Label audit

- **Censoring:** 38 % of loans end before the panel does; treating terminal delinquents as bad changes Gini by +0.0004 ± 0.0018, immaterial.
- **Forbearance 2020:** training without 2020 raises Gini by +0.0285 on a development split and +0.003 on test.
- **Horizon:** `point` (exact month 12) gives 0.690 and `ever` (any month of 12) gives 0.662 on validation. They are different questions; `ever` is used.

### The 168 training runs

| Group | Trainings |
|---|---|
| Model rounds 1, 2, 3 (24 + 21 + 21) | 66 |
| Feature families (batches 1 and 2) | 35 |
| A/A noise test (10 seeds) | 20 |
| Final test and fixed sample | 20 |
| Censoring, forbearance, `point` vs `ever`, others | 27 |
| **Total** | **168** |

Counts are configurations × seeds per round; failed or stopped runs are not included. Exact numbers: [`evidencias/rondas_resumen.csv`](evidencias/rondas_resumen.csv).

Most of the lift happens in rounds 1–2, when the model is re-tuned. Later rounds measure noise and test ideas, and most ideas did not help.

![Gini evolution, validation](docs/img/gini-evolution-validation.png)
![Gini on test and development sets](docs/img/gini-test-and-dev.png)

*The two charts above are generated by [`tools/grafico_evolucion.py`](tools/grafico_evolucion.py) and have Spanish labels.*

## How it works

```mermaid
flowchart LR
    P[(Loan-month panel<br/>11.4 M rows)] --> L[load_panel]
    X[(Public as-of series<br/>PMMS · BLS/FRED · FHFA)] --> F
    L --> B[build_label<br/>ever: ≥2 missed in t+1..t+12]
    L --> F[build_features<br/>42 base + candidate families]
    G{{guarda.py<br/>leak guard}} -. rejects .-> F
    C{{corte T<br/>shifted-cutoff audit}} -. audits .-> F
    B --> T[train<br/>XGBoost · temporal split]
    F --> T
    T --> M[(model_metrics<br/>Gini · AUC · PR-AUC)]
    M --> E[paired evaluation<br/>A/A floor · Holm · bootstrap]
    E --> K[candidate cards<br/>+ holdout log]
```

The pipeline is a Databricks Asset Bundle: `load_panel` → `build_label` ∥ `build_features` → `train`.
Everything is driven by [`config/defaults.json`](config/defaults.json); a run overrides it with a partial JSON, so changing a decision never means editing code.

## Run the checks (no data, no cloud)

The guards and audits are tested by mutation and run anywhere:

```bash
git clone https://github.com/manuel-arguelles-ai/mortgage-delinquency-feature-eval
cd mortgage-delinquency-feature-eval
make install   # creates .venv with duckdb, pandas, pyarrow, scipy, jsonschema
make test      # leak guard 9/9 · cutoff-T audit 4/4 · as-of series · candidate cards · 31 acceptance criteria
```

## Run the pipeline (needs the panel and Azure Databricks)

Set `host`, `root_path` and the warehouse id in [`databricks.yml`](databricks.yml), then:

```bash
databricks bundle run pf_feat_pipeline -p <profile> --params overrides='{"label": {"mode": "ever"}}'
```

| Change | `overrides` |
|---|---|
| Label threshold / horizon | `{"label": {"threshold": 3, "horizon": 6}}` |
| Train / test years | `{"split": {"train_end": "202312", "test_start": "202401"}}` |
| Add a feature | `{"features": {"extra": [{"name": "x", "sql": "saldo / nullif(monto_desembolsado,0)"}]}}` |
| Train on a subset (test stays complete) | `{"split": {"train_filter": "cuotas_atrasadas = 0"}}` |
| Enable a feature family | `{"features": {"familias": {"ltv": {"activa": true}}}}` (refi, macro, ltv, burnout, ltv_mas, macro_rel) |
| Hyperparameters | `{"model": {"params": {"max_depth": 7}}}` |

Results land in `gold.model_metrics` and `gold.feature_importance`. The data is described in [`data/README.md`](data/README.md).

## Limitations

Read these first; they bound every claim above.

- One test year (2024) and 5 seeds; the interval across 5 seeds is wide.
- External series use the latest published vintage, not real-time vintages (revisions cannot be rebuilt).
- The requester confirmed the horizon verbally ("next 12 months"). Their code and variable list were not seen, so the comparison with their 0.72 is by declared definition, not verified.
- Model changes were chosen on validation (a different era and base rate) and confirmed on test.
- Production cost and stability beyond 2024 were not evaluated.
- The feature-generating agent is a documented design with a bounded cost budget and cards; it does not run unattended.
- **Loan-level data is not included.** Reproducing the Gini needs the panel and an Azure Databricks workspace. Raw run results in [`evidencias/`](evidencias) let you audit the reported numbers without re-running anything.

## Repository layout

```
agent/        candidate evaluation, cards + schema, cutoff-T audit, cost limits
config/       defaults.json: single source of pipeline parameters
contracts/    expected panel columns
data/         public as-of series (loan-level data is not committed)
docs/         methodology, results, measurement, label audit, spec, literature review
evidencias/   raw run results behind every reported figure
features/     label and feature builders (Databricks SQL)
ingestion/    panel loader, public as-of series
ml/           XGBoost training; AUC, Gini, PR-AUC
tests/        mutation tests of the leak guard and the cutoff-T audit
tools/        result assembly, acceptance criteria, charts
```

All documentation is available in English under [`docs/en/`](docs/en); the Spanish originals (the working language of the project) stay in [`docs/`](docs) because the report generators write them. See the [documentation index](docs/README.md).

## Citation

See [`CITATION.cff`](CITATION.cff). Contributions: [`CONTRIBUTING.md`](CONTRIBUTING.md).

## License

MIT for the code ([`LICENSE`](LICENSE)). The loan-level data belongs to its publisher and is governed by their terms.
