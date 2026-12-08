# Measure before generating: the state of the art in automated feature engineering and what to do about mortgage delinquency

Report date: 2026-10-23. All web sources were consulted by researchers A–I on 2026-10-23, unless another date is indicated. Conventions: **Evidence** is what a cited source says; **Own proposal** or **Inference** is the report author's reasoning, not a published result; **[NOT VERIFIED]** marks what could not be confirmed in a primary source. Where a note A–H contradicts a verification I1–I3, the verification prevails (see Appendix A).

---

## 1. Executive summary and recommendation for our case

**Short answer.** It is not worth investing in AutoFE as a way to reach a Gini of 0.72 (mass generation of transformations with OpenFE, CAAFE, LLM-FE or similar). It is worth investing first in the measurement and memory harness, and afterwards in candidates with new information, not in more transformations of the same columns.

1. **The starting problem is one of measurement, not of generation.** The effect of the 13 manual variables (+0.004 Gini) is 4 times smaller than the seed noise (±0.016). With 5 seeds, the minimum detectable effect is about 0.020 Gini if the paired difference has the same standard deviation as the baseline (own calculation, table 1.1). An agent that "measures with paired seeds" is only useful if one first measures how much noise the paired difference has.
2. **The gap to the target is large.** Going from 0.694 to 0.72 is +0.026 Gini (≈ +0.013 AUC), about 6.5 times what the 13 manual variables gave (own calculation, Gini = 2·AUC − 1).
3. **The AutoFE evidence does not cover our scale.** No published LLM-FE method was evaluated with a temporal split, ~2% imbalance or tens of millions of rows; all use random splits ([LLM-FE v3](https://arxiv.org/html/2503.14434), 2026-10-23; repo audit H). OpenFE only ran on datasets of up to ~36,000 rows and failed on 22 of 51 in the TabPrep benchmark ([TabPrep](https://arxiv.org/html/2606.02384), 2026-10-23). Nor is there an independent replication against a tuned GBDT ([LATTEArena](https://arxiv.org/abs/2606.09004) would be the candidate to read in full; only the abstract was read).
4. **What to attack first (proposed order):** (a) calibrate the noise with an A/A test (baseline model against baseline model with a placebo variable) to obtain σ_d and the minimum detectable effect; (b) audit the label, validation and XGBoost tuning (horizon, censoring by prepayment, effect of the 2020-2021 moratoria, columns such as `meses_seguimiento`); (c) test a few families of variables with new information and support in the mortgage literature (LTV updated with regional HPI, lagged state unemployment, refinancing incentive, burnout); (d) only then let the LLM propose variants within those families.
5. **Power (own calculation):** to detect +0.004 with α = 0.05 and 80% power, ≈ 126 paired replicates are needed if σ_d = 0.016, ≈ 251 if the replicates are not paired (σ_d = 0.0226), and only ≈ 8 if the pairing is almost perfect (σ_d = 0.004). With Bonferroni correction for 300 candidates the figures are multiplied by ≈ 2.7. That is why testing families (few hypotheses) and a two-stage scheme is proposed.
6. **Guard and memory.** The current guard (rejecting `lead()`/`FOLLOWING`) is syntactic; what is missing is declaring data availability and an executable test with a shifted cutoff T, which no reviewed tool packages. The knowledge base is backed by code, web and game agents (DS-Agent, AWM, Voyager), not by SQL delinquency variables: it has to be measured with an A/B.
7. **Kaggle:** the Terms (22-Jun-2025) prohibit scraping/copying at scale and do not set "Apache 2.0 by default"; index only rephrased ideas with URL and license.

### 1.1 Power calculation and number of replicates (own calculation, not from a source)

Normal approximation formula: n ≈ (z₁₋α/2 + z_power)² · (σ_d/δ)², with δ = 0.004 Gini, power 80% (z = 0.842) and σ = 0.016 interpreted as the standard deviation of the Gini per seed (assumption to be confirmed; if ±0.016 were a range or an interval, σ would be smaller and the figures would go down). The standard deviation of the paired difference is σ_d = σ·√(2(1 − ρ)), where ρ is the correlation between the Gini with and without the variable as the seed varies. Student's t requires somewhat more replicates than the normal when n is small.

| ρ (pairing) | σ_d | n, one test (α = 0.05) | n, Bonferroni m = 10 | n, Bonferroni m = 300 | Minimum effect with 5 seeds |
|---|---|---|---|---|---|
| 0 (no pairing) | 0.0226 | ≈ 251 | ≈ 426 | ≈ 679 | ≈ 0.028 |
| 0.50 | 0.016 | ≈ 126 | ≈ 213 | ≈ 340 | ≈ 0.020 |
| 0.75 | 0.0113 | ≈ 63 | ≈ 107 | ≈ 170 | ≈ 0.014 |
| 0.875 | 0.008 | ≈ 31 | ≈ 53 | ≈ 85 | ≈ 0.010 |
| 0.969 | 0.004 | ≈ 8 | ≈ 13 | ≈ 21 | ≈ 0.005 |

Reading: with 5 seeds, +0.004 is only resolved if the pairing is almost perfect (ρ ≈ 0.97). Note D calculated 126 replicates with σ_d = 0.016 (which matches the ρ = 0.50 row) and estimated the Bonferroni factor at ≈ 2.5 with z ≈ 3.6; recalculated with α/2m for m = 300 the critical value is z = 3.76 and the factor is ≈ 2.7 (Appendix B).

**Important inference.** A noise of ±0.016 Gini per seed is large for XGBoost with millions of rows and fixed data. If across the 5 seeds the allocation of loans also changes (split, subsampling), most of the ±0.016 is data variance, not training variance. In that case, fixing the temporal split and varying only the training seed would give a much smaller σ_d, but the conclusion would be conditional on that test set, and a bootstrap by loan has to be added to quantify the uncertainty of the test set. Seeds measure only algorithmic randomness, not variability due to data ([D, synthesis note; scikit-learn](https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html), 2026-10-23).

---

## 2. Comparative table of methods and agents

Sources for license, activity and stars: repo audit H (GitHub API and clones, 2026-10-23), corrected by I1 and I2 where applicable. "NV" = [NOT VERIFIED]. Performance figures are the authors' unless otherwise indicated.

### 2.1 Agents and methods with LLMs

| Method | Approach | How it avoids leakage | Cost | Scale (pandas/Spark) | License and activity (H/I1) | Evidence | Source |
|---|---|---|---|---|---|---|---|
| **CAAFE** (NeurIPS 2023) | The LLM writes feature code from the dataset description; the feature is kept if it improves on validation | No temporal mechanism; CV with `RepeatedKFold` seed 0 and random split (H) | README: ≈ USD 0.50 (GPT-4) / 0.05 (GPT-3.5) for 1,000 rows, 10 columns, 10 iterations (historical figure); 4 min 43 s per dataset, ~90% spent generating code; 7.4% of features defective | pandas; no Spark. Failed on Bank (45,000 rows) and Ethereum (254,973) in the TabPFN configuration | Apache 2.0 (file; the API returns `NOASSERTION`); canonical repo `noahho/CAAFE`, 203 stars, last commit 2024-12-20; PyPI 0.1.6 (2023-06-17) | Mean AUC 0.798 to 0.822 **with TabPFN as the classifier** (11/14 improve); LR 0.754 to RF 0.782 in the same table; with GPT-3.5 only 6/14. No tuned GBDT | [arXiv 2305.03403](https://arxiv.org/pdf/2305.03403); [repo](https://github.com/noahho/CAAFE); [PyPI](https://pypi.org/pypi/caafe/json); [FeRG-LLM](https://arxiv.org/pdf/2503.23371) |
| **FeatLLM** (ICML 2024) | The LLM proposes per-class rules; they are converted to binary features and a linear model uses them; bagging | None; random 80/20 split | 30 queries in training, 0 at inference; no USD | pandas; designed for few-shot (4-16 examples); parsing errors up to 40% on Credit-g | **No license** (404), 47 stars, last commit 2024-05-02 | Mean AUC 77.86/79.31/80.70 (4/8/16 examples) against TabLLM 70.26/72.76/76.22 | [arXiv](https://arxiv.org/html/2404.09491v2); [repo](https://github.com/Sungwon-Han/FeatLLM) |
| **LLM-FE** (TMLR, with ICLR 2026 listing) | FunSearch-style evolutionary search: the LLM proposes transformation programs; 3 "islands"; the best enter as examples in the next prompt | None explicit; random 5-fold CV, seed 42 in the notebook (H) | 20 LLM samples per method; no USD (only a qualitative Pareto chart) | pandas; no Spark; small datasets (19 classification, 10 regression) | **MIT**, 93 stars, last commit 2026-05-10 | v3: mean rank 1.42 in classification (OpenFE 3.63; CAAFE 3.47) and 1.10 in regression; **includes Wilcoxon** with 25 pairs per dataset; XGBoost 0.820 to 0.840 with GPT-3.5, ±0.020-0.022 (order of the noise between splits); adult 0.874 against 0.873 | [arXiv v3](https://arxiv.org/html/2503.14434); [repo](https://github.com/nikhilsab/LLMFE) |
| **MLE-STAR** (Google, NeurIPS 2025) | Web search for models and refinement of one code block at a time, chosen by ablation; leakage checker, debugging and data-usage checker | **Preprocessing leakage** checker (train/test), not temporal. Without it, on spaceship-titanic validation rose from 0.8188 to 0.8677 and the test fell from 0.8033 to 0.7343 | Costs (Appendix F) NV; 24 h per task according to the paper | Small-to-medium Kaggle size | The authors' repo (`jaehyun513/MLE-STAR`) has **only output examples**, no agent code or license, 17 stars, commit 2025-08-26. The reimplementation `WalkingDevFlag/MLE-STAR-Open` says MIT in the README but has no license file (`NOASSERTION`) | 63.6% medal rate (36.4% gold) on MLE-bench Lite with Gemini-2.5-Pro; 43.9% with Flash against AIDE 25.8% | [arXiv v3](https://arxiv.org/html/2506.15692); [authors' repo](https://github.com/jaehyun513/MLE-STAR); [MLE-STAR-Open](https://github.com/WalkingDevFlag/MLE-STAR-Open) |
| **AIDE** (Weco AI) | Tree search over scripts with draft/debug/improve operators; FE is not a module of its own | No generic guarantee; the examples use random splits (H) | Weco-Kaggle with GPT-4 Turbo: most under USD 1.50, maximum ≈ 2.50 | Python; Spark NV | **MIT**, 1,591 stars, commit 2026-10-16, release v0.2.2 (2025-11-05). The *journal* stores nodes, code, output and metric and is summarized in the prompt | With o1-preview it reaches 16.9% medals on MLE-bench (the best configuration published in the MLE-bench paper) | [arXiv](https://arxiv.org/abs/2502.13138); [repo](https://github.com/WecoAI/aideml) |
| **AutoKaggle** | 5 agents (reader, planner, developer, reviewer, summarizer), 6 phases, library of validated functions | Not verified; examples with random `StratifiedKFold` (H) | NV | Python; tabular Kaggle | Apache 2.0, 321 stars, commit 2024-12-04 | 0.85 valid submissions and 0.82 comprehensive score across 8 competitions | [arXiv](https://arxiv.org/abs/2410.20424); [repo](https://github.com/multimodal-art-projection/AutoKaggle) |
| **DS-Agent** (ICML 2024) | Case-based reasoning with a bank of Kaggle cases | Not verified | USD 1.60 per run in development and 0.13 in deployment (GPT-4) | Python | **No license** (although the code is public); 245 stars, commit 2024-12-03 | 100% success in development with GPT-4 (execution success, not metric improvement); +36% first-attempt success rate in deployment with other LLMs | [arXiv](https://arxiv.org/abs/2402.17453); [repo](https://github.com/guosyjlu/DS-Agent) |
| **Data Interpreter / MetaGPT** | Hierarchical task graph; not FE-specific | No temporal contract (H) | Depends on the provider | Python | MIT, 70,974 stars, commit 2026-01-21 | InfiAgent-DABench 75.9% to 94.9% | [arXiv](https://arxiv.org/pdf/2402.18679); [repo](https://github.com/FoundationAgents/MetaGPT) |
| **MARVIS-Agent** (credit risk) | Risk modeling agent with bounded, auditable memory, development/validation/out-of-time samples, KS/AUC/PSI | Declares an out-of-time partition (`modeling_split.py`), no as-of detail (H) | NV | Python + DuckDB SQL; Spark NV | MIT, 390 stars, commit 2026-10-12. Only the README and some modules were reviewed | No verified performance figures | [repo](https://github.com/eddyzzl/marvis-risk-agent) |
| **LLM-FE method 2025-2026** (REFeat, MALMAS, EFE, TOPOFE, SymboLLM-FE) | Evolutionary, multi-agent or symbolic-regression variants | They do not discuss leakage in the abstract | NV | NV | Repos not verified except MALMAS (`fxdong24/MALMAS`) | Only abstracts were read, no figures; **do not use as a magnitude** | [REFeat](https://arxiv.org/abs/2506.20357); [MALMAS](https://arxiv.org/abs/2604.20261); [EFE](https://arxiv.org/abs/2607.01548); [TOPOFE](https://arxiv.org/abs/2607.23286); [SymboLLM-FE](https://arxiv.org/abs/2608.28408) |
| **LLM framework with temporal leakage control** (MDPI *AI* 2026) | Classifies variables into antecedents, consequents and historical aggregates | Its own leakage control mechanism | NV | Tesla stock and soccer (small datasets) | NV | Authors and figures NV (unreadable PDF); the only direct finding on LLM FE and temporal leakage, weak | [DOI 10.3390/ai7070245](https://doi.org/10.3390/ai7070245) |

### 2.2 Classic libraries, platforms and foundation models

| Method | Approach | How it avoids leakage | Cost | Scale | License and activity | Evidence | Source |
|---|---|---|---|---|---|---|---|
| **OpenFE** (ICML 2023) | Generation with 23 operators, "feature boosting" for the incremental contribution and two-stage pruning | No temporal guarantee; random 80/20 holdout if the user does not pass indices (H) | Median training overhead ≈ 19x | pandas. **Failed on 22 of 51 datasets and only ran up to ~36,000 rows and 94 variables** (TabPrep); not tested at 11.4M | MIT; commit 2024-05-27; 896 stars; PyPI 0.0.12 of 2023-05-25 with empty license (the live code and the package are out of sync) | Beats 99.3% and 99.6% of teams in two Kaggle competitions (IEEE-CIS in the README); no gain on OCTree (26.44 against base 25.87) | [arXiv](https://arxiv.org/abs/2211.12507); [repo](https://github.com/IIIS-Li-Group/OpenFE); [PyPI](https://pypi.org/pypi/openfe/json); [TabPrep](https://arxiv.org/html/2606.02384) |
| **Featuretools (DFS)** | Stacks aggregation and transformation primitives over relational tables | **Per-row `cutoff_time`** (accepts a DataFrame of cutoffs) and `time_index`; `training_window`; v1.25.0 removed `Correlation`/`AutoCorrelation` due to leakage risk | No LLM | **pandas only since v1.31.0 (2024-05-14)**: support for EntitySets from Dask/PySpark was removed | BSD-3; last release v1.31.0; last commit on `main` 2024-11-13 (the 2026-09-11 push is from other branches); 7,688 stars | MIT thesis: 3 competitions, in 2 it beat most and in 1 it reached 94% of the best [NV, the text was not read] | [Handling time](https://featuretools.alteryx.com/en/stable/getting_started/handling_time.html); [releases](https://github.com/alteryx/featuretools/releases); [PyPI](https://pypi.org/pypi/featuretools/json) |
| **tsfresh** | Hundreds of statistics per series; `roll_time_series` creates one window per point | Positive rolling only uses values up to the window's timestamp; negative rolling uses later values | No LLM | Dask and PySpark bindings (`spark_feature_extraction_on_chunk`); minimal Spark documentation; with 11.4M rows there would be ~11.4M windows (inference) | MIT; v0.21.2 (2026-05-31); 9,479 stars | No improvement figure over GBDT | [Large data](https://tsfresh.readthedocs.io/en/latest/text/large_data.html); [Forecasting](https://tsfresh.readthedocs.io/en/latest/text/forecasting.html); [releases](https://github.com/blue-yonder/tsfresh/releases) |
| **AutoFeat** | Generates nonlinear transformations and selects a subset for linear models | No cutoff; train and test must be split by hand | Overhead ≈ 180x | pandas; failed on 33 of 51 datasets, up to ~22,000 rows | MIT; PyPI 2.1.3 (2024-07-04); README: "intended for research purposes" | Workshop paper (ECML PKDD 2019) | [repo](https://github.com/cod3licious/autofeat); [arXiv 1901.07329](https://arxiv.org/abs/1901.07329) |
| **Feature-engine** | scikit-learn-style transformers, includes lags and windows (`shift`, rolling) | The user must split by time | No LLM | pandas | BSD-3; PyPI 1.9.4 (2026-02-27); GitHub release 2026-07-21 | n/a | [PyPI](https://pypi.org/pypi/feature-engine/json) |
| **AutoGluon-Tabular** | Preprocessing generator (types, dates, text); does not create aggregates or interactions | `validation_structure` by group or time; `temporal_forward_only` | n/a | A single machine; `use_bag_holdout="auto"` with ≥ 1M rows | Apache 2.0; 1.6.3 (2026-09-18) | Useful as an ensemble/model, not as a panel feature generator | [FE](https://auto.gluon.ai/stable/tutorials/tabular/tabular-feature-engineering.html); [fit](https://auto.gluon.ai/stable/api/autogluon.tabular.TabularPredictor.fit.html) |
| **H2O Driverless AI** | Evolutionary FE: lags, aggregates, target encoding, WoE | Gap between training and test, horizon, and columns not available at prediction time | Commercial | NV | Commercial product; license NV | No public evidence of improvement over GBDT | [FE](https://docs.h2o.ai/driverless-ai/1-10-lts/docs/userguide/feature-engineering.html); [series](https://docs.h2o.ai/driverless-ai/1-10-lts/docs/userguide/time-series.html) |
| **Databricks AutoML** | Trains several models (includes XGBoost and LightGBM) with basic preparation | Allows choosing a time column to split chronologically; "non-exhaustive" quality warnings | n/a | Since Runtime 18.0 ML it is no longer built in | `databricks-automl-runtime` 0.2.21 (2024-02-21) | No documented generation of lags/windows | [docs](https://docs.databricks.com/aws/en/machine-learning/automl/) |
| **TabPrep** (preprint, 2026-06-01) | Feature expansion baseline for several model families | IID tasks only | ≈ 6x training time (LightGBM) | pandas; **not on PyPI**; installation from source with TabArena and AutoGluon | Apache 2.0; 24 stars; commit 2026-06-07 | Beats the best previous TabArena model on 24/51 datasets (19 if TabPFN-2.6 and TabICLv2 are included); some datasets show no benefit; only a preprint | [arXiv](https://arxiv.org/abs/2606.02384); [repo](https://github.com/atschalz/tabprep) |
| **TabPFN / TabICL** | Tabular foundation models | n/a | TabPFN-2.5/2.6/3/3.5 weights under a non-commercial license | Up to 1M rows (TabPFN-3.5); TabICL scales to ~500K with CPU/disk offloading | TabPFN code Apache 2.0; TabICL BSD-3 | Out of range with 11.4M rows without subsampling | [TabPFN](https://github.com/PriorLabs/TabPFN); [TabICL](https://github.com/soda-inria/tabicl) |
| **Databricks Feature Engineering (UC)** | Feature tables with `timeseries_columns` and `FeatureLookup(timestamp_lookup_key)`; Feature Views with declarative windows | Point-in-time join; rolling window [T−d, T) with exclusive end; `delay` and `SourceLateness.settling_delay` | Materialization with serverless Lakeflow pipelines, billed "at cost" | Native Spark | **Feature tables: GA. Feature Views: Public Preview** since `databricks-feature-engineering` 0.16.0 (requires DBR 17.0 ML+ or serverless) | Official documentation; no evidence that it reduces the leakage rate compared with versioned SQL with a guard | [time-series](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/feature-store/time-series); [Feature Views API](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/feature-store/feature-views-api-reference); [release notes](https://docs.databricks.com/aws/en/release-notes/feature-store/databricks-feature-store) |
| **Feast** | Open source store with point-in-time joins | `event_timestamp <= entity timestamp`; TTL; optional `created_timestamp` | No LLM | Spark and Dask offline stores | Apache 2.0; v0.67.0 (2026-10-13); 7,343 stars | Tests point-in-time retrieval, not the validity of earlier transformations | [docs](https://docs.feast.dev/getting-started/concepts/point-in-time-joins); [repo](https://github.com/feast-dev/feast) |

**Overall reading.** The pattern common to LLM methods is "generate code, score on validation, keep if it improves", with few candidates, random validation and weak baselines. LLMs also tend to produce features that are too simple (sums of two columns) and rarely grouped aggregations, according to the study by Küken, Purucker and Hutter with 4 LLMs and 27 datasets ([arXiv 2410.17787](https://arxiv.org/abs/2410.17787), only the abstract was read). For a loan-month panel, the gain lies in temporal aggregations per loan; that is exactly what that bias avoids. On usability, a study of 53 AutoFE methods found that in general they are hard to use, undocumented and without an active community, and that none allows setting time and memory limits ([arXiv 2508.13932](https://arxiv.org/abs/2508.13932)).

---

## 3. What to adopt now, what to try later and what to discard

### 3.1 Adopt now

1. **A/A test and paired measurement protocol.** Reason: without knowing σ_d it is not known whether the system can see +0.004. The scikit-learn example shows how a naive paired t-test over resamples gave t = 2.611 and p = 0.005 when the Nadeau-Bengio corrected one gave t = 0.750 and p = 0.227 ([scikit-learn](https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html), 2026-10-23). **Own proposal:** report the delta per seed with a fixed split, plus a bootstrap by loan (95% CI of the difference, which `decisions.md` §2 already provides for), and treat variables under the minimum detectable effect as "inconclusive", not "rejected".
2. **Extended static guard and shifted-cutoff-T test.** Reason: the current guard covers the syntactic; nobody covers availability. Featuretools and Databricks model that idea (`cutoff_time`/`time_index`, `timeseries_columns`, `settling_delay`) ([Featuretools](https://featuretools.alteryx.com/en/stable/getting_started/handling_time.html); [Databricks](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/feature-store/feature-views-api-reference)). The MLE-STAR example without the checker (validation 0.8677, test 0.7343) illustrates the risk of an agent optimizing a metric and gaining leakage ([arXiv](https://arxiv.org/html/2506.15692)).
3. **Multiple-comparison control by stages.** Reason: the maximum of ~300 noisy deltas with σ = 0.016 will be positive and large by chance (winner's curse, inference from D). Holm or Benjamini-Hochberg for batches; LORD/SAFFRON for the continuous stream ([Javanmard and Montanari](https://arxiv.org/abs/1502.06197); [SAFFRON](https://arxiv.org/abs/1802.09098)).
4. **Untouched holdout with a budget.** Reason: reusing the same holdout for adaptive decisions overfits it ([Dwork et al., Thresholdout](https://arxiv.org/abs/1506.02629); [Ladder](https://arxiv.org/abs/1502.04585)).
5. **Knowledge card and failure log from day 1** (section 4). Reason: it is cheap and it is the deliverable that grows with each test.
6. **Candidates with new information, few and by family.** Reason: the mortgage literature suggests that the gain comes from information the GBDT cannot reconstruct from static columns (updated LTV, regional macro, refinancing incentive, burnout), not from combining the same columns. Details and caveats in 3.4.
7. **Tuning and ensembling of the XGBoost before AutoFE.** Reason: TabArena and McElfresh et al. show that validation, ensembling and tuning weigh as much as or more than the model family ([TabArena](https://arxiv.org/abs/2506.16791); [McElfresh](https://arxiv.org/abs/2305.02997)). It is not known how much the current XGBoost was tuned [NOT VERIFIED].

### 3.2 Try later

- **LLM-FE architecture as a pattern (not its code as is).** Reason: it is the closest to what is wanted (proposal, validation, selection with evolutionary memory in islands) and has an MIT license, but its splits are random and it works in pandas with small datasets. Adapting it requires adding a leakage guard and paired seeds.
- **MLE-STAR pattern: refinement of one block at a time by ablation and leakage checker as an agent.** Reason: it fits "measuring marginal contribution" and a guard; the authors' repo is not adoptable (only examples, no license), so the pattern is reimplemented.
- **OpenFE over a subsample of complete loans**, only as a candidate generator. Reason: MIT and useful operators, but the evidence reaches ~36,000 rows, the default holdout is random (it would mix months of the same loan across folds) and whether it exports expressions as SQL is [NOT VERIFIED]. It is mandatory to pass our own indices by loan and by time.
- **Featuretools DFS and tsfresh over a sample**, as baseline C of `decisions.md` and to discover which aggregates matter, afterwards rewriting the winners as SQL with windows. Reason: Featuretools has the best documented temporal control (per-row `cutoff_time`) but only pandas; tsfresh has PySpark bindings with minimal documentation and its cost would be enormous at full scale (inference).
- **Auxiliary prepayment/hazard model (DeepHit, survival forests) as a source of a variable.** Reason: Blumenstock et al. (2022) report better accuracy than Cox and Fine-Gray on US mortgages, but only the indexed abstract was read (full text behind a paywall) ([RePEc](https://ideas.repec.org/a/taf/tjorxx/v73y2022i1p26-38.html)). A loan that prepays leaves the risk set, and that affects the label (inference).
- **Feature table in Unity Catalog with `timeseries_columns`** to register the accepted variables. Reason: it gives as-of join, lineage and governance on the GA path; an online store is not needed. Moderate marginal value for a batch team (note E). Verify empirically the inclusivity of the boundary ("latest value before" versus "not later than" are ambiguous in the documentation) ([MS Learn](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/feature-store/time-series)).
- **Read LATTEArena in full.** Reason: 15 methods, 24 configurations and more than 4,000 public records with 17 cost-effectiveness findings; it is the candidate for independent replication, but only the abstract was read ([arXiv 2606.09004](https://arxiv.org/abs/2606.09004)).

### 3.3 Discard (for now)

- **CAAFE and FeatLLM as tools.** CAAFE: random validation, gain measured over TabPFN, failed with 45,000 and 255,000 rows (TabPFN limit, not necessarily CAAFE's with XGBoost). FeatLLM: designed for few-shot, no license.
- **DS-Agent and the MLE-STAR-Open reimplementation as dependencies.** No license file; permission cannot be inferred.
- **AutoFeat.** Designed for linear models, overhead ≈ 180x, stagnant on PyPI.
- **Featuretools with Dask/Spark as a path to scale.** Support was removed in v1.31.0 even though the README still advertises it.
- **Databricks AutoML as a feature generator** (it does not generate lags or windows and is not built in since Runtime 18.0 ML), **H2O Driverless AI** (commercial, output in MOJO and not in SQL, [NOT VERIFIED]), **TabPFN/TabICL** (row limits and non-commercial weights) and **Feast/Hopsworks** (infrastructure outside UC with no clear gain for batch training with one team).
- **Importance rankings (MDI, permutation, SHAP) as an acceptance criterion.** Importance is model-dependent and gets diluted among correlated variables; MDI favors high-cardinality variables ([scikit-learn](https://scikit-learn.org/stable/modules/permutation_importance.html); [Strobl et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC1796903/)). They are useful for diagnosis, not for deciding.
- **Scraping Kaggle notebooks** (section 5).

### 3.4 What the mortgage literature says about the candidates

**Evidence.** The reference work (Sirignano, Sadhwani and Giesecke, more than 120 million mortgages, 1995-2014) found that state unemployment has the greatest explanatory power among the variables, above FICO and LTV, and included counts of 30- and 60-day delinquencies in the last 12 months and "burnout" ([arXiv 1607.02470](https://arxiv.org/abs/1607.02470); current version v2, March 2018). By contrast, recent studies with Freddie/Fannie report small or design-dependent macro gains:

- A semi-structured multistate model (Freddie Mac, 2016-2019 cohorts, out-of-time test) says that adding macro gives "limited incremental benefit"; the MultiAUC figures 0.741 to 0.753 measure the neural component against a GAM without macro, not the effect of the macro ([arXiv 2603.26309v1](https://arxiv.org/html/2603.26309v1)).
- A monotone recurrent model (October 2026 preprint, not peer reviewed) finds that macro as an input column worsens the result, but that **conditioning the model on macro** gives +0.006 to +0.013 AUC on Freddie (confirmed and internally preregistered) and +0.015 to +0.021 on Fannie (exploratory estimate, three of five seeds post hoc), with the title "…the Necessity of Macro Conditioning" under regime change. It also warns that the 2020-2021 labels are distorted by moratoria (forbearance) ([arXiv 2610.08869](https://arxiv.org/abs/2610.08869), corrected by I2).
- The spatio-temporal part of LaGaBoost added only +0.0056 AUC over the spatial one on Freddie 1999-2022 ([arXiv 2410.02846v3](https://arxiv.org/html/2410.02846v3)). That paper does not measure the contribution of macro.
- With explicit leakage control on Fannie Mae 2023-2024, XGBoost obtains AUROC ≈ 0.811-0.814 and logistic regression ≈ 0.716-0.724; the most important variables in AutoGluon are months since origination, FICO, current UPB and original UPB ([arXiv 2602.00120v1](https://arxiv.org/html/2602.00120v1)). The label in that study is different (≥ 1 in DLQ_STATUS), so it is not comparable with ours.

**Own proposal.** Converting the +0.006 to +0.021 AUC to Gini (×2) gives +0.012 to +0.042 Gini, the same order as the gap of +0.026 to be covered; that is why a family of "lagged regional macro + LTV updated with HPI" is the first reasonable bet. With caveats: it is a preprint, the Fannie result is exploratory, and our panel (2020-2025) has little national macro variation and moratoria at the start (the positive rate per snapshot falls from 2.15% in 2020 to 0.55% in 2024, according to `problem.md`). National macro is constant across loans in the same month, so it only discriminates between months or regions (inference from note C). It is also worth asking which LTV was tested: LTV with the original value is not equivalent to Fannie Mae's mark-to-market, which uses an internal valuation model ([Fannie Mae 10-Q Q1 2024](https://www.sec.gov/Archives/edgar/data/310522/000031052224000239/fnm-20240331.htm)). Whether LaGaBoost's LTV is "not updated by HPI" could not be checked against the paper's text [NOT VERIFIED].

**Concrete case for the guard.** `problem.md` indicates that `meses_seguimiento` marks the censoring of each loan. **Inference:** any variable that depends on how many rows the loan has (counts or maxima of month over the whole loan partition, with no upper window bound) reveals whether the loan ends earlier due to prepayment or delinquency. It must enter as an explicit rule of the guard.

---

## 4. Proposed design: knowledge card and propose → validate → measure → record cycle

Everything in this section is an **own proposal**, except where a source is cited. It does not change the current pipeline: the variables still enter through `features.extra`.

### 4.1 Knowledge card

There is no standard for a "variable experiment card"; the analogs (Model Cards: intended use, evaluation, other information; Datasheets: motivation, composition, recommended uses; NeurIPS reproducibility checklist) contribute the pattern of fixed sections ([Model Cards](https://arxiv.org/abs/1810.03993); [Datasheets](https://arxiv.org/abs/1803.09010); [Pineau et al.](https://jmlr.org/papers/v22/20-303.html)). What departs furthest from them and adds the most value is the failure reason field and the state of the leakage guard. The schema should be validated with the first 30-50 tests (note F).

Minimum fields: identity and state; hypothesis and family; implementation (SQL, canonical hash, sources, window, date convention, nulls); guard result (static, shifted cutoff, univariate alarm); measurement (baseline, split, seeds, delta with CI, p-value, allocated alpha, FDR rule, number of previous tests); verdict with reason code; reproducibility (MLflow run_id, commit, data version); provenance (source, URL, license, type of use); relations (related cards, redundancies).

Illustrative example. The values marked `<to be measured>` are placeholders, **not real results**; the SQL is a format example.

```yaml
id: feat-000123
schema_version: 1
estado: measured            # proposed | guard_ok | measured | accepted | rejected | inconclusive | obsolete
creada_utc: 2026-10-24T14:02:00Z
proponente: {tipo: agent, modelo: <model>, run_id_propuesta: <run_id>}

hipotesis:
  enunciado: "Months of arrears accumulated in the previous 6 months predict 12-month delinquency"
  mecanismo: "persistence of payment deterioration (burnout / partial cure)"
  familia: arrears_dynamics
  fuente_idea: {tipo: literature, url: "https://arxiv.org/abs/1607.02470",
                licencia: "n/a (idea reworded)", uso: reworded_idea}

implementacion:
  sql: |
    SUM(cuotas_atrasadas) OVER (PARTITION BY id_prestamo ORDER BY mes
        ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING)
  sql_hash_canonico: <hash of the normalized AST>
  tablas_fuente: [pffeat.bronze.panel_raw]
  ventana: {inicio: -6, fin: -1, unidad: mes}
  convencion_fecha: "month t is excluded; only months < t"
  nulos: "NULL for the first months of the loan"

guarda_fuga:
  estatica:        {version_reglas: v1, resultado: ok, reglas_disparadas: []}
  corte_desplazado:{T_a: <mes>, T_b: <mes>, filas_comparadas: <n>, max_abs_dif: 0.0, resultado: ok}
  alarma_univariante: {auc_univariante: <to be measured>, umbral: <fixed before measuring>, resultado: ok}

medicion:
  baseline_id: base-2026-10-v1       # the delta is CONDITIONAL on this baseline
  datos_version: <Delta version of panel_raw>
  split: {tipo: temporal_por_prestamo, purga_meses: 12, holdout_final_tocado: false}
  semillas: [0, 1, 2, 3, 4]          # paired with the baseline; see n required by the MDE
  delta_gini:   {media: <to be measured>, ic95_bootstrap_prestamo: [<lo>, <hi>]}
  delta_pr_auc: {media: <to be measured>, ic95_bootstrap_prestamo: [<lo>, <hi>]}
  mde_gini: <minimum detectable effect with measured n and σ_d>
  prueba: {p_valor: <to be measured>, alfa_asignado: <from the FDR rule>, regla: saffron_o_lord}
  costo: {tokens_llm: <n>, usd_llm: <x>, entrenamientos: <n>}

veredicto:
  resultado: inconclusive              # accepted | rejected | inconclusive
  codigos_razon: []                  # no_signal | redundant_with | unstable_over_time | leakage | cost | below_mde
  redundante_con: []
  explicacion: "<short text>"

reproducibilidad:
  mlflow_run_ids: [<run_id>]
  git_commit: <sha>
  versiones: {runtime: <dbr>, xgboost: <v>, sql_warehouse: <id>}

relaciones: {refuta: [], se_apoya_en: [], insight_semantico: []}
```

Minimal card for a static rejection (no numbers, because there was no measurement):

```yaml
id: feat-000124
estado: rechazada
implementacion: {sql: "LEAD(cuotas_atrasadas, 3) OVER (PARTITION BY id_prestamo ORDER BY mes)"}
guarda_fuga: {estatica: {resultado: rechazada, reglas_disparadas: [lead_o_following]}}
veredicto: {resultado: rechazada, codigos_razon: [fuga]}
```

**Three types of memory** (episodic/semantic/procedural taxonomy from the agent-memory surveys, [arXiv 2603.07670](https://arxiv.org/pdf/2603.07670)): the cards are episodic memory; the *insights* periodically distilled in the style of ExpeL ([arXiv 2308.10144](https://arxiv.org/abs/2308.10144)) are semantic memory; the validated SQL templates in the style of Voyager/AutoKaggle are procedural memory ([Voyager](https://arxiv.org/abs/2305.16291); [AutoKaggle](https://arxiv.org/abs/2410.20424)). The evidence that memory helps comes from DS-Agent (+36% in deployment), AWM (+24.6% and +51.1% relative) and Voyager (3.3x more unique items); none is about tabular SQL variables ([DS-Agent](https://arxiv.org/abs/2402.17453); [AWM](https://arxiv.org/abs/2409.07429)). Nor is there evidence that storing failures contributes more than storing successes. Both are hypotheses to be measured with an A/B of the agent with and without KB under the same test budget. Two own rules: a card's delta is conditional on `baseline_id` (if the base set changes, the card becomes `obsolete` until re-measured); and the "inconclusive" state (below the MDE) must be distinguished from "rejected".

### 4.2 Propose → validate → measure → record cycle

0. **Preregister.** Before measuring, write the card with hypothesis, family, decision rule and MDE. It reduces later analytic freedom.
1. **Propose.** The LLM receives the schema, dictionary, KB summary (query by family and columns) and a token cap. It must return SQL, window and date convention declared. Limit the space: families with support (3.4), not 300 free candidates.
2. **Validate (without training).**
   a. *Static guard:* parse the SQL with a parser (for example sqlglot, not evaluated in this research) and reject `LEAD`/`FOLLOWING`, window frames that include month t or later, aggregates over the whole loan partition without an upper window bound (including `COUNT(*)`/`MAX(mes)` and `meses_seguimiento`), use of `malo_peor_mes_3 … 12` or of the label, and joins without an as-of key. No tool found does static leakage analysis over SQL; the existing ones cover scikit-learn/Keras/PyTorch notebooks or are univariate (DataRobot ACE, Deepchecks PPS) ([ACM 10.1145/3808199](https://doi.org/10.1145/3808199); [Deepchecks](https://arxiv.org/pdf/2203.08491)). That no equivalent SQL tool exists is [NOT VERIFIED].
   b. *Shifted cutoff T test (executable):* compute the variable over the full data and over the data truncated at T for several T; the values on rows with month ≤ T must match exactly. It is the executable equivalent of point-in-time correction. I did not find a tool that packages it.
   c. *Univariate alarm:* a high univariate AUC (such as DataRobot's ACE or Deepchecks' PPS) and a large gap between CV and temporal test are practical leakage signals ([DataRobot](https://docs.datarobot.com/en/data/analyze-data/quality-check.html)).
   d. *Redundancy:* hash of the normalized AST and correlation cluster against the accepted variables; do not measure duplicates.
3. **Measure in two stages.**
   - *Screening:* subsample of complete loans (never loose rows, to avoid mixing months of the same loan across folds), temporal folds with 12-month purge (the label looks 12 months ahead, so training rows whose label window crosses the cutoff leak information; the purge/embargo idea comes from López de Prado, secondary source: [Wikipedia](https://en.wikipedia.org/wiki/Purged_cross-validation)) and few seeds. Only what exceeds a lax threshold moves on to confirmation.
   - *Confirmation:* full data, seeds paired with the baseline (the base model is computed once per seed and reused; each candidate costs n trainings, not 2n), n according to the σ_d measured in the A/A test, Gini and PR-AUC delta, 95% CI by bootstrap by loan and a p-value with corrected variance or by paired permutation (Dietterich 1998 reports unacceptable type I error in the naive paired t-test over resamples; only read via a secondary abstract: [Dietterich 1998](https://web.engr.oregonstate.edu/~tgd/publications/dietterich-approximate-statistical-tests-nc1998.pdf)).
   - *Placebo variables:* add columns permuted within each month to empirically estimate the null distribution of the deltas (idea of Boruta's "shadow" variables: [Kursa and Rudnicki](https://www.jstatsoft.org/article/view/v036i11)).
   - *Group by family:* testing a family (for example "delinquency windows") as a single hypothesis reduces multiplicity and usually increases the effect to be detected.
4. **Control multiplicity.** Holm or BH per batch; LORD/LOND/SAFFRON for the continuous stream, with the "alpha wealth" recorded in a transactional table. LOND/LORD control FDR and mFDR online; Foster and Stine's alpha-investing controls only mFDR; there is a LOND adjustment for arbitrary dependence ([arXiv 1502.06197](https://arxiv.org/abs/1502.06197), v2 of 4-Mar-2015). Since the tests share a baseline, dependence is likely (inference from D). The target FDR level has no backing in the sources: an initial 10% would be an own choice to be decided with Manu.
5. **Untouched holdout.** The last chronological labelable stretch stays out of the agent's reach; it is consulted only when closing a version of the variable set, never per candidate, and each query is logged. Alternatives: a Thresholdout/Ladder-type mechanism for the decision holdout, or a later walk-forward stretch as confirmation ([Dwork et al. 1506.02629](https://arxiv.org/abs/1506.02629), which corrects the original citation of 1411.2664; [Blum and Hardt](https://arxiv.org/abs/1502.04585)). Validation must be external to the agent's loop.
6. **Always record.** Each test, whether success or failure, generates a card, an MLflow run and an entry in the alpha table. Every N tests, distill semantic *insights*.
7. **Re-evaluate.** Accepted variables are re-measured when the baseline changes or as time advances; a PSI between the training period and 2025 mitigates the drift risk from the 2022-2023 rates (practice not verified in a primary source).

**Cost cap.** Set per run: maximum LLM tokens and USD, maximum candidates per round, maximum trainings and a stopping rule after K rounds without acceptance (own heuristic). Order-of-magnitude references for LLM cost, all historical and from other contexts: DS-Agent USD 1.60 per run, AIDE under USD 1.50 in Weco-Kaggle, CAAFE ≈ USD 0.50 per small run. **Inference:** the dominant cost here is not the LLM but the XGBoost trainings over 11.4M rows (n seeds per candidate); the cap must count trainings. No numeric USD/DBU rate was found for the compute (note E).

**What is stored where.**

| Destination | Content | Reason |
|---|---|---|
| **MLflow (runs)** | Parameters: `card_id`, `sql_hash`, `baseline_id`, seed, split, data version. Metrics: Gini and PR-AUC per seed (with `step`), delta, MDE. Tags: family, verdict, `proponente`. Artifacts: SQL, shifted-cutoff test report, charts | Parameters and tags are text key-value pairs, metrics support history by `step` and artifacts are files; the tag is used to search and link runs (secondary source: [MLflow 2.21.3 tracking](https://mlflow.org/docs/2.21.3/tracking/tracking-api)) |
| **Delta table in UC `kb_tarjetas`** | One row per card (fields from 4.1), with `run_id` pointing to MLflow | SQL querying, lineage and permissions in Unity Catalog; it is what the agent queries when proposing |
| **Delta table `kb_pruebas_alfa`** | One row per test: p-value, allocated alpha, remaining wealth, order | The state of the online FDR must be transactional and auditable (proposal) |
| **Delta table `kb_insights`** | Distilled rules with supporting cards and review date | Semantic memory |
| **Delta table `kb_holdout_log`** | Each holdout query: who, when, for which set | Holdout budget |
| **UC feature table** (optional) | Accepted variables, key (loan, TIMESERIES month) | As-of joins, lineage; no online store |

KB retrieval: start with SQL filters by family, columns and verdict; hybrid search (BM25 + vectors + RRF with k = 60, reranker) is a proposal with no backing in a primary source for code and can be deferred until there are hundreds of cards (note F).

---

## 5. Kaggle repos and datasets to index first

**Criterion (own proposal).** Index *reworded ideas* in cards, with license and URL per source, and mark everything as "not tested locally" until it is re-measured with a temporal split. If what is reused is the idea of the feature and not the code, the license risk and the leakage risk are reduced (note F).

### 5.1 Repos and papers (high to medium priority)

| Priority | Source | What it contributes | Risk |
|---|---|---|---|
| 1 | Mortgage papers with a close label or design: [2410.02846](https://arxiv.org/html/2410.02846v3), [2603.26309](https://arxiv.org/html/2603.26309v1), [2610.08869](https://arxiv.org/abs/2610.08869), [2602.00120](https://arxiv.org/html/2602.00120v1), [1607.02470](https://arxiv.org/abs/1607.02470) | Domain candidates (regional macro, HPI, burnout, seller/servicer/state WoE, window aggregates) | Different labels (≥ 90 days, ≥ 1 installment) and samples from other eras; the preprint 2610.08869 is not peer reviewed; 2501.00034 ("feature redundancy paradox") mixes Fannie and Freddie in the text and does not state how it avoided leakage; do not use as evidence |
| 2 | [`nikhilsab/LLMFE`](https://github.com/nikhilsab/LLMFE) (MIT) | Specification templates, evolutionary loop, format of saved functions | Random splits; no temporal guard |
| 3 | [`WecoAI/aideml`](https://github.com/WecoAI/aideml) (MIT) | Design of the *journal* (nodes, code, metrics) and its summary in the prompt | No temporal guarantee |
| 4 | [`openai/mle-bench`](https://github.com/openai/mle-bench) (MIT code) | Protocol: at least 3 seeds, mean ± standard error | The data of each competition has separate terms; the leaderboard does not accept new submissions while they redesign comparability (note H, 2026-04-24) |
| 5 | [Featuretools: *handling time*](https://featuretools.alteryx.com/en/stable/getting_started/handling_time.html) (BSD-3) and [Databricks: *Feature Views API*](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/feature-store/feature-views-api-reference) | Cutoff semantics, window [T−d, T), `delay` and `settling_delay` for designing `available_at` | Documentation, not leakage code |
| 6 | [`eddyzzl/marvis-risk-agent`](https://github.com/eddyzzl/marvis-risk-agent) (MIT) | Auditable memory and out-of-time split in a risk agent | Only the README and a few modules reviewed; quality not evaluated |
| 7 | [OpenFE](https://github.com/IIIS-Li-Group/OpenFE) (MIT) and [tsfresh](https://github.com/blue-yonder/tsfresh) (MIT) | Catalog of operators and of time-series statistics | No temporal guarantee; see 3.2 |

### 5.2 Kaggle and public datasets

| Source | Value | Risk and notes |
|---|---|---|
| **Home Credit Default Risk**, with the notes by [NoxMoon](https://github.com/NoxMoon/home-credit-default-risk) and [deepsense.ai](https://deepsense.ai/?p=18964) | Per-customer aggregations over historical tables; deepsense built more than 10,000 features by hand; an improvement of ≈ 0.003 in local CV was the main step toward a gold medal | The authors warn that without customer-grouped folds the generated features give an unrealistic CV improvement (leakage through grouping). Non-temporal data; second-hand account |
| **Amex Default Prediction**, with the [NVIDIA article](https://developer.nvidia.com/blog/predicting-credit-defaults-using-time-series-models-with-recursive-neural-networks-and-xgboost/) | Delinquency prediction with monthly statements (the closest case to a panel of monthly states) | The winner's thread could not be read (title only); what is known about the winner comes from KDNuggets and a Reddit comment [NOT VERIFIED] |
| **IEEE-CIS Fraud Detection** | It is the 99.3% competition of OpenFE | Fraud domain, not delinquency |
| **Meta Kaggle**, **KGTorrent** ([arXiv 2103.10558](https://arxiv.org/abs/2103.10558v1), Zenodo v1.0.0, Feb-2021) and **DistilKaggle** (MSR 2024) | Corpus of notebooks and metadata | Contents of Meta Kaggle and the license of each corpus [NOT VERIFIED]; read each license before using them |
| **Fannie Mae / Freddie Mac** (public data, 108-field format since October 2020) | It is our domain | Exact field definitions not read |

### 5.3 Kaggle terms and leakage in notebooks

**Finding from I3 (Kaggle Terms of Use, in force since 2025-06-22, [kaggle.com/terms](https://www.kaggle.com/terms), read with a browser on 2026-10-23).** Section 9 says that, for a "Public User Submission", the author grants Kaggle a royalty-free, perpetual, irrevocable, worldwide license, and grants the other users of the Services a license to access and use it "as permitted by the functionality of the Services". That is, third-party rights are limited to what the platform's functionality allows (viewing and copying or forking within Kaggle), not a general open license. **They do not establish "Apache 2.0 by default"** (the term "Apache" does not appear); that claim remains [NOT VERIFIED]. The prohibited conduct includes crawling or scraping pages, data or content of the Services and copying or storing a significant portion of the Content, which discourages scraping notebooks at scale. No specific clause on training AI models was found (search for "train", "AI model", "generative"), but that does not prove that none exists in the rules of each competition. Alternatives: the official API or the cited derived corpora, with their own license. Legal review for commercial use: pending, not resolved here.

**Leakage in public notebooks.** A static study of about 281,000 notebooks found widespread leakage in more than 100,000; the 55% figures (preprocessing) in a sample of Titanic and Housing come from slides not cross-checked against the paper ([arXiv 2209.03345](https://arxiv.org/pdf/2209.03345)). All external code enters as an unvalidated hypothesis.

---

## 6. Open questions and limits of the research

**Questions that change the plan**
1. What does ±0.016 mean? Standard deviation of the Gini across seeds with a fixed split or with a variable split? It defines σ_d and all the n in table 1.1.
2. What were the 13 manual features? If they were already delinquency-lag dynamics, the next jump must come from another source of information (inference of G).
3. How well tuned and ensembled is the XGBoost? Without this the gap cannot be attributed to features.
4. What are the current horizon and baseline? `problem.md` records "Gini 0.72 ≈ AUC 0.86" as the baseline and a t+12 horizon (0.83% positives), with "some month of the next 12" (1.93%) as an alternative; this query describes a baseline of 0.694 and an external target of 0.72 with ~1.9% positives. Also, if the requester meant AUC 0.70/0.72, the Gini would be 0.40/0.44. This must be confirmed before comparing with the literature.
5. How do prepayment censoring and the 2020-2021 moratoria affect the label? The literature points to labels distorted by forbearance in those years ([arXiv 2610.08869](https://arxiv.org/abs/2610.08869)).
6. How many positive *loans* are there? The count of ~217,000 from G (11.4M × 1.9%) is of rows, not of loans, and rows of the same loan are not independent; the effective sample is the number of loans.
7. Is there an information ceiling in the data? There is no published estimate of a ceiling due to label noise for mortgage delinquency. Note C indicates that an AUC ≈ 0.847 on a current-status cohort is above more conservative comparable references (≈ 0.81-0.82 on Fannie 2023-2024; ≈ 0.77 on Freddie 1999-2022), but the labels and populations are not comparable, so reaching 0.72 Gini might not be possible [NOT VERIFIED].

**What there is no evidence works**
- AutoFE or LLM-FE against a tuned GBDT on tens of millions of rows, with a temporal split and ~2% positives: no study was found, nor any independent replication of CAAFE or LLM-FE.
- Diminishing returns of FE above 1M rows: no published evidence.
- That a feature store reduces the leakage rate compared with versioned SQL with a guard: an engineering argument, not an empirical result.
- That the KB improves the agent on SQL features: a hypothesis to measure.
- That regional macro contributes in 2020-2025: indirect and mixed.

**Sources that could not be read or verified** (method limits): *Science* article on the reusable holdout (HTTP 403), Nadeau-Bengio 2003, Bouckaert-Frank, DeLong, Demšar and the original Dietterich (abstract only); the CAAFE PDF for some data (later verified in I1); MLE-STAR costs (Appendix F), AutoKaggle and DS-Agent; leakage handling in AutoKaggle and DS-Agent; Kvamme et al. 2018 beyond the abstract; Sirignano's AUC tables; Blumenstock et al. (paywall); Reflexion, Voyager, ExpeL and AutoKaggle (figures not cross-checked by I3); the Amex winner's thread; the 2025-2026 results of REFeat, EFE, TOPOFE and SymboLLM-FE (abstracts only); SIGMA's figure on OpenFE (1,556 features, F1 +0.2%); 156,000 characters of the TabPrep HTML; the detail of the USD 30,000M threshold of SR 26-2; the license of the TabPFN weights and the status of Streaming Feature Views. The negative findings about Spark/Databricks in CAAFE, OpenFE, LLM-FE and AutoGluon are text searches, not proofs of absence.

---

## Conclusion

The research changes the question: it is not "which AutoFE to use" but "how to know whether something improved". With a manual effect of +0.004 and noise of ±0.016, the AutoFE literature offers no transferable support, because it was evaluated on small datasets, with random splits and without temporal leakage; what is transferable are the patterns (evolutionary loop with memory, per-block ablation, leakage checker) and the statistical tools (corrected variance, online FDR, reusable holdout). The highest expected-value bet is a harness that makes tests cheap and credible, fed with a few hypotheses of new information; if after exhausting those families the delta remains below the minimum detectable effect, the system itself will have produced the evidence to say that 0.72 requires another data source or a different definition of the problem.

The greatest risk is believing the agent: a system that optimizes a noisy metric with hundreds of candidates will find "improvements" that are chance or leakage. The separation between whoever proposes (the LLM) and whoever decides (guard, paired measurement, FDR, holdout out of its reach) is the design decision that matters most, and none of the tools reviewed comes with it solved for panel data in Spark.

---

## Appendix A. Corrections applied after verification (I1, I2, I3)

| # | Original note | Correction applied | Verification |
|---|---|---|---|
| 1 | G: the base model of CAAFE was logistic regression | The jump from 0.798 to 0.822 is with **TabPFN** as the classifier; LR and RF give 0.754 and 0.782 in the table (the text of the current paper says 0.749 and 0.783: minor internal inconsistency) | I1 #1 |
| 2 | A: CAAFE repo = fork `anirudhdagar/caafe` | Canonical repo `noahho/CAAFE` (the abstract links `automl/CAAFE`, which redirects); the fork has 0 stars | I1 #4 |
| 3 | A: LLM-FE mean rank 1.47 (classification), 1.00 (regression), "accepted at ICLR 2026"; H: no significance tests | v3: **1.42** and **1.10**; the venue is **TMLR** (with a listing in ICLR 2026); it **does include Wilcoxon** one-tailed (25 pairs per dataset); the splits are still random | I1 #5 |
| 4 | A: OpenFE "the only one proven for large tabular" | It only ran up to ~36,000 rows and failed on 22 of 51 datasets; it is not proven at 11.4M | I1 #8 |
| 5 | H: MLE-STAR without an official repo | `jaehyun513/MLE-STAR` exists, but only with output examples and no license; it is not adoptable | I1 #11 |
| 6 | H: Featuretools supports Dask for DFS | The README is residual; v1.31.0 (2024-05-14) removed Dask/PySpark; pandas only | I1 #12, I2 #2 |
| 7 | C: 2610.08869 as evidence that macro contributes little | As an input column it worsens results; as conditioning it gives +0.006 to +0.021 AUC under regime change; the title argues for its necessity. Also, LaGaBoost does not measure the macro contribution | I2 #11 |
| 8 | C: ResE-BiLSTM AUC 0.945-0.986 | Verified: up to 0.986 per cohort (aggregate 0.971 in 2009-2011); the minimum of 0.945 was not reproduced. Random split, no XGBoost | I2 #12 |
| 9 | C: SR 26-2 "most relevant for banks with assets above USD 30,000M" | Figure withdrawn because it was not found in the text of the letter; SR 26-2 (2026-04-17) replaces SR 11-7 and SR 21-8 and is interagency guidance | I2 #7 |
| 10 | C: LaGaBoost's LTV "not updated by HPI" | Could not be located in the paper: [NOT VERIFIED] | I2 #8 |
| 11 | C: Sirignano "v. July 2016" | The current version is v2 (March 2018) | I2 #11 |
| 12 | D: Thresholdout in arXiv 1411.2664 | It corresponds to arXiv 1506.02629 and to the *Science* 2015 article; 1411.2664 remains for the theoretical result | I3 #4 |
| 13 | D: LOND/LORD Feb-2015 | Current version v2 of 4-Mar-2015 | I3 #2 |
| 14 | D: scikit-learn p-values | They are right-tailed (one-tailed) and from 100 paired scores | I3 #1 |
| 15 | E: status of Feature Views open | **Public Preview** since `databricks-feature-engineering` 0.16.0; the GA path is the feature table with `timeseries_columns` | I3 #9 |
| 16 | E: rolling batch is not materialized | Exception: online-only with `Last` + `RollingWindow` + `TableTrigger` | I3 #8 |
| 17 | E: Tecton "agreed to acquire / acquired" | Official announcement of 2025-08-22 and a later Databricks reference as "acquired"; asset purchase according to Fenwick (secondary source). The integration with Feature Views remains without a source | I3 #10 |
| 18 | F: Kaggle Terms [NOT VERIFIED] | Read (section 9 and scraping clause); "Apache 2.0 by default" remains [NOT VERIFIED] | I3 #13 |
| 19 | All: table without TabPrep packaging data | It is not on PyPI; evidence from a single preprint | I1 #9 |
| 20 | This report, on D: Bonferroni factor | Recalculated: z = 3.76 and factor ≈ 2.7 (D gave 3.6 and ≈ 2.5). Our own correction, not from I | own calculation |

## Appendix B. Contradictions between sources and results that do not replicate

**Contradictions between sources (resolution)**
- *Feature-engine date:* PyPI 1.9.4 is from 2026-02-27; the GitHub release `v1.9.4` is from 2026-07-21. Both are true in their source; I1 leaves it unresolved. Use the PyPI date for availability via `pip`.
- *Featuretools activity:* the push of 2026-09-11 (B) corresponds to other branches; the last commit on `main` is from 2024-11-13 (H, I1). For real activity use the second date.
- *CAAFE on large datasets:* FeRG-LLM reports failure on Bank and Ethereum; I1 clarifies that it is a limit of the CAAFE + TabPFN configuration, not necessarily of CAAFE with XGBoost.
- *Feature redundancy paradox:* the abstract says Fannie Mae and the introduction and methodology say Freddie Mac (confirmed by I2). Also, the AUCs (0.80-0.90) do not explain how leakage was avoided.
- *Kapoor and Narayanan:* 294 papers in the published version versus 329 in the preprint; magnitude of the Wang case inconsistent between versions (0.14 to 0.015 in the working paper, 0.01 in arXiv). Muchlinski discusses the critique ([PMC10499856](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/)).
- *Underlying tension:* TabPrep claims that FE is missing in modern benchmarks and that it brings gains comparable to model innovation; TabArena and McElfresh maintain that tuning and ensembling dominate. They are not incompatible (they measure different things) but remain in tension.
- *Macro:* Sirignano sees it as dominant; recent studies see it as limited or useful only as conditioning. Possible reasons (little macro variation, macro constant within a month) are note C's own interpretation, not the authors'.
- *Text and table of AutoGluon/XGBoost in 2602.00120:* the training AUROC of XGBoost is 0.8902 in the text and 0.8847 in Table 2 (confirmed by I2).
- *Licenses:* DS-Agent has public code but no license; MLE-STAR-Open declares MIT in the README without a license file. Public code does not equal permission to use.
- *MLE-STAR leakage checker:* F said that the abstract does not mention it (true); the paper does include it (Table 5, I1 #10). It is a preprocessing checker, not a temporal one.

**Results that do not replicate, do not hold up or are doubtful**
- *LLM-FE on adult:* 0.874 against 0.873 baseline, that is, noise; the mean XGBoost gain (0.820 to 0.840) is on the order of ±0.020-0.022 across splits.
- *MLE-STAR without a leakage checker:* the validation improvement (0.8188 to 0.8677) did not carry over to the test (0.8033 to 0.7343).
- *OpenFE on OCTree:* no gain (26.44 against baseline 25.87); CAAFE-GPT-4o reduces the error from 25.87 to 25.43 (−1.7%) (confirmed by I1).
- *OpenFE on TabPrep:* it failed on 22 of 51 datasets.
- *Civil war case (Kapoor and Narayanan):* when the leakage was corrected, the complex models stopped outperforming logistic regression, except in one case.
- *SIGMA's OpenFE figures* (1,556 features, F1 +0.2%): [NOT VERIFIED] against the text.
- *Mortgage results with AUC > 0.9:* ResE-BiLSTM uses a random split and does not include XGBoost; "98% accuracy" in student repositories is useless (balanced classes or leakage). Large jumps usually come from features that reveal the current state or from leakage.
- *Independent replication:* none exists of CAAFE or LLM-FE against a tuned GBDT with an equalized budget.

---

## List of sources

All consulted on 2026-10-23 (by researchers A–I), except where indicated. The dates in parentheses are the publication date or the date of the last version cited by the notes.

**Local project documents (read-only):** `docs/problem.md` (data verified on 22-Oct-2026) and `decisions.md`.

**Agents and AutoFE with LLMs**
- CAAFE: https://arxiv.org/pdf/2305.03403 (2023); https://github.com/noahho/CAAFE; https://pypi.org/pypi/caafe/json
- FeatLLM: https://arxiv.org/html/2404.09491v2 (2024); https://github.com/Sungwon-Han/FeatLLM
- LLM-FE: https://arxiv.org/html/2503.14434 (v3, May-2026); https://arxiv.org/abs/2503.14434; https://github.com/nikhilsab/LLMFE; https://iclr.cc/virtual/2026/10018706
- FeRG-LLM: https://arxiv.org/pdf/2503.23371 (Mar-2025); OCTree: https://arxiv.org/pdf/2406.08527 (Jun-2024)
- Küken et al.: https://arxiv.org/abs/2410.17787; LATTEArena: https://arxiv.org/abs/2606.09004 (8-Jun-2026); AutoFE usability: https://arxiv.org/abs/2508.13932
- REFeat https://arxiv.org/abs/2506.20357; MALMAS https://arxiv.org/abs/2604.20261; EFE https://arxiv.org/abs/2607.01548; TOPOFE https://arxiv.org/abs/2607.23286; SymboLLM-FE https://arxiv.org/abs/2608.28408; SIGMA https://arxiv.org/pdf/2608.17948; MDPI https://doi.org/10.3390/ai7070245
- AIDE: https://arxiv.org/abs/2502.13138; https://arxiv.org/html/2502.13138v1; https://github.com/WecoAI/aideml
- MLE-bench: https://arxiv.org/abs/2410.07095; https://github.com/openai/mle-bench
- MLE-STAR: https://arxiv.org/html/2506.15692 (27-May-2025); https://github.com/jaehyun513/MLE-STAR; https://github.com/WalkingDevFlag/MLE-STAR-Open
- AutoKaggle: https://arxiv.org/abs/2410.20424; https://github.com/multimodal-art-projection/AutoKaggle
- DS-Agent: https://arxiv.org/abs/2402.17453; https://github.com/guosyjlu/DS-Agent
- Data Interpreter: https://arxiv.org/pdf/2402.18679; https://github.com/FoundationAgents/MetaGPT
- MARVIS-Agent: https://github.com/eddyzzl/marvis-risk-agent

**Classic AutoFE, platforms and foundation models**
- OpenFE: https://arxiv.org/abs/2211.12507; https://github.com/IIIS-Li-Group/OpenFE; https://pypi.org/pypi/openfe/json
- TabPrep: https://arxiv.org/abs/2606.02384; https://arxiv.org/html/2606.02384; https://github.com/atschalz/tabprep
- Featuretools: https://featuretools.alteryx.com/en/stable/getting_started/handling_time.html; https://github.com/alteryx/featuretools/releases; https://pypi.org/pypi/featuretools/json
- tsfresh: https://tsfresh.readthedocs.io/en/latest/text/large_data.html; https://tsfresh.readthedocs.io/en/latest/text/forecasting.html; https://github.com/blue-yonder/tsfresh/releases
- AutoFeat: https://github.com/cod3licious/autofeat; https://arxiv.org/abs/1901.07329
- Feature-engine: https://pypi.org/pypi/feature-engine/json
- AutoGluon: https://auto.gluon.ai/stable/tutorials/tabular/tabular-feature-engineering.html; https://auto.gluon.ai/stable/api/autogluon.tabular.TabularPredictor.fit.html
- H2O Driverless AI: https://docs.h2o.ai/driverless-ai/1-10-lts/docs/userguide/feature-engineering.html; https://docs.h2o.ai/driverless-ai/1-10-lts/docs/userguide/time-series.html
- Databricks AutoML: https://docs.databricks.com/aws/en/machine-learning/automl/
- TabPFN: https://github.com/PriorLabs/TabPFN; TabICL: https://github.com/soda-inria/tabicl
- Databricks Feature Engineering: https://learn.microsoft.com/en-us/azure/databricks/machine-learning/feature-store/time-series; https://learn.microsoft.com/en-us/azure/databricks/machine-learning/feature-store/feature-views-api-reference; https://learn.microsoft.com/en-us/azure/databricks/machine-learning/feature-store/materialized-features; https://docs.databricks.com/aws/en/release-notes/feature-store/databricks-feature-store; https://www.databricks.com/blog/tecton-joining-databricks-power-real-time-data-personalized-ai-agents (2025-08-22)
- Feast: https://docs.feast.dev/getting-started/concepts/point-in-time-joins; https://github.com/feast-dev/feast

**Tabular benchmarks**
- TabArena: https://arxiv.org/abs/2506.16791; Grinsztajn et al.: https://arxiv.org/abs/2207.08815; McElfresh et al.: https://arxiv.org/abs/2305.02997

**Mortgage delinquency, credit and regulation**
- https://arxiv.org/abs/1607.02470; https://arxiv.org/html/2410.02846v3; https://arxiv.org/html/2603.26309v1; https://arxiv.org/abs/2610.08869; https://arxiv.org/pdf/2501.00034; https://arxiv.org/html/2602.00120v1; https://arxiv.org/html/2508.00415v1
- Blumenstock et al.: https://ideas.repec.org/a/taf/tjorxx/v73y2022i1p26-38.html
- Fannie Mae 10-Q Q1 2024: https://www.sec.gov/Archives/edgar/data/310522/000031052224000239/fnm-20240331.htm
- Fed SR 26-2: https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm
- Home Credit: https://github.com/NoxMoon/home-credit-default-risk; https://deepsense.ai/?p=18964; Amex: https://developer.nvidia.com/blog/predicting-credit-defaults-using-time-series-models-with-recursive-neural-networks-and-xgboost/

**Leakage, selection and statistics**
- Kapoor and Narayanan: https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/ (2023-08-04); DataRobot: https://docs.datarobot.com/en/data/analyze-data/quality-check.html; Deepchecks: https://arxiv.org/pdf/2203.08491; static detection in notebooks: https://doi.org/10.1145/3808199; Yang et al.: https://arxiv.org/pdf/2209.03345
- scikit-learn: https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html; https://scikit-learn.org/stable/modules/permutation_importance.html
- Javanmard and Montanari: https://arxiv.org/abs/1502.06197; SAFFRON: https://arxiv.org/abs/1802.09098; statsmodels: https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html
- Dwork et al.: https://arxiv.org/abs/1506.02629 and https://arxiv.org/abs/1411.2664; Ladder: https://arxiv.org/abs/1502.04585; Cawley and Talbot: https://www.jmlr.org/papers/v11/cawley10a.html; Benavoli et al.: https://arxiv.org/abs/1606.04316; Strobl et al.: https://pmc.ncbi.nlm.nih.gov/articles/PMC1796903/; Boruta: https://www.jstatsoft.org/article/view/v036i11; Dietterich 1998: https://web.engr.oregonstate.edu/~tgd/publications/dietterich-approximate-statistical-tests-nc1998.pdf; purged validation (secondary): https://en.wikipedia.org/wiki/Purged_cross-validation

**Memory, KB and Kaggle**
- ExpeL https://arxiv.org/abs/2308.10144; Reflexion https://arxiv.org/abs/2303.11366; AWM https://arxiv.org/abs/2409.07429; Voyager https://arxiv.org/abs/2305.16291; memory survey https://arxiv.org/pdf/2603.07670
- MLflow: https://mlflow.org/docs/2.21.3/tracking/tracking-api (secondary source for the runs schema)
- Model Cards https://arxiv.org/abs/1810.03993; Datasheets https://arxiv.org/abs/1803.09010; reproducibility checklist https://jmlr.org/papers/v22/20-303.html
- Kaggle Terms: https://www.kaggle.com/terms (in force 2025-06-22); KGTorrent https://arxiv.org/abs/2103.10558v1
