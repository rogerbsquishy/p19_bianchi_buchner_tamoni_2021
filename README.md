Bond Risk Premiums with Machine Learning: A Replication of Bianchi, Büchner, and Tamoni (2021)
==============================================================================================

FINM 32800 final project, group P19 (`p19_bianchi_buchner_tamoni_2021`):
Ivy Chan, Lance Emry, Samuel Garcia Villar, and Luke Harris.

## About this project

This project replicates the out-of-sample bond excess return forecasts of
Bianchi, Büchner, and Tamoni (2021, *Review of Financial Studies*), "Bond Risk
Premiums with Machine Learning", and its corrigendum, updates them through
the latest data, and adds a credit-stress extension. The authors' code is in
`ProvidedReplicationCode/`. The replication code is in `src/`. The full
write-up is the report, `reports/bbt_report.pdf`, and the
[project site](https://rogerbsquishy.github.io/p19_bianchi_buchner_tamoni_2021/) has one page per deliverable.

## Deliverables

| # | Deliverable | Status | Site page | Report section |
|---|-------------|--------|-----------|----------------|
| 1 | Bond return and predictor panel: excess returns, yield-curve factors, macro panel, summary table, coverage figure | Done | [Data panel](https://rogerbsquishy.github.io/p19_bianchi_buchner_tamoni_2021/cb/notebooks/rogerbsquishy--p19_bianchi_buchner_tamoni_2021/01_data_panel.html) | Data and Sample Construction; Data Validation |
| 2 | Out-of-sample R² by maturity and method, against the Cochrane-Piazzesi and forward-rate-only benchmarks | Done (networks below R1/R2; see 5) | [Out-of-sample R²](https://rogerbsquishy.github.io/p19_bianchi_buchner_tamoni_2021/cb/notebooks/rogerbsquishy--p19_bianchi_buchner_tamoni_2021/02_out_of_sample_r2.html) | Out-of-Sample Predictive Performance |
| 3 | Economic value for a mean-variance investor | Done for single bonds; multivariate column diagnosed, not replicated | [Economic value](https://rogerbsquishy.github.io/p19_bianchi_buchner_tamoni_2021/cb/notebooks/rogerbsquishy--p19_bianchi_buchner_tamoni_2021/03_economic_value.html) | Economic Value of Return Predictability |
| 4 | Variable importance: which macro groups matter | Done; ranking differs, reasons given | [Variable importance](https://rogerbsquishy.github.io/p19_bianchi_buchner_tamoni_2021/cb/notebooks/rogerbsquishy--p19_bianchi_buchner_tamoni_2021/04_variable_importance.html) | Macroeconomic Variable Importance |
| 5 | Reconciliation with the corrigendum | Done | [Reconciliation](https://rogerbsquishy.github.io/p19_bianchi_buchner_tamoni_2021/cb/notebooks/rogerbsquishy--p19_bianchi_buchner_tamoni_2021/05_reconciliation.html) | Reconciliation with the Corrigendum |
| 6 | Update through the latest data, including the 2022 bond drawdown | Done (origins through 2024:12) | [Update and 2022 drawdown](https://rogerbsquishy.github.io/p19_bianchi_buchner_tamoni_2021/cb/notebooks/rogerbsquishy--p19_bianchi_buchner_tamoni_2021/06_update_through_2024.html) | Extended-Sample Analysis |
| 7 | Extension: credit stress and bond return predictability (pre-registered) | Done, both samples | [Credit-stress extension](https://rogerbsquishy.github.io/p19_bianchi_buchner_tamoni_2021/cb/notebooks/rogerbsquishy--p19_bianchi_buchner_tamoni_2021/07_credit_stress_extension.html) | Extension: Credit Stress and Bond Return Predictability |

Each page is a notebook in `src/` (`01_data_panel.ipynb.py` to
`07_credit_stress_extension.ipynb.py`) that only loads the pipeline's
outputs. Its numbers come from `src/report_numbers.py`, the same values the
report prints, so the site and the report agree.

To run everything: install [uv](https://docs.astral.sh/uv/) and run
`uv run doit` from the project root (see [Quick Start](#quick-start)).

## Replication pipeline

`uv run doit` runs everything below, in dependency order, from a clean clone:

| Step | Script | Output |
|------|--------|--------|
| Liu–Wu zero-coupon yields (used in the paper) | `src/pull_liu_wu.py` | `_data/liu_wu_yields.parquet` |
| GSW zero-coupon yields (validation, robustness) | `src/pull_fed_yield_curve.py` | `_data/fed_yield_curve.parquet` |
| FRED-MD macro panel and NBER recessions | `src/pull_fred_md.py` | `_data/fred_md_*.parquet`, `_data/usrec.parquet` |
| Forward rates, excess returns, transformed macro data | `src/build_bbt_dataset.py` | `_data/bbt_*.parquet` |
| **Data validation** (stops the pipeline on failure) | `src/validate_data.py` | `_output/validation_checks.csv/.tex`, `_output/validation_yield_reconciliation.png` |
| Data panel (summary tables, coverage figure) | `src/data_summary.py` | `_output/data_summary_*.csv/.tex`, `_output/data_coverage.png` |
| Recursive out-of-sample forecasts | `src/forecast_oos.py` (models in `src/bbt_models.py`, `src/bbt_nn.py`) | `_data/oos_forecasts*/<model>.parquet` |
| Tables 1/R1 and 2/R2 (R²OOS), Figure R1 | `src/evaluate_oos.py` | `_output/table{1,2}_r2oos*.csv/.tex`, `_output/r2oos_vs_paper*.csv`, `_output/figure_r1_sse*.png` |
| Table 5/R3 Panel A (CER), multivariate allocation diagnostics, and Table 6 (Sharpe ratios) | `src/portfolio.py` | `_output/table5_cer*.csv/.tex`, `_output/table5_all_diagnostics*.csv/.tex`, `_output/table6_sharpe*.csv/.tex` |
| Figure 5 (variable importance) | `src/variable_importance.py` | `_output/figure5_variable_importance*.png/.csv` |
| Reconciliation (original vs. corrigendum) | `src/reconciliation.py` | `_output/reconciliation_*.csv/.tex/.png` |
| The 2022 bond drawdown (extended sample, origins 2021:01–2022:11) | `src/drawdown_2022.py` | `_output/drawdown_2022*.csv/.tex/.png` |
| Interactive charts for the site | `src/charts.py` | `_output/*.html`, `_data/*_comparison.parquet` |
| Unit, replication, and doc tests | `pytest` (run by `uv run doit`, or alone with `uv run pytest`) | `_output/pytest_results.xml` |
| Deliverable notebooks (one per deliverable) | `src/0*_*.ipynb.py`, helpers in `src/notebook_helpers.py` | `_output/0*_*.{ipynb,html}` |
| Numbers quoted in the report | `src/report_numbers.py` | `_output/report_numbers.tex` |
| LaTeX report | `reports/bbt_report.tex` | `reports/bbt_report.pdf` |
| ChartBook site | `chartbook.toml`, `docs_src/` | `docs/` (published to GitHub Pages by CI) |

Run a single step by name, e.g. `uv run doit forecast_oos:ElasticNet_macro_fwd`,
or list them with `uv run doit list`. Files with a `_lookahead` suffix come from the
original paper's timing (see below).

### Cached forecasts: `doit` does not retrain the networks

Estimating every model takes many hours: 21 neural networks under two
timings, each an ensemble of `nMC` networks re-trained at every forecast
origin (348 in the paper sample, 432 in the extended sample). So the repository ships the finished out-of-sample
forecasts in `data_manual/forecasts/`, and **by default `doit` restores them
from there instead of re-estimating**. A clean `doit` therefore builds every
table and figure in a few minutes.

- `data_manual/forecasts/oos_forecasts/` holds the default (corrigendum)
  timing; `oos_forecasts_lookahead/` holds the original paper's timing;
  `oos_forecasts_ext/` holds the extended sample (`--BBT_SAMPLE=extended`, see
  "Update" below).
  `manifest.json` in each folder records the date, the sample settings, the
  data sources, and the ensemble size (`nMC`/`nAvg`) of every network.
- `realized_excess_returns.parquet` stores the realized returns the paper
  forecasts are tested on, so the replication tests need no download;
  `realized_excess_returns_ext.parquet` is the same for the extended sample.
  `uv run python src/forecast_cache.py save [--BBT_SAMPLE=extended]` refreshes them.
- The cache is only used if its sample settings (`BBT_SAMPLE_START`,
  `BBT_SAMPLE_END`, `BBT_OOS_START`, `BBT_YIELD_SOURCE`, `BBT_HYPER_FREQ`)
  match the current ones. Changing any of them re-estimates the models
  instead of reusing stale forecasts. Each sample has its own cache folder,
  so switching `BBT_SAMPLE` does not invalidate the other one.
- The evaluation steps (tables, portfolios, Figure 5, reconciliation) always
  run on the restored forecasts against realized returns from your local
  dataset.
- **To re-estimate everything** (hours), set the environment variable
  `BBT_RETRAIN=True` (or add `BBT_RETRAIN=True` to `.env`; it decides only
  whether to reuse the cache, not what is computed) and force doit to rerun
  the forecast tasks, since their outputs already exist:

  ```bash
  BBT_RETRAIN=True doit --always-execute forecast_oos
  ```

  For one model: `uv run python src/forecast_oos.py --models Ensem1L_net --BBT_RETRAIN=True`.
  The networks use `nMC=20`, `nAvg=5` (set in `src/settings.py`): 20
  networks are trained per model and the 5 with the lowest validation loss
  are averaged. The paper uses 100 and 10; see "Data and compute choices"
  below.
- **To refresh the cache** after a re-estimation, then commit
  `data_manual/forecasts/`:

  ```bash
  uv run python src/forecast_cache.py save
  ```

  ```bash
  uv run python src/forecast_cache.py save --BBT_NO_LOOKAHEAD=False
  ```

The cache keeps the averaged forecasts, each network's per-origin ensemble
validation loss (needed for the inverse-validation-loss combination), the
Figure 5 gradients, and the realized excess returns the replication tests
compare against. It drops the member-level forecasts to stay small.

**Data.**
- Yields: Liu and Wu (2021) monthly zero-coupon yields, as in the paper
  (Section 2.1) and the corrigendum. They are downloaded from the authors'
  Google Drive. If that fails, save the monthly file from
  [their page](https://sites.google.com/view/jingcynthiawu/yield-data) as
  `data_manual/LW_monthly.xlsx`. To use the GSW curve instead, set
  `BBT_YIELD_SOURCE` to `"gsw"` in `src/settings.py`.
- Macro: FRED-MD. **The FRED-MD vintage files cannot be obtained by
  script**: the St. Louis Fed's file server rejects automated downloads
  (HTTP 403). `pull_fred_md.py` therefore rebuilds the panel series by series
  from FRED, and **all reported results use this rebuilt panel**. It has 110
  usable series in 7 groups for the paper sample (109 for the extended
  sample, because `MZMSL` was discontinued in 2021) instead of the paper's
  128 in 8: the stock-market group and most orders/inventories series are not
  on FRED with full history. This affects the group-ensemble networks and
  Figure 5. We also do not substitute a copy saved by hand: `doit` must
  rebuild everything from scratch, which a hand-downloaded file breaks, and
  the 2019 vintage ends in early 2019, so it could not cover the extended
  sample through 2024 anyway. (`pull_fred_md.py` would still use a CSV saved
  as `data_manual/fred_md.csv`, but no result here does.)
- **Macro publication lag (disclaimer).** Macro data for month *t* is used at
  the forecast origin at the end of month *t*, with no delay
  (`build_dataset` in `src/build_bbt_dataset.py` aligns by month-end and
  applies no shift). In real time FRED-MD data for month *t* is published
  early in month *t+1*, and some series are revised afterwards, so our
  macroeconomic predictors can be up to one month ahead of what a forecaster
  would have had. The rebuilt panel also averages weekly and daily
  series over the full month. This is separate from the corrigendum's timing
  rule, which concerns the training targets, not the predictors. We did not
  rerun anything with lagged macro data, because that would mean retraining
  every network; the effect on the results is untested.
- Targets are 12-month excess log returns on 2-, 3-, 4-, 5-, 7-, and 10-year
  bonds; forecast origins run from 1971:08 to 2017:12 (returns realized
  through 2018:12), with out-of-sample forecasts from the 1989:01 origin.

**Models.** One model per row of Tables 1/R1 and 2/R2; `src/paper_tables.py`
maps model names to the paper's rows and stores the published numbers:
- Table 1: PCA on forward rates with 10 (the Cochrane–Piazzesi regression),
  5, and 3 components; PCA-squared (5, 3); PLS (5, 3); ridge, lasso, elastic
  net; gradient boosting, random forest, extremely randomized trees; ten
  networks (1–3 layers of 3, 5, or 7 nodes, and 5-4-3); the equal-weighted
  and inverse-validation-loss combinations of all networks.
- Table 2: the first 8 macro PCs plus CP and Ludvigson–Ng's `F1, F1³, F3, F4,
  F8` plus CP; PLS with 8 components; ridge, lasso, and elastic net with the
  CP factor and with the forward rates directly; the three tree ensembles;
  hybrid networks (32, 32-16, 32-16-8) with forward rates direct and with a
  forward-rate network; group ensembles (1 and 2 layers direct; 1, 2, and 3
  layers with a forward-rate network); both combinations.

**Timing.** By default each training window ends 12 months before the
forecast origin, so every training target has been realized at the forecast
date. This is the corrigendum's correction. `BBT_NO_LOOKAHEAD=False`
reproduces the original paper and the provided code, which train on rows up to
`t-1` whose last 11 targets are not yet known at `t`. The forward-rate
subnetwork follows the timing: 2 layers of 3 nodes as in the corrigendum, or
the original paper's architectures under the look-ahead timing.

**Update (data extension to 2025-12).** The project also runs on a longer
sample that is kept apart from the replication. `BBT_SAMPLE` in
`src/settings.py` selects it: `paper` (the default, origins through 2017-12) or
`extended` (origins through 2024-12). Liu–Wu yields run through 2025-12, and
each forecast is scored against the return realized 12 months later, so 2024-12
is the last origin whose return is observed; the extended returns therefore
cover holding periods through 2025-12. Select the extension with
`--BBT_SAMPLE=extended`, e.g.
`uv run python src/build_bbt_dataset.py --BBT_SAMPLE=extended`.

- **Separate files.** `BBT_SAMPLE_END` and the file-name suffix follow
  `BBT_SAMPLE`. Every file of the extension carries an `_ext` suffix
  (`_data/bbt_*_ext.parquet`, `_data/oos_forecasts_ext/`,
  `_output/validation_checks_ext.*`), so the replication files are never
  overwritten. On the overlap through 2017-12 the extended returns and
  forward rates equal the paper's.
- **One fewer macro series.** Series with gaps inside the window are dropped.
  `MZMSL`, discontinued in 2021-02, is dropped, so the extended panel has 109
  series against the paper's 110. Both are below the original paper's 128
  series in 8 groups, because the panel is rebuilt from FRED rather than read
  from a FRED-MD file, and the rebuild has 110 series in 7 groups even in the
  paper window (issue #4; see the Macro bullet above and
  `uv run doit vintage_differences`). The two coverage flags in
  `validate_data.py` therefore warn on every run.
- **One yield source.** The extension uses Liu–Wu throughout, with no
  mid-sample switch to GSW. `validate_data.py --BBT_SAMPLE=extended` adds two
  stop checks for this: no Liu–Wu month is missing through 2025-12, and the
  dataset was built from Liu–Wu rather than GSW.
- **Pipeline tasks.** `uv run doit build_bbt_dataset_ext`,
  `uv run doit validate_data_ext`, and `uv run doit forecast_oos_ext`. The forecast tasks exist only while
  `data_manual/forecasts/oos_forecasts_ext/manifest.json` exists, so a plain
  `doit` can never start a multi-day retrain. The extension's forecasts were
  trained on the cluster (see `slurm/README.md`).
- **Scope.** The extension covers the corrigendum timing only (no
  `_lookahead` version), and its networks use `nMC=20`, `nAvg=5`, the same
  as the paper sample. Figure 5 and the reconciliation with the published
  tables still run on the paper sample only: the published tables end in 2017-12.
- **The 2022 bond drawdown.** `src/drawdown_2022.py` (`uv run doit
  drawdown_2022`) scores every row of Tables R1 and R2 on the origins from
  2021-01 to 2022-11, whose holding periods include 2022. Every model expected
  a positive 10-year return there while bonds lost heavily, but most expected
  less than the historical mean, so they beat it in this window; the models'
  real failure on the extended sample is 2020. See the report ("The 2022 bond
  drawdown") and the Deliverable 6 page of the site.
- **Results (#12).** `uv run doit evaluate_oos portfolio compare_samples` builds,
  with the `_ext` suffix, Tables 1/R1 and 2/R2 with Clark–West stars
  (`table1_r2oos_ext.*`, `table2_r2oos_ext.*`), Figure R1
  (`figure_r1_sse_ext.png`), Table R3 Panel A (`table5_cer_corrigendum_ext.*`)
  and Table 6 (`table6_sharpe_ext.*`). Unlike the replication files they hold no
  published values, so there is no `r2oos_vs_paper_ext.csv`.
  `src/compare_samples.py` compares five windows: A the replication, B the
  extension, C the extension cut to A's months, D the months after 2017-12, and
  E the extension without the 2020 origins. It writes
  `sample_comparison_{r2oos,summary,cer}.*` (rankings, models beating the
  historical mean, CER) and `sample_comparison_peaks.csv` (the largest forecast
  of each model in 2020). Window C is the like-for-like check against A:
  forward-rate linear models forecast identically in A and C, while models with
  macroeconomic predictors and networks differ through the dropped series and
  the new seeds. Main finding: with macroeconomic predictors the networks beat
  the historical mean in the replication months and in the extension without
  2020, but not through 2020, when models with macroeconomic predictors
  forecast hundreds of percent. The report discusses it in "Extended-sample
  results".

## Configuration

- **Analysis settings** (sample window, out-of-sample start, yield source,
  training-window timing, network ensemble size) are committed constants in
  `ANALYSIS_SETTINGS` in `src/settings.py`. They change what is computed, so
  they are **never read from `.env`**: the pipeline stops with an error if one
  is set there. Pass one on the command line for a one-off run
  (`uv run python src/forecast_oos.py --BBT_NO_LOOKAHEAD=False`); change it for the
  project by editing `settings.py` and committing.
- **`.env`** holds only machine facts and switches that do not change the
  results: `DATA_DIR`, `OUTPUT_DIR`, `WRDS_USERNAME`, `BBT_RETRAIN`,
  `BBT_N_JOBS`, and download URLs. Copy `.env.example` to `.env`; it is
  gitignored.

## Data validation

`src/validate_data.py` runs between building the dataset and estimating any
model, and stops the pipeline if a check fails. Tolerances are fixed in the
module, before looking at results:

- **Reconciliation** against an independent source: the Liu–Wu yields against
  the GSW curve (mean absolute gap per maturity, stop above 40 bp) and the
  excess returns built from each (correlation, stop below 0.95).
- **Identities**: stored forward rates average back to the source yields;
  stored excess returns equal `n y(n)_t - (n-1) y(n-1)_{t+12} - y(1)_t`.
- **Plausibility**: yield and excess-return ranges.
- **Coverage**: a complete monthly sample; macro series and groups against
  the paper's 128 in 8 (flag only).
- **Behavior through time**: months with 10-year yield moves above 150 bp
  (flag only).

Results are in `_output/validation_checks.csv/.tex` and
`_output/validation_yield_reconciliation.png`, and in the report.

## Tests

`uv run pytest` runs on every push and pull request (`.github/workflows/python_tests.yml`)
and as the `run_pytest` doit task. `pytest.ini` adds `--doctest-modules`, so
both run the same tests, doctests included. No test needs network access.

Eight tests check the credit-stress extension against the real data, so they
need the `_data/` folder that `doit` builds. On a fresh clone, or in CI, plain
`uv run pytest` skips them (168 passed, 8 skipped, 51 xfailed); inside
`uv run doit` the data exist and all of them run. They are five tests in
`src/test_crisis_measure.py` (the flag built from the downloaded FRED series),
two in `src/test_crisis_regimes.py` (Test 1's samples line up with the flag),
and one in `src/test_stress_regression.py` (Test 2's stress forecasts share
their null model's origins).

- `src/test_bbt_replication.py`: unit tests of the dataset, models, timing,
  evaluation, portfolios, and the forecast cache on synthetic data.
- `src/test_validate_data.py`: each kind of data-validation stop check passes
  on consistent data and fails on data broken the way it is meant to catch
  (misaligned holding period, diverging reference curve, missing month,
  implausible yield).
- `src/test_report_numbers.py`: the report's LaTeX macros escape special
  characters, so a generated value cannot break the compile.
- `src/test_replication_vs_paper.py`: every row of Tables 1/R1 and 2/R2,
  recomputed from the committed forecasts and realized returns in
  `data_manual/forecasts/`, against the published row. A row passes if its
  mean absolute R²OOS gap over the six maturities is at most
  `REPLICATION_TOLERANCE_PP` (5 pp, in `src/paper_tables.py`).
  - Rows that do not yet match are listed in `KNOWN_MISSES` with the reason
    and marked as strict `xfail`: when a fix brings a row inside the
    tolerance, the test fails with `XPASS(strict)` until the row is removed
    from the list, so the list cannot go stale.
  - `test_committed_cache_matches_settings` fails if the committed forecasts
    were made with other sample settings than `settings.py`, so the row tests
    cannot all skip and pass vacuously. Refresh the cache with
    `uv run python src/forecast_cache.py save` after retraining.
- `src/test_settings.py`: analysis settings cannot come from `.env`, and
  `requirements.txt` lists the same packages as `pyproject.toml`.
- `src/test_timing_rule.py`: the corrigendum timing rule holds everywhere it
  is used. For every model family, including the stress-adjusted regressions
  of the extension, returns not yet realized at an origin never change its
  forecast. The portfolio covariance uses only realized errors, and every
  committed forecast set (paper sample, original timing, and extension) is on
  `forecast_schedule()`'s origins with the timing its manifest records.
- `src/test_extension.py` also covers the sample comparison (windows, ranks, the
  summary counts) and checks on the committed caches that forward-rate linear
  models forecast the same in the replication and the extension.
- `src/test_extension.py`, `src/test_crisis_measure.py`,
  `src/test_crisis_regimes.py`, `src/test_stress_regression.py`, and
  `src/test_variable_importance.py`: the extended sample, the credit-stress
  extension, and Figure 5.

## Extension

**Question.** The networks in Bianchi et al. earn much of their predictive gains in a
few episodes, and their forecasts pay off most in recessions (Table 6). Is that
about recessions, or about stress in credit markets, which also happens
outside recessions? The extension builds a real-time credit-stress indicator
and tests whether bond return predictability depends on it. Both tests were
pre-registered in [`docs_src/CRISIS_PREREG.md`](docs_src/CRISIS_PREREG.md)
and committed before either was run. The write-up is the "Extension"
section of the report and the Deliverable 7 page of the site.

**The credit-stress indicator (#13).** Month t is a stress month when the
3-month change in the
Baa–10-year Treasury spread (FRED `BAA10YM`) is above the 90th percentile of
all 3-month changes up to t. The threshold is expanding, so the indicator
never uses data after its month, and the forecast made at t uses the
indicator at t.
- It is on in 11% of months from 1971 to 2025. It identifies 11 of the 12 historical
  stress episodes listed before any rule was run, including five outside
  recessions (1987, 1998, 2002, 2011, 2022). Only 42% of stress months
  are in NBER recessions.
- The rule was chosen from 14 candidates, which we disclose. Every Test 2
  result is reported next to a 3×3 grid of nearby rules.
- Alternatives: a Baa–Aaa indicator (no Treasury leg) for Test 2, and two
  alternative regime definitions for Test 1: VIX above 30 (from 1990) and a
  Treasury safe-haven regime (from 1993).

**Test 1 (#14): do the networks' gains hold during stress?** This test
splits the existing forecasts of the equal-weighted network combination of
Table R2 and PCA(10) by the credit-stress indicator at each forecast origin,
and computes
R²OOS in stress and normal months on identical dates. Nothing is retrained.
It also excludes one stress episode at a time, and repeats the split with
the two alternative regime definitions. The pre-registration required the networks'
replication gap (#7: our combination's EW R²OOS is 6.9% against the
published 20.3%) to be closed or explained first; it was explained, and
Test 1 ran after that.

| R²OOS (%), EW portfolio | Months (episodes) | Networks | PCA(10) | Difference (pp) |
|---|---|---|---|---|
| 1989–2017, stress | 32 (12) | +3.3 | −167.4 | +170.7 |
| 1989–2017, normal | 316 | +7.3 | −36.5 | +43.8 |
| 1989–2024, stress | 38 (15) | −67.5 | −138.1 | +70.7 |
| 1989–2024, normal | 394 | +1.5 | −34.7 | +36.2 |

**Result: relative robustness, not crisis skill.**
- The networks' relative advantage over PCA(10) is larger in stress months
  on both samples, and stays positive whichever single stress episode is
  excluded (130–239 pp to 2017, 18–163 pp to 2024).
- But it comes from a deterioration in PCA(10)'s predictive performance in
  stress months. The networks'
  own R²OOS is lower in stress months than in normal ones, and swings with
  single episodes: excluding the COVID-19 shock (2020-03 to 2020-05) alone
  moves it from
  −67.5% to +12.8% on the extended sample.
- The alternative regime definitions do not support a stress-specific
  advantage: with VIX above 30, the difference shrinks (original sample) or
  reverses (extended sample), and the safe-haven regime gives mixed results.
- **Matched information sets (robustness, not pre-registered).** The networks
  above also use macro data, while PCA(10) uses forward rates only. With the
  forward-rate-only network combination (Table R1) instead, the advantage
  is again larger in stress months (+173.5 vs +37.1 pp to 2017, +143.8 vs
  +33.3 pp to 2024), and these networks do slightly *better* in stress months
  (+6.1% vs +0.6%; +5.7% vs −1.4%), as they do with VIX above 30. The
  networks' decline in stress months above therefore appears to come from the
  macro inputs, though the two combinations also differ in architecture (the
  macro side includes the hybrid networks). This check was not pre-registered. Appendix table `crisis_regime_matched_both`.

If the linear model's problem is that it ignores stress, telling it about
stress should help; Test 2 checks this.

**Test 2 (#15): does the credit-stress indicator add to the linear
benchmark?** Test 1 found that PCA(10)'s predictive performance
deteriorates in stress months. Test 2 asks whether knowing about stress
fixes this: we add the credit-stress indicator to the forward-rate
regression, `rx(t+12) = α + β'F(t) + γ·Stress(t) + ε`,
with F the principal components of the ten forward rates (10 main, 3
robustness). It is estimated recursively with the corrigendum's 12-month
training gap and tested against the same regression without the indicator
(one-sided Clark–West, Newey–West with 12 lags).

ΔR²OOS vs. the same model without the indicator (pp) and Clark–West p, EW
portfolio:

| Comparison | 1989–2017 | 1989–2024 |
|---|---|---|
| PCA(10) + stress | −1.16 (p = 0.82) | −0.90 (p = 0.82) |
| PCA(3) + stress | −0.25 (p = 0.56) | −0.28 (p = 0.63) |
| PCA(10) + NBER + stress vs. PCA(10) + NBER | −0.05 (p = 0.36) | −0.06 (p = 0.36) |
| PCA(3) + NBER + stress vs. PCA(3) + NBER | +0.42 (p = 0.14) | +0.09 (p = 0.20) |
| PCA(10) + Baa–Aaa indicator | −3.81 (p = 0.85) | −2.83 (p = 0.84) |
| Sensitivity grid (9 rules), PCA(10) | −8.0 to −0.7 (p ≥ 0.76) | −6.1 to −0.8 (p ≥ 0.75) |

**Result: null, on both samples.** None of the 15 pre-registered comparisons
is significant (smallest p = 0.14 on the original sample, 0.20 on the
extended sample). The indicator's coefficient is mostly negative (−0.51 pp in the
main model, −0.44 pp on the extended sample): after a stress month, the
model expects slightly lower bond excess returns once forward rates are
accounted for. The effect is too small to improve forecasts. Two reasons it
may be null:
- the Treasury yield in the spread overlaps with the forward rates (but the
  Baa–Aaa indicator, without it, is also null);
- the out-of-sample stress months fall in few stress episodes: 32 months in
  12 episodes to 2017, 38 in 15 episodes to 2024.

**Together:** the networks' relative advantage in stress is not something a simple
stress adjustment to the linear benchmark can reproduce.

**Run it.** `doit crisis_measure stress_regression stress_regression_ext
crisis_regimes crisis_regimes_ext stress_regression_both crisis_regimes_both`
(all part of a plain `doit`). Outputs in
`_output/`, with an `_ext` suffix for the extended sample:
- `crisis_*.csv/.tex` and `crisis_measure.png`: the credit-stress indicator, its
  validation, the
  rule comparison and the grid;
- `stress_regression_*.csv/.tex` and `stress_regression.png`: Test 2;
- `crisis_regime_*.csv/.tex` and `crisis_regime_r2oos.png` (both samples in
  one figure): Test 1;
- `stress_regression_both`, `crisis_regime_drop_one_both`,
  `crisis_regime_matched_both` and `crisis_rule_summary` (`.csv/.tex`): the
  report's two-sample tables and the appendix tables of the matched-information
  check and of candidate rules.

**Limitations.** Even through 2024 the tests rest on 15 stress episodes,
so the results are robustness evidence, not proof. Test 1 describes our
networks, which are weaker than the paper's under the corrected timing, and
no significance test was pre-registered for the difference between regimes.
The indicator's rule was chosen after comparing rules on the same listed episodes;
the sensitivity grid is reported in full to limit what that choice can do.

## Replication status

Numbers below come from the cached paper-sample run in
`data_manual/forecasts/oos_forecasts*` (origins through 2017-12; networks with
`nMC=20`, `nAvg=5`; macro panel rebuilt from FRED, 110 series in 7 groups). They
do not cover the extended sample. "Gap" is the mean absolute difference in R²OOS across the six
maturities between our row and the published row; the full comparison is in
`_output/reconciliation_r2oos.csv` and `_output/reconciliation_scatter.png`.

| Rows | vs. original paper (look-ahead timing) | vs. corrigendum (default timing) |
|---|---|---|
| PCA, PLS, penalized regressions, trees (median gap) | 4.6 pp | 3.4 pp |
| Neural networks (median gap) | 4.4 pp | 10.0 pp |

Switching only the training window moves our results from the original
tables to the corrigendum tables for most rows, which is the reconciliation
the corrigendum describes.

**Known gaps** (to revisit):

1. **Networks under the default timing** are about 10 pp below Tables R1/R2
   (forward-rate-only networks 8 pp on average, networks with macroeconomic
   predictors 12 pp). The same networks match the original paper under the
   look-ahead timing. We document this gap rather than close it, because the
   team decided not to retrain at the paper's size (#22). What the cached
   forecasts show:
   - **The shortfall is systematic.** All ten forward-rate-only networks miss
     in the same direction with the same shape: 12–21 pp short at 2 years,
     shrinking to about zero at 10 years. Seed-to-seed noise at `nMC=20` moves
     a row by a few pp in either direction, so the smaller ensemble (20/5
     instead of 100/10) can blur the rows, and random initialization alone is
     unlikely to produce a shortfall that every network shares at every short
     maturity. Without repeated-seed evidence at the original ensemble size,
     this remains suggestive.
   - **The rebuilt macroeconomic panel is not the main cause.** The
     forward-rate-only networks use no macroeconomic data and still miss. The
     panel (110 series in 7 groups instead of 128 in 8) may add to the larger
     gaps of the networks that combine macroeconomic predictors with a
     forward-rate network (14–25 pp).
   - **One candidate explanation is the units of the targets**
     (`BBT_NN_TARGET_SCALE`). With a fixed L1/L2 penalty grid, the units set
     how hard the penalty bites, and the authors' code does not show which
     units they used. Training on decimal rather than percent returns brought
     the forward-rate-only networks within 3–6 pp of R1. It made the 1-layer
     hybrid much worse, though, so the default stays at percent.
   - Under the look-ahead timing the same networks match Table 1/2, so the
     shortfall appears only when the 11 most recent, not-yet-realized returns
     leave the training window. Our guess is that those returns are what kept
     the short-maturity forecasts from overfitting. We have not tested this.

   Target scaling, ensemble construction, and regularization are therefore
   candidate explanations for the remaining gap, not demonstrated causes.

   The explanation is also in the report ("Reconciliation with the
   Corrigendum") and on the Deliverable 5 page of the site.
2. **Ridge with macro data** (Table 2): no penalty grid matches both papers;
   see `RidgeModel` in `src/bbt_models.py`.
3. **Forward-rate-only gradient boosting** (R1 reports about −65%, ours about −5%)
   and **trees under the look-ahead timing** (10–20 pp below Tables 1/2).
   scikit-learn's untuned default booster comes close to the R1 row but is
   18–27 pp worse on the macro row, where our validation-tuned booster matches
   within 3–8 pp. We keep one tuned implementation for both tables rather than
   a different booster per table; see `GradientBoosting` in
   `src/bbt_models.py`.
4. **PLS with 8 components** under the look-ahead timing (gap 39 pp).
5. **Table 5:** the univariate CERs are close (e.g. group-ensemble network,
   10-year bond, original timing: 4.16% vs. 4.19%), but the multivariate
   ("All") CERs are well below the paper under both timings. We explain this
   rather than close it (`table5_all_diagnostics.csv`, from
   `allocation_diagnostics()` in `src/portfolio.py`):
   - Forecast errors at adjacent maturities have a correlation of about 0.98,
     so the six-maturity covariance estimate is nearly singular (median
     condition number 20,000-70,000).
   - The optimal weights turn small differences between neighbouring
     forecasts into large long-short positions, and 95-98% of them hit the
     [-1, 2] bounds, for the historical-mean investor as well as the models.
   - The CER then depends on details the paper does not fully specify (how
     the covariance window starts, how the exponential weights are scaled).
     Removing the bounds or the covariances between maturities moves our
     multivariate CERs by up to 9 pp (20 pp under the original timing) and
     reorders the models. We treat the 10-year column as the replicated
     result.
   - We did not compute Table 5 Panel B (power utility). Its solution is in
     the paper's Internet Appendix D.1, which we do not have.

   The explanation is in the report ("Economic Value") and on the
   Deliverable 3 page of the site.
6. **Figure 5:** housing, labor, and interest rates dominate; the paper finds
   prices and money/credit important at all maturities. Checked with fixed
   rules (`figure5_paper_comparison.csv`), our group ranking agrees with none
   of the paper's statements we can test, under either timing, so the timing
   correction is not the cause. The rebuilt macro panel (no stock-market
   group, few orders and inventories series), the smaller ensemble, and the
   input scaling for the gradients can contribute. The explanation is in the
   report ("Macroeconomic Variable Importance") and on the Deliverable 4 page of
   the site.

**Data and compute choices** (deliberate, not planned work):

- **Macro data:** the FRED-MD vintage cannot be obtained by script, so every
  result uses the panel rebuilt from FRED (110 series in 7 groups for the
  paper sample, 109 for the extended sample; the paper has 128 in 8,
  including a stock-market group). A hand-downloaded copy is not a substitute:
  it breaks the from-scratch `doit` build, and the 2019 vintage cannot cover
  the extension through 2024. The rebuilt panel likely contributes to gaps 2
  and 6, and to the part of gap 1 from the networks with macroeconomic
  predictors; it cannot explain all of gap 1, because the forward-rate-only
  networks, which use no macroeconomic data, are also below R1.
- **Ensemble size:** we train 20 networks per model and average the best 5
  (`nMC=20`, `nAvg=5` in `src/settings.py`); the paper uses 100 and 10. This
  keeps training feasible, and all three committed forecast sets (both
  paper-sample timings and the extended sample, trained on RCC Midway) use
  the same size. Network R²OOS moves by a few pp between training runs at
  this size.

### Specification decisions

Open questions from the paper, the corrigendum, and the authors' code
(`ProvidedReplicationCode/`), and how we settled them. The authors' code
contains only three models: the elastic net with forward rates
(`ElasticNet_Exog_Plain`), the 32-16-8 hybrid network (`NN3LayerExog`), and the
1-layer group ensemble (`NN1LayerEnsemExog`). Everything else follows the
papers' text and tables.

| Question | Decision | Basis |
|---|---|---|
| "Fwd rates direct": the CP factor or the raw forward rates? | The raw forward rates. | In `ModelComparison_Rolling.py` the exogenous input of both networks is `Xexog`, "Forward Rates, TxN, N is number of forward rates", fed unchanged into the merge layer. The penalized regressions keep both versions as separate Table 2 rows ("using CP factor", "using fwd rates directly"). |
| Group-ensemble architectures: original (3, 2, 1) vs. R2 | Group branches as in each table's row label: (1), (2, 1), and (3, 2, 1). The forward-rate subnetwork follows the timing setting: original 1/2/3 layers of 3 nodes, corrigendum 2 layers of 3 nodes. | The authors' code has only the 1-layer ensemble (`archi = [1]`), so the deeper architectures cannot be checked against it. R2 has no 3-layer ensemble row, so `Ensem3L_net` is compared with the original Table 2 only. |
| Original Table 1 lagged-input network | Built as `NN1L7lag_fwd` (1 layer of 7 nodes, forward rates at lags 1 to 11, as recorded in #7), outside the default model list. Still to check against the original paper: whether the row uses lags 0–11, which would include the current forward rates. If so, change `lags=range(1, 12)` to `range(0, 12)` in `NN_EXTRA_SPECS`. | The corrigendum drops the row, so it is not trained by `doit`, not in the combinations, and not in `paper_tables.py` (its published values were not transcribed). Run it with `uv run python src/forecast_oos.py --models NN1L7lag_fwd --BBT_NO_LOOKAHEAD=False`. One run with `nMC=20` under the original timing gave R²OOS of −0.5, 0.4, −0.3, 5.2, 5.2, and 10.4% (2- to 10-year), below the 7-node network on current forward rates (−2.8 to 14.9%). Those forecasts are not committed. |
| Timing rule | Train only on targets realized by the forecast origin. | Corrigendum; see "Timing" above and `forecast_schedule()` in `src/forecast_oos.py`. |

### Reference: cost of a retrain at the paper's ensemble size

The team decided not to retrain at the paper's `nMC=100`, `nAvg=10` (#22). The
committed forecasts and the reported results use `nMC=20`, `nAvg=5`. The
numbers below record what a paper-size retrain would cost, in case someone
wants it later.

Measured on a 20-core Windows laptop (paper sample, 348 origins, 8
hyperparameter searches):

- One seed of one network over all origins takes roughly 2–11 minutes
  (median about 6.5). The grid search costs 2–14 s per refit month and each
  warm-started month about 1 s, so the 340 warm-started months dominate. The
  3-layer group ensemble and the 5-4-3 network are the slowest.
- A full model is `nMC` such seeds, run in parallel, one per core. For
  example, `NN1L7lag_fwd` with `nMC=20` took 536 s of wall time on 20 cores.
  On RCC Midway, `NN1L3_fwd` took 235 s on 20 cores for the 432-origin
  extension.

| Run | Seed-runs | Core-hours (approx.) | Wall time on 20 cores |
|---|---|---|---|
| Cache as committed (`nMC=20`), one timing | 21 × 20 | 40–50 | 2–3 h |
| Paper size (`nMC=100`, `nAvg=10`), one timing | 21 × 100 | 200–250 | 10–13 h |
| Paper size, both timings | 2 × 21 × 100 | 400–500 | 20–26 h |
| Paper size, extension too (432 origins, about +25%) | | 650–750 | 30–40 h |

One network at paper size is about 11 core-hours, so on a 20-core cluster
node it finishes in under an hour of wall time. The arrays in `slurm/` would
need editing first: `slurm/forecast_one_model.sh` hard-codes
`--BBT_SAMPLE=extended --BBT_NN_NMC=20 --BBT_NN_NAVG=5`. Change those flags
(and drop `--BBT_SAMPLE=extended` for the paper sample, adding
`--BBT_NO_LOOKAHEAD=False` for the original timing). Then refresh the cache
(`uv run python src/forecast_cache.py save`, for each timing) and remove the
`_NN_SMALL` misses in `src/test_replication_vs_paper.py` that pass.

Settled by the team: `ProvidedReplicationCode/` may stay in the public
repository (#2), and the macro data stay the FRED rebuild rather than the 2019
FRED-MD vintage (#22).

## Quick Start

The project runs with [uv](https://docs.astral.sh/uv/), which installs
Python 3.12 and the exact package versions in `uv.lock`, the same on macOS,
Linux, and Windows.

1. Install uv once:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   On Windows (PowerShell):

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. From the project root, run the whole pipeline:

   ```bash
   uv run doit
   ```

The first run creates `.venv/` (a few minutes, mostly PyTorch), downloads the
data, and builds every table, figure, the notebook, the report, and the site.
The neural networks are restored from the committed forecast cache, not
retrained. A second `uv run doit` does nothing unless an input changed, and
`uv run doit clean` removes the generated files.

- **Internet access** is needed for the downloads: Liu–Wu yields (Google
  Drive), GSW yields (Federal Reserve), and FRED series.
- **LaTeX** is the one tool uv cannot install. The PDF report needs a TeX
  distribution with `latexmk` on your path (TeX Live or MacTeX;
  [Windows](https://tug.org/texlive/windows.html#install),
  [macOS](https://tug.org/mactex/mactex-download.html)). Without one,
  `uv run doit` builds everything else and prints a warning instead of the
  PDF; after installing LaTeX, run `uv run doit compile_latex_docs`.
- **`.env`** is optional: copy `.env.example` to `.env` to change the data
  folders or other machine settings. Nothing in it is required.

Without uv, `requirements.txt` lists the same packages for pip (Python 3.12 or
newer), with lower bounds instead of the locked versions:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
doit
```

### Other commands

```bash
uv run doit list                 # every pipeline step
uv run pytest                    # unit, replication, and doc tests
uv run chartbook docs build -f   # rebuild the site into docs/
uv run ruff check . && uv run ruff format .   # lint and format
```

After changing the dependencies in `pyproject.toml`, run `uv lock`, commit
`uv.lock`, and make the same change in `requirements.txt` (a test checks that
the two list the same packages).

### Directory structure

- `src/`: all code. `pull_*.py` download from an external source; `load_*`
  functions read the cached copy from `_data/`.
- `_data/`: downloaded and intermediate data. Generated, gitignored, safe to
  delete.
- `_output/`: tables, figures, and notebooks produced by the pipeline.
  Generated, gitignored, safe to delete.
- `data_manual/`: data that cannot be regenerated quickly, under version
  control: the out-of-sample forecast cache, and optionally hand-downloaded
  source files (see `data_manual/data_README.md`).
- `reports/`: the LaTeX report.
- `docs_src/`: pages of the ChartBook site; `docs/` is the built site
  (gitignored).
- `ProvidedReplicationCode/`: the authors' code, for reference.
