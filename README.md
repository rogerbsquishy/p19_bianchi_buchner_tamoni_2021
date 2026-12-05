p19_bianchi_buchner_tamoni_2021
===============================

## About this project

Bond Risk Premiums with Machine Learning

This project replicates the out-of-sample bond excess return forecasts of
Bianchi, Büchner, and Tamoni (2021, *Review of Financial Studies*), "Bond Risk
Premiums with Machine Learning". The authors' code is in
`ProvidedReplicationCode/`. The replication code is in `src/`.

## Replication pipeline

`doit` runs everything below, in dependency order, from a clean clone:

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
| Table 5/R3 Panel A (CER) and Table 6 (Sharpe ratios) | `src/portfolio.py` | `_output/table5_cer*.csv/.tex`, `_output/table6_sharpe*.csv/.tex` |
| Figure 5 (variable importance) | `src/variable_importance.py` | `_output/figure5_variable_importance*.png/.csv` |
| Reconciliation (original vs. corrigendum) | `src/reconciliation.py` | `_output/reconciliation_*.csv/.tex/.png` |
| Interactive charts for the site | `src/charts.py` | `_output/*.html`, `_data/*_comparison.parquet` |
| Unit, replication, and doc tests | `pytest` | `_output/pytest_results.xml` |
| Tour notebook | `src/01_data_and_results_tour.ipynb.py` | `_output/01_data_and_results_tour.{ipynb,html}` |
| Numbers quoted in the report | `src/report_numbers.py` | `_output/report_numbers.tex` |
| LaTeX report | `reports/bbt_report.tex` | `reports/bbt_report.pdf` |
| ChartBook site | `chartbook.toml`, `docs_src/` | `docs/` (published to GitHub Pages by CI) |

Run a single step by name, e.g. `doit forecast_oos:ElasticNet_macro_fwd`, or
list them with `doit list`. Files with a `_lookahead` suffix come from the
original paper's timing (see below).

### Cached forecasts: `doit` does not retrain the networks

Estimating every model takes many hours: 21 neural networks under two
timings, each an ensemble of `nMC` networks re-trained at every one of the
348 forecast origins. So the repository ships the finished out-of-sample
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
  `python src/forecast_cache.py save [--BBT_SAMPLE=extended]` refreshes them.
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

  For one model: `python src/forecast_oos.py --models Ensem1L_net --BBT_RETRAIN=True`.
  The networks use the paper's `nMC=100`, `nAvg=10` (set in
  `src/settings.py`); for a quicker one-off run pass
  `--BBT_NN_NMC=20 --BBT_NN_NAVG=5` on the command line.
- **To refresh the cache** after a re-estimation, then commit
  `data_manual/forecasts/`:

  ```bash
  python src/forecast_cache.py save
  ```

  ```bash
  python src/forecast_cache.py save --BBT_NO_LOOKAHEAD=False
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
- Macro: FRED-MD. The St. Louis Fed file server returns 403 to scripted
  downloads, so **download a vintage by hand in a browser** (the paper's
  sample ends in 2018:12, so use the 2019-01 or 2019-02 vintage) from the
  [FRED-MD page](https://www.stlouisfed.org/research/economists/mccracken/fred-databases)
  and save it as `data_manual/fred_md.csv`. Without it, `pull_fred_md.py`
  rebuilds the panel series by series from FRED. That panel has 110 usable
  series in 7 groups instead of the paper's 128 in 8: the stock-market group
  and most orders/inventories series are missing. This affects the
  group-ensemble networks and Figure 5.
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
`python src/build_bbt_dataset.py --BBT_SAMPLE=extended`.

- **Separate files.** `BBT_SAMPLE_END` and the file-name suffix follow
  `BBT_SAMPLE`. Every file of the extension carries an `_ext` suffix
  (`_data/bbt_*_ext.parquet`, `_data/oos_forecasts_ext/`,
  `_output/validation_checks_ext.*`), so the replication files are never
  overwritten. On the overlap through 2017-12 the extended returns and
  forward rates equal the paper's.
- **One fewer macro series.** Series with gaps inside the window are dropped.
  `MZMSL`, discontinued in 2021-02, is dropped, so the extended panel has 109
  series against the paper's 110.
- **Pipeline tasks.** `doit build_bbt_dataset_ext`, `doit validate_data_ext`,
  and `doit forecast_oos_ext`. The forecast tasks exist only while
  `data_manual/forecasts/oos_forecasts_ext/manifest.json` exists, so a plain
  `doit` can never start a multi-day retrain. The extension's forecasts were
  trained on the cluster (see `slurm/README.md`).
- **Scope.** The extension covers the corrigendum timing only (no
  `_lookahead` version), and its networks use `nMC=20`, `nAvg=5`, as in the
  replication cache. The evaluation steps (R²OOS tables, portfolios, Figure 5,
  reconciliation, report) still run on the paper sample only.

## Configuration

- **Analysis settings** (sample window, out-of-sample start, yield source,
  training-window timing, network ensemble size) are committed constants in
  `ANALYSIS_SETTINGS` in `src/settings.py`. They change what is computed, so
  they are **never read from `.env`**: the pipeline stops with an error if one
  is set there. Pass one on the command line for a one-off run
  (`python src/forecast_oos.py --BBT_NO_LOOKAHEAD=False`); change it for the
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

`pytest` runs on every push and pull request (`.github/workflows/python_tests.yml`)
and as the `run_pytest` doit task. `pytest.ini` adds `--doctest-modules`, so
both run the same tests, doctests included. No test needs network access or a
built `_data/` folder.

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
    `python src/forecast_cache.py save` after retraining.
- `src/test_settings.py`: analysis settings cannot come from `.env`.

## Extension

<!-- TODO(team): record here the extension agreed at the consultation, as the
rubric requires. It is graded against this section. Extending the sample
(the update above) does not count as the extension on its own. -->

_To be filled in with the extension agreed at the consultation._

## Replication status

Numbers below come from the cached paper-sample run in
`data_manual/forecasts/oos_forecasts*` (origins through 2017-12; networks with
`nMC=20`, `nAvg=5`; FRED-MD rebuilt from FRED, 110 series in 7 groups). They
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
   (yields-only networks 8 pp on average, macro networks 12 pp). The same
   networks match the original paper under the look-ahead timing. We explain
   this gap rather than close it, because the team decided not to retrain at
   the paper's size (#22). What the cached forecasts show:
   - **It is short-maturity overfitting, not noise.** All ten yields-only
     networks miss in the same direction with the same shape: 12–21 pp short at
     2 years, shrinking to about zero at 10 years. Seed-to-seed noise at
     `nMC=20` moves a row by a few pp in either direction, so the smaller
     ensemble (20/5 instead of 100/10) can blur the rows but cannot produce a
     shortfall that every network shares at every short maturity.
   - **The rebuilt macro panel is not the main cause.** The yields-only
     networks use no macro data and still miss. The panel (110 series in 7
     groups instead of 128 in 8) may add to the larger gaps of the macro
     networks with a forward-rate network (14–25 pp).
   - **The leading candidate is the units of the targets**
     (`BBT_NN_TARGET_SCALE`). With a fixed L1/L2 penalty grid, the units set
     how hard the penalty bites, and the authors' code does not show which
     units they used. Training on decimal rather than percent returns brought
     the yields-only networks within 3–6 pp of R1. It made the 1-layer hybrid
     much worse, though, so the default stays at percent.
   - Under the look-ahead timing the same networks match Table 1/2, so the
     shortfall appears only when the 11 most recent, not-yet-realized returns
     leave the training window. Our guess is that those returns are what kept
     the short-maturity forecasts from overfitting. We have not tested this.
2. **Ridge with macro data** (Table 2): no penalty grid matches both papers;
   see `RidgeModel` in `src/bbt_models.py`.
3. **Yields-only gradient boosting** (R1 reports about −65%, ours about −5%)
   and **trees under the look-ahead timing** (10–20 pp below Tables 1/2).
   scikit-learn's untuned default booster comes close to the R1 row but is
   18–27 pp worse on the macro row, where our validation-tuned booster matches
   within 3–8 pp. We keep one tuned implementation for both tables rather than
   a different booster per table; see `GradientBoosting` in
   `src/bbt_models.py`.
4. **PLS with 8 components** under the look-ahead timing (gap 39 pp).
5. **Table 5:** the univariate CERs are close (e.g. group-ensemble network,
   10-year bond, original timing: 4.16% vs. 4.19%), but the multivariate
   ("All") CERs are well below the paper under both timings.
6. **Figure 5:** housing, labor, and interest rates dominate; the paper finds
   prices and money/credit important at all maturities. The stock-market
   group is missing from the rebuilt macro panel.
7. **Ensemble size:** the cache uses `nMC=20`; the paper uses 100. Network
   R²OOS moves by a few pp between runs at this size.
8. **FRED-MD vintage:** results use the FRED rebuild. Rerun with the 2019
   vintage in `data_manual/fred_md.csv` (and `BBT_RETRAIN=True`), then refresh
   the cache.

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
| Original Table 1 lagged-input network | Built as `NN1L7lag_fwd` (1 layer of 7 nodes, forward rates at lags 1 to 11, as recorded in #7), outside the default model list. Still to check against the original paper: whether the row uses lags 0–11, which would include the current forward rates. If so, change `lags=range(1, 12)` to `range(0, 12)` in `NN_EXTRA_SPECS`. | The corrigendum drops the row, so it is not trained by `doit`, not in the combinations, and not in `paper_tables.py` (its published values were not transcribed). Run it with `python src/forecast_oos.py --models NN1L7lag_fwd --BBT_NO_LOOKAHEAD=False`. One run with `nMC=20` under the original timing gave R²OOS of −0.5, 0.4, −0.3, 5.2, 5.2, and 10.4% (2- to 10-year), below the 7-node network on current forward rates (−2.8 to 14.9%). Those forecasts are not committed. |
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
(`python src/forecast_cache.py save`, for each timing) and remove the
`_NN_SMALL` misses in `src/test_replication_vs_paper.py` that pass.

Still open (needs a person, not code). The FRED-MD vintage is no longer open: the team decided to keep the FRED rebuild (#22).

- **Redistribution of the authors' code.** `ProvidedReplicationCode/` is
  committed. Confirm we may keep it in a public repository; if not, remove it
  and link to the source instead.

## Quick Start

You need a LaTeX distribution with `latexmk` on your path (TeX Live or
MacTeX; [Windows](https://tug.org/texlive/windows.html#install),
[macOS](https://tug.org/mactex/mactex-download.html)).

Create the environment with conda (or mamba):

```bash
conda env create -f environment.yml
conda activate p19_bianchi_buchner_tamoni_2021
```

or with pip in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Optionally copy `.env.example` to `.env` (nothing in it is required). Then run
the whole pipeline from the project root:

```bash
doit
```

A second `doit` does nothing unless an input changed. `doit clean` removes
generated files.

### Other commands

```bash
pytest --doctest-modules src     # unit, replication, and doc tests
chartbook docs build -f          # rebuild the site into docs/
ruff check . && ruff format .    # lint and format
```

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
