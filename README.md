p19_bianchi_buchner_tamoni_2021
===============================

## About this project

Bond Risk Premiums with Machine Learning

This project replicates the out-of-sample bond excess return forecasts of
Bianchi, Büchner, and Tamoni (2021, *Review of Financial Studies*), "Bond Risk
Premiums with Machine Learning". The authors' code is in
`ProvidedReplicationCode/`. The replication code is in `src/`.

## Replication pipeline

| Step | Script | Output |
|------|--------|--------|
| Liu–Wu zero-coupon yields (used in the paper) | `src/load_liu_wu.py` | `_data/liu_wu_yields.parquet` |
| GSW zero-coupon yields (robustness only) | `src/load_fed_yield_curve.py` | `_data/fed_yield_curve.parquet` |
| FRED-MD macro panel and NBER recessions | `src/pull_fred_md.py` | `_data/fred_md_*.parquet`, `_data/usrec.parquet` |
| Forward rates, excess returns, transformed macro data | `src/build_bbt_dataset.py` | `_data/bbt_*.parquet` |
| Data panel (summary tables, coverage figure) | `src/data_summary.py` | `_output/data_summary_*.csv/.tex`, `_output/data_coverage.png` |
| Recursive out-of-sample forecasts | `src/forecast_oos.py` (models in `src/bbt_models.py`, `src/bbt_nn.py`) | `_data/oos_forecasts*/<model>.parquet` |
| Tables 1/R1 and 2/R2 (R²OOS), Figure R1 | `src/evaluate_oos.py` | `_output/table{1,2}_r2oos*.csv/.tex`, `_output/r2oos_vs_paper*.csv`, `_output/figure_r1_sse*.png` |
| Table 5/R3 Panel A (CER) and Table 6 (Sharpe ratios) | `src/portfolio.py` | `_output/table5_cer*.csv/.tex`, `_output/table6_sharpe*.csv/.tex` |
| Figure 5 (variable importance) | `src/variable_importance.py` | `_output/figure5_variable_importance*.png/.csv` |
| Reconciliation (original vs. corrigendum) | `src/reconciliation.py` | `_output/reconciliation_*.csv/.tex/.png` |

`doit` runs the whole replication; it is the default task list. Run a single
step by name, e.g. `doit forecast_oos:ElasticNet_macro_fwd`. Files with a
`_lookahead` suffix come from the original paper's timing (see below).

### Cached forecasts: `doit` does not retrain the networks

Estimating every model takes many hours: 21 neural networks under two
timings, each an ensemble of `nMC` networks re-trained at every one of the
348 forecast origins. So the repository ships the finished out-of-sample
forecasts in `data_manual/forecasts/`, and **by default `doit` restores them
from there instead of re-estimating**. A clean `doit` therefore builds every
table and figure in a few minutes.

- `data_manual/forecasts/oos_forecasts/` holds the default (corrigendum)
  timing; `oos_forecasts_lookahead/` holds the original paper's timing.
  `manifest.json` in each folder records the date, the sample settings, the
  data sources, and the ensemble size (`nMC`/`nAvg`) of every network.
- The cache is only used if its sample settings (`BBT_SAMPLE_START`,
  `BBT_SAMPLE_END`, `BBT_OOS_START`, `BBT_YIELD_SOURCE`, `BBT_HYPER_FREQ`)
  match the current ones. Changing any of them, e.g. moving `BBT_SAMPLE_END`
  for the 2026 extension, re-estimates the models instead of reusing stale
  forecasts.
- The evaluation steps (tables, portfolios, Figure 5, reconciliation) always
  run on the restored forecasts against realized returns from your local
  dataset.
- **To re-estimate everything** (hours), set the environment variable
  `BBT_RETRAIN=True` (or add `BBT_RETRAIN=True` to `.env`) and force doit to
  rerun the forecast tasks, since their outputs already exist:

  ```bash
  BBT_RETRAIN=True doit --always-execute forecast_oos
  ```

  For one model: `python src/forecast_oos.py --models Ensem1L_net --BBT_RETRAIN=True`.
  The networks use the paper's `nMC=100`, `nAvg=10` unless overridden, e.g.
  `--BBT_NN_NMC=20 --BBT_NN_NAVG=5`.
- **To refresh the cache** after a re-estimation, then commit
  `data_manual/forecasts/`:

  ```bash
  python src/forecast_cache.py save
  ```

  ```bash
  python src/forecast_cache.py save --BBT_NO_LOOKAHEAD=False
  ```

The cache keeps the averaged forecasts, each network's per-origin ensemble
validation loss (needed for the inverse-validation-loss combination), and the
Figure 5 gradients. It drops the member-level forecasts to stay small.

**Data.**
- Yields: Liu and Wu (2021) monthly zero-coupon yields, as in the paper
  (Section 2.1) and the corrigendum. They are downloaded from the authors'
  Google Drive. If that fails, save the monthly file from
  [their page](https://sites.google.com/view/jingcynthiawu/yield-data) as
  `data_manual/LW_monthly.xlsx`. Set `BBT_YIELD_SOURCE=gsw` to use the GSW
  curve instead.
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

**Extension.** `BBT_SAMPLE_END` sets the last forecast origin; Liu–Wu data
currently run through 2025:12, so the longest possible window ends at the
2024:12 origin.

See `.env.example` for all settings, including `nMC`/`nAvg`.

## Replication status

Numbers below come from the cached run in `data_manual/forecasts/`
(networks with `nMC=20`, `nAvg=5`; FRED-MD rebuilt from FRED, 110 series in
7 groups). "Gap" is the mean absolute difference in R²OOS across the six
maturities between our row and the published row; the full comparison is in
`_output/reconciliation_r2oos.csv` and `_output/reconciliation_scatter.png`.

| Rows | vs. original paper (look-ahead timing) | vs. corrigendum (default timing) |
|---|---|---|
| PCA, PLS, penalized regressions, trees (median gap) | 4.6 pp | 3.4 pp |
| Neural networks (median gap) | 4.4 pp | 10.0 pp |

Switching only the training window moves our results from the original
tables to the corrigendum tables for most rows, which is the reconciliation
the corrigendum describes.

**Known gaps** (to revisit before the 2026 extension):

1. **Networks under the default timing** are about 10 pp below Tables R1/R2,
   mostly at the 2- and 3-year maturities. The same networks match the
   original paper under the look-ahead timing. One candidate is the units of
   the targets (`BBT_NN_TARGET_SCALE`): training on decimal rather than percent
   returns brought the yields-only networks within 3–6 pp of R1, but made the
   1-layer hybrid much worse, so the default stays at percent.
2. **Ridge with macro data** (Table 2): no penalty grid matches both papers;
   see `RidgeModel` in `src/bbt_models.py`.
3. **Yields-only gradient boosting** (R1 reports about −65%, ours about −5%)
   and **trees under the look-ahead timing** (10–20 pp below Tables 1/2).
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

## Quick Start

The quickest way to run code in this repo is to use the following steps.

You must have TexLive (or another LaTeX distribution) installed on your computer and available in your path.
You can do this by downloading and installing it from here ([windows](https://tug.org/texlive/windows.html#install)
and [mac](https://tug.org/mactex/mactex-download.html) installers).


First, you must have the `conda` package manager installed (e.g., via Anaconda). However, I recommend using `mamba`, via [miniforge](https://github.com/conda-forge/miniforge) as it is faster and more lightweight than `conda`.

Create and activate the conda environment:
```bash
conda env create -f environment.yml
conda activate p19_bianchi_buchner_tamoni_2021
```

Finally, run the project tasks:
```bash
doit
```
And that's it!


### Other commands

#### Unit Tests and Doc Tests

You can run the unit test, including doctests, with the following command:
```
pytest --doctest-modules
```

You can build the documentation with:
```
rm ./src/.pytest_cache/README.md
jupyter-book build -W ./
```
Use `del` instead of rm on Windows


#### Setting Environment Variables

You can [export your environment variables](https://stackoverflow.com/questions/43267413/how-to-set-environment-variables-from-env-file)
from your `.env` files like so, if you wish. This can be done easily in a Linux or Mac terminal with the following command:
```bash
set -a  # automatically export all variables
source .env
set +a
```
On Windows (PowerShell):
```powershell
Get-Content .env | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process') } }
```

### Formatting

This project uses [Ruff](https://docs.astral.sh/ruff/) for linting and formatting Python code.

```bash
# Auto-fix linting issues (e.g., unused imports, undefined names)
ruff check . --fix

# Format code (consistent style, spacing, line length)
ruff format .

# Sort imports, then fix linting issues, then format
ruff format . && ruff check --select I --fix . && ruff check --fix .
```

- `ruff check --fix` applies safe auto-fixes for linting violations
- `ruff format` formats code similar to Black
- `--select I` targets only import sorting rules (isort-compatible)

### General Directory Structure

 - The `assets` folder is used for things like hand-drawn figures or other
   pictures that were not generated from code. These things cannot be easily
   recreated if they are deleted.

 - The `_output` folder, on the other hand, contains dataframes and figures that are
   generated from code. The entire folder should be able to be deleted, because
   the code can be run again, which would again generate all of the contents.

 - The `data_manual` is for data that cannot be easily recreated. This data
   should be version controlled. Anything in the `_data` folder or in
   the `_output` folder should be able to be recreated by running the code
   and can safely be deleted.

 - I'm using the `doit` Python module as a task runner. It works like `make` and
   the associated `Makefile`s. To rerun the code, install `doit`
   (https://pydoit.org/) and execute the command `doit` from the `src`
   directory. Note that doit is very flexible and can be used to run code
   commands from the command prompt, thus making it suitable for projects that
   use scripts written in multiple different programming languages.

 - I'm using the `.env` file as a container for absolute paths that are private
   to each collaborator in the project. You can also use it for private
   credentials, if needed. It should not be tracked in Git.

### Data and Output Storage

I'll often use a separate folder for storing data. Any data in the data folder
can be deleted and recreated by rerunning the PyDoit command (the pulls are in
the dodo.py file). Any data that cannot be automatically recreated should be
stored in the "data_manual" folder. Because of the risk of manually-created data
getting changed or lost, I prefer to keep it under version control if I can.
Thus, data in the "_data" folder is excluded from Git (see the .gitignore file),
while the "data_manual" folder is tracked by Git.

Output is stored in the "_output" directory. This includes dataframes, charts, and
rendered notebooks. When the output is small enough, I'll keep this under
version control. I like this because I can keep track of how dataframes change as my
analysis progresses, for example.

Of course, the _data directory and _output directory can be kept elsewhere on the
machine. To make this easy, I always include the ability to customize these
locations by defining the path to these directories in environment variables,
which I intend to be defined in the `.env` file, though they can also simply be
defined on the command line or elsewhere. The `settings.py` is responsible for
loading these environment variables and doing some preprocessing on them.
The `settings.py` file is the entry point for all other scripts to these
definitions. That is, all code that references these variables and others are
loaded by importing `config`.

### Naming Conventions

 - **`pull_` vs `load_`**: Files or functions that pull data from an external
 data source are prepended with "pull_", as in "pull_fred.py". Functions that
 load data that has been cached in the "_data" folder are prepended with "load_".
 For example, inside of the `pull_CRSP_Compustat.py` file there is both a
 `pull_compustat` function and a `load_compustat` function. The first pulls from
 the web, whereas the other loads cached data from the "_data" directory.


### Dependencies and Virtual Environments

#### Working with `conda` environments

This project uses conda for environment management. The dependencies are stored in `environment.yml`.

To create/update the environment:
```bash
conda env create -f environment.yml
# or to update an existing environment:
conda env update -f environment.yml
```

To activate the environment:
```bash
conda activate p19_bianchi_buchner_tamoni_2021
```

To export the current environment:
```bash
conda env export > environment.yml
```

**Tip:** Consider using `mamba` instead of `conda` for faster package resolution. Install via [miniforge](https://github.com/conda-forge/miniforge).

