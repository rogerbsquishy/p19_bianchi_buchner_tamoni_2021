"""Run or update the project. This file uses the `doit` Python package. It works
like a Makefile, but is Python-based

"""

#######################################
## Configuration and Helpers for PyDoit
#######################################
## Make sure the src folder is in the path
import shutil
import sys

sys.path.insert(1, "./src/")

from os import environ

# conda-forge's MKL on Windows can load an OpenMP runtime (libiomp5md.dll) that is
# too old for it, crashing numpy.linalg (WinError 127 / 0xc06d007f) and shadowing
# the copy torch ships, so `import torch` fails afterwards. Sequential MKL avoids
# both and must be set before numpy loads. Child processes inherit it.
if sys.platform == "win32":
    environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
from pathlib import Path

from settings import config

DOIT_CONFIG = {"backend": "sqlite3", "dep_file": "./.doit-db.sqlite"}


BASE_DIR = config("BASE_DIR")
DATA_DIR = config("DATA_DIR")
MANUAL_DATA_DIR = config("MANUAL_DATA_DIR")
OUTPUT_DIR = config("OUTPUT_DIR")

## Helpers for handling Jupyter Notebook tasks
environ["PYDEVD_DISABLE_FILE_VALIDATION"] = "1"

## Helpers for the notebook task. The commands are argument lists, which doit
## runs without a shell, so paths with spaces (e.g. "Application Support" on
## macOS) need no quoting on any OS. Shell quoting with shlex.quote only suits
## POSIX shells: on Windows, cmd keeps the single quotes as part of the path.
def jupytext_to_notebook(pyfile_path, notebook_path):
    return [
        "jupytext", "--to", "notebook",
        "--output", str(notebook_path), str(pyfile_path),
    ]  # fmt: skip


def jupyter_execute_notebook(notebook_path):
    return [
        "jupyter", "nbconvert", "--execute", "--to", "notebook",
        "--ClearMetadataPreprocessor.enabled=True",
        # keep cell tags: "remove-input" hides the code of the narrative cells
        "--ClearMetadataPreprocessor.preserve_cell_metadata_mask=tags",
        "--inplace", str(notebook_path),
    ]  # fmt: skip


def jupyter_to_html(notebook_path, output_dir=OUTPUT_DIR):
    return [
        "jupyter", "nbconvert", "--to", "html",
        f"--output-dir={output_dir}", str(notebook_path),
    ]  # fmt: skip


def mv(from_path, to_path):
    """doit action that moves a file into a folder (no shell, any OS)."""

    def _mv():
        dest = Path(to_path)
        dest.mkdir(parents=True, exist_ok=True)
        shutil.move(str(from_path), str(dest / Path(from_path).name))

    return _mv


##################################################################
## Replication of Bianchi, Buchner, and Tamoni (2021)
##################################################################
# `doit` with no arguments runs every task below, in dependency order:
# pull -> build dataset -> validate -> forecasts (restored from the committed
# cache unless BBT_RETRAIN=True) -> tables and figures -> tests -> notebook ->
# LaTeX report -> ChartBook site.

from bbt_models import sklearn_models, stress_models
from bbt_nn import NN_SPECS

BBT_SKLEARN_MODELS = list(sklearn_models())
BBT_NN_MODELS = list(NN_SPECS)
BBT_ALL_MODELS = BBT_SKLEARN_MODELS + BBT_NN_MODELS


def bbt_dataset_files(suffix=""):
    """The four dataset files of a sample ("" = paper window, "_ext" = extension)."""
    return [
        DATA_DIR / f"{name}{suffix}.parquet"
        for name in (
            "bbt_forward_rates",
            "bbt_macro",
            "bbt_excess_returns",
            "bbt_macro_groups",
        )
    ]


BBT_DATASET = bbt_dataset_files()
# The post-publication extension (origins through 2024-12). Every file it writes
# carries the "_ext" suffix, so the paper's replication files are never touched.
BBT_EXT_FLAG = "--BBT_SAMPLE=extended"
BBT_DATASET_EXT = bbt_dataset_files("_ext")
BBT_EXT_CACHE = MANUAL_DATA_DIR / "forecasts" / "oos_forecasts_ext"
BBT_LOOKAHEAD_FLAG = "--BBT_NO_LOOKAHEAD=False"
# Timing runs: (doit sub-task suffix, CLI flag, forecast dir, output suffix)
BBT_TIMINGS = [
    ("", "", "oos_forecasts", ""),
    ("_lookahead", BBT_LOOKAHEAD_FLAG, "oos_forecasts_lookahead", "_lookahead"),
]
# The tables and figures are built for every timing, and for the extension once
# its forecasts are in the committed cache (it is never retrained by accident;
# see task_forecast_oos_ext). Same layout as BBT_TIMINGS.
BBT_EXT_TIMING = ("_ext", BBT_EXT_FLAG, "oos_forecasts_ext", "_ext")
BBT_EXT_AVAILABLE = (BBT_EXT_CACHE / "manifest.json").exists()
BBT_RESULT_RUNS = BBT_TIMINGS + ([BBT_EXT_TIMING] if BBT_EXT_AVAILABLE else [])


def task_config():
    """Create empty directories for data and output if they don't exist"""
    return {
        "actions": ["python ./src/settings.py"],
        "targets": [DATA_DIR, OUTPUT_DIR],
        "file_dep": ["./src/settings.py"],
        "clean": [],
    }


def task_pull():
    """Pull Liu-Wu and GSW yields, the FRED-MD macro panel, and USREC"""
    yield {
        "name": "liu_wu_yields",
        "doc": "Liu and Wu (2021) zero-coupon yields (used in the paper)",
        "actions": ["python ./src/settings.py", "python ./src/pull_liu_wu.py"],
        "targets": [DATA_DIR / "liu_wu_yields.parquet"],
        "file_dep": ["./src/settings.py", "./src/pull_liu_wu.py"],
        "clean": [],
    }
    yield {
        "name": "gsw_yields",
        "doc": "Gurkaynak, Sack, and Wright (2007) yield curve (validation, robustness)",
        "actions": ["python ./src/settings.py", "python ./src/pull_fed_yield_curve.py"],
        "targets": [DATA_DIR / "fed_yield_curve.parquet"],
        "file_dep": ["./src/settings.py", "./src/pull_fed_yield_curve.py"],
        "clean": [],
    }
    yield {
        "name": "fred_md",
        "doc": "FRED-MD (manual file, official URL, or rebuilt from FRED) and USREC",
        "actions": ["python ./src/settings.py", "python ./src/pull_fred_md.py"],
        "targets": [
            DATA_DIR / "fred_md_raw.parquet",
            DATA_DIR / "fred_md_tcodes.parquet",
            DATA_DIR / "usrec.parquet",
        ],
        "file_dep": [
            "./src/settings.py",
            "./src/pull_fred_md.py",
            "./src/fred_md_metadata.py",
        ],
        "clean": [],
    }
    yield {
        "name": "crisis_series",
        "doc": "FRED series for the credit-stress flag (BAA10YM, BAA, AAA, GS10, VIXCLS, NFCI, USREC)",
        "actions": ["python ./src/settings.py", "python ./src/pull_crisis_series.py"],
        "targets": [DATA_DIR / "crisis_series.parquet"],
        "file_dep": [
            "./src/settings.py",
            "./src/pull_crisis_series.py",
            "./src/pull_fred_md.py",
        ],
        "clean": [],
    }


def task_build_bbt_dataset():
    """Forward rates, excess returns, and transformed macro predictors"""
    return {
        "actions": ["python ./src/build_bbt_dataset.py"],
        "targets": BBT_DATASET,
        "file_dep": [
            "./src/build_bbt_dataset.py",
            "./src/settings.py",
            DATA_DIR / "liu_wu_yields.parquet",
            DATA_DIR / "fred_md_raw.parquet",
            DATA_DIR / "fred_md_tcodes.parquet",
        ],
        "clean": True,
    }


def task_build_bbt_dataset_ext():
    """Extension: the same dataset through 2024-12 (suffix _ext)"""
    return {
        "actions": [f"python ./src/build_bbt_dataset.py {BBT_EXT_FLAG}"],
        "targets": BBT_DATASET_EXT,
        "file_dep": [
            "./src/build_bbt_dataset.py",
            "./src/settings.py",
            DATA_DIR / "liu_wu_yields.parquet",
            DATA_DIR / "fred_md_raw.parquet",
            DATA_DIR / "fred_md_tcodes.parquet",
        ],
        "clean": True,
    }


def task_validate_data_ext():
    """Extension: the same data validation on the extended window"""
    return {
        "actions": [f"python ./src/validate_data.py {BBT_EXT_FLAG}"],
        "targets": [
            OUTPUT_DIR / "validation_checks_ext.csv",
            OUTPUT_DIR / "validation_checks_ext.tex",
            OUTPUT_DIR / "validation_yield_reconciliation_ext.png",
        ],
        "file_dep": [
            "./src/validate_data.py",
            "./src/settings.py",
            DATA_DIR / "liu_wu_yields.parquet",
            DATA_DIR / "fed_yield_curve.parquet",
            *BBT_DATASET_EXT,
        ],
        "clean": True,
        "verbosity": 2,
    }


def task_validate_data():
    """Data validation: reconcile Liu-Wu against GSW, identities, coverage.

    Stops the pipeline (non-zero exit) when a check fails, so no forecasts,
    tables, or figures are built on bad data. Writes a table and a figure of
    the results either way.
    """
    return {
        "actions": ["python ./src/validate_data.py"],
        "targets": [
            OUTPUT_DIR / "validation_checks.csv",
            OUTPUT_DIR / "validation_checks.tex",
            OUTPUT_DIR / "validation_yield_reconciliation.png",
        ],
        "file_dep": [
            "./src/validate_data.py",
            "./src/settings.py",
            DATA_DIR / "liu_wu_yields.parquet",
            DATA_DIR / "fed_yield_curve.parquet",
            *BBT_DATASET,
        ],
        "clean": True,
        "verbosity": 2,
    }


def task_data_summary():
    """Data panel: summary statistics tables and coverage figure"""
    return {
        "actions": ["python ./src/data_summary.py"],
        "targets": [
            OUTPUT_DIR / "data_summary_returns.csv",
            OUTPUT_DIR / "data_summary_macro.csv",
            OUTPUT_DIR / "data_coverage.png",
        ],
        "file_dep": ["./src/data_summary.py", *BBT_DATASET],
        "clean": True,
    }


def task_vintage_differences():
    """Macro panel: series our rebuild lacks or drops vs. the FRED-MD metadata (#4)"""
    return {
        "actions": ["python ./src/vintage_differences.py"],
        "targets": [
            OUTPUT_DIR / "vintage_differences.csv",
            OUTPUT_DIR / "vintage_differences.tex",
        ],
        "file_dep": [
            "./src/vintage_differences.py",
            "./src/fred_md_metadata.py",
            DATA_DIR / "fred_md_raw.parquet",
            *BBT_DATASET,
            *BBT_DATASET_EXT,
        ],
        "clean": True,
    }


CRISIS_OUTPUTS = [
    OUTPUT_DIR / f"{name}.{ext}"
    for name in [
        "crisis_episodes",
        "crisis_validation",
        "crisis_rule_comparison",
        "crisis_sensitivity_grid",
        "crisis_pre1989_choice",
        "crisis_rule_summary",
    ]
    for ext in ("csv", "tex")
] + [OUTPUT_DIR / "crisis_measure.png"]


def task_crisis_measure():
    """Extension (#13): credit-stress flag, episode check, rule comparison, grid"""
    return {
        "actions": ["python ./src/calc_crisis_measure.py"],
        "targets": [DATA_DIR / "crisis_measure.parquet", *CRISIS_OUTPUTS],
        "file_dep": [
            "./src/calc_crisis_measure.py",
            "./src/settings.py",
            DATA_DIR / "crisis_series.parquet",
        ],
        "clean": True,
    }


def task_forecast_oos():
    """Out-of-sample forecasts, one sub-task per model and timing.

    Models are restored from the committed cache in data_manual/forecasts/
    when it matches the sample settings; set BBT_RETRAIN=True to re-estimate
    everything (many hours for the networks; see README).
    """
    for suffix, flag, fdir, _ in BBT_TIMINGS:
        for model in BBT_ALL_MODELS:
            model_file = "bbt_nn.py" if model in BBT_NN_MODELS else "bbt_models.py"
            cached = MANUAL_DATA_DIR / "forecasts" / fdir / f"{model}.parquet"
            yield {
                "name": f"{model}{suffix}",
                "actions": [f"python ./src/forecast_oos.py --models {model} {flag}"],
                "targets": [DATA_DIR / fdir / f"{model}.parquet"],
                "file_dep": [
                    "./src/forecast_oos.py",
                    "./src/forecast_cache.py",
                    f"./src/{model_file}",
                    *BBT_DATASET,
                    *([cached] if cached.exists() else []),
                ],
                # Forecasts are only built on data that passed validation
                "task_dep": ["validate_data"],
                "clean": True,
                "verbosity": 2,
            }


# The extension's forecasts take days to estimate (see slurm/README.md), so they
# are trained once on the cluster and committed to data_manual/forecasts/
# oos_forecasts_ext/. Until that cache exists these tasks are not defined, so a
# plain `doit` cannot start a multi-day retrain by accident.
if (BBT_EXT_CACHE / "manifest.json").exists():

    def task_forecast_oos_ext():
        """Extension: forecasts through 2024-12 (restored from the cache)"""
        for model in BBT_ALL_MODELS:
            model_file = "bbt_nn.py" if model in BBT_NN_MODELS else "bbt_models.py"
            cached = BBT_EXT_CACHE / f"{model}.parquet"
            yield {
                "name": model,
                "actions": [
                    f"python ./src/forecast_oos.py --models {model} {BBT_EXT_FLAG}"
                ],
                "targets": [DATA_DIR / "oos_forecasts_ext" / f"{model}.parquet"],
                "file_dep": [
                    "./src/forecast_oos.py",
                    "./src/forecast_cache.py",
                    f"./src/{model_file}",
                    *BBT_DATASET_EXT,
                    *([cached] if cached.exists() else []),
                ],
                "task_dep": ["validate_data_ext"],
                "clean": True,
                "verbosity": 2,
            }


def _forecast_deps(fdir):
    return [DATA_DIR / fdir / f"{m}.parquet" for m in BBT_ALL_MODELS]


BBT_STRESS_MODELS = list(stress_models())


# Test 2 runs on both samples: the paper's (origins through 2017-12) and the
# extension's (through 2024-12, ``--BBT_SAMPLE=extended``). The extension's
# forecasts and outputs carry the "_ext" suffix, so the two never overwrite each
# other. (sub-task suffix, CLI flag, dataset files, data-validation task)
STRESS_SAMPLES = [
    ("", "", BBT_DATASET, "validate_data"),
    ("_ext", BBT_EXT_FLAG, BBT_DATASET_EXT, "validate_data_ext"),
]


def _stress_forecasts_task(suffix, flag, dataset, validate_task):
    return {
        "actions": [
            f"python ./src/forecast_oos.py --models {' '.join(BBT_STRESS_MODELS)} {flag}"
        ],
        "targets": [
            DATA_DIR / f"oos_forecasts{suffix}" / f"{m}.parquet"
            for m in BBT_STRESS_MODELS
        ],
        "file_dep": [
            "./src/forecast_oos.py",
            "./src/bbt_models.py",
            *dataset,
            DATA_DIR / "crisis_measure.parquet",
        ],
        "task_dep": [validate_task],
        "clean": True,
        "verbosity": 2,
    }


def task_stress_forecasts():
    """Extension (#15): stress-adjusted linear regressions, same engine and training gap"""
    return _stress_forecasts_task(*STRESS_SAMPLES[0])


def task_stress_forecasts_ext():
    """Extension (#15): the stress-adjusted regressions on the extended sample (through 2024-12)"""
    return _stress_forecasts_task(*STRESS_SAMPLES[1])


STRESS_REGRESSION_TABLES = ["stress_regression_r2oos", "stress_regression_by_maturity",
                            "stress_regression_coefficients"]
STRESS_NULL_MODELS = ["HistoricalMean", "PCA10_fwd", "PCA3_fwd"]


def _stress_regression_task(suffix, flag, dataset, validate_task):
    return {
        "actions": [f"python ./src/calc_stress_regression.py {flag}".strip()],
        "targets": [
            *[
                OUTPUT_DIR / f"{name}{suffix}.{ext}"
                for name in STRESS_REGRESSION_TABLES
                for ext in ("csv", "tex")
            ],
            OUTPUT_DIR / f"stress_regression{suffix}.png",
        ],
        "file_dep": [
            "./src/calc_stress_regression.py",
            DATA_DIR / "crisis_measure.parquet",  # the flags behind the coefficients
            *dataset,
            *[
                DATA_DIR / f"oos_forecasts{suffix}" / f"{m}.parquet"
                for m in BBT_STRESS_MODELS + STRESS_NULL_MODELS
            ],
        ],
        "clean": True,
        "verbosity": 2,
    }


def task_stress_regression():
    """Extension (#15): R2OOS and Clark-West tests of the stress-adjusted models"""
    return _stress_regression_task(*STRESS_SAMPLES[0])


def task_stress_regression_ext():
    """Extension (#15): the same tests on the extended sample (outputs end in _ext)"""
    return _stress_regression_task(*STRESS_SAMPLES[1])


# Crisis Test 1 (#14): added once #7 (the network gap) was explained and
# closed, as the pre-registration requires. It only re-splits cached forecasts.
CRISIS_REGIME_OUTPUTS = [
    "crisis_regime_r2oos",
    "crisis_regime_drop_one",
    # Robustness: forward-rate-only networks against PCA(10), matched information sets
    "crisis_regime_matched",
    "crisis_regime_drop_one_matched",
]


def _crisis_regimes_task(suffix, flag, dataset, validate_task):
    return {
        "actions": [f"python ./src/calc_crisis_regimes.py {flag}".strip()],
        "targets": [
            *[
                OUTPUT_DIR / f"{name}{suffix}.{ext}"
                for name in CRISIS_REGIME_OUTPUTS
                for ext in ("csv", "tex")
            ]
        ],
        "file_dep": [
            "./src/calc_crisis_regimes.py",
            DATA_DIR / "crisis_measure.parquet",
            *dataset,
            *_forecast_deps(f"oos_forecasts{suffix}"),
        ],
        "clean": True,
        "verbosity": 2,
    }


def task_stress_regression_both():
    """Extension (#15): the report's Test 2 table, both samples side by side"""
    return {
        "actions": ["python ./src/calc_stress_regression.py --both-samples"],
        "targets": [
            OUTPUT_DIR / "stress_regression_both.csv",
            OUTPUT_DIR / "stress_regression_both.tex",
        ],
        "file_dep": [
            "./src/calc_stress_regression.py",
            *[
                OUTPUT_DIR / f"{name}{suffix}.csv"
                for name in ("stress_regression_r2oos", "stress_regression_coefficients")
                for suffix in ("", "_ext")
            ],
        ],
        "clean": True,
        "verbosity": 2,
    }


def task_crisis_regimes():
    """Extension (#14): R2OOS of the NN combination and the linear benchmark in stress vs. normal months"""
    return _crisis_regimes_task(*STRESS_SAMPLES[0])


def task_crisis_regimes_ext():
    """Extension (#14): the same split on the extended sample (outputs end in _ext)"""
    return _crisis_regimes_task(*STRESS_SAMPLES[1])


def task_crisis_regimes_both():
    """Extension (#14): the report's Test 1 figure, drop-one and matched-information tables, both samples"""
    return {
        "actions": ["python ./src/calc_crisis_regimes.py --both-samples"],
        "targets": [
            OUTPUT_DIR / "crisis_regime_r2oos.png",
            OUTPUT_DIR / "crisis_regime_drop_one_both.csv",
            OUTPUT_DIR / "crisis_regime_drop_one_both.tex",
            OUTPUT_DIR / "crisis_regime_matched_both.csv",
            OUTPUT_DIR / "crisis_regime_matched_both.tex",
        ],
        "file_dep": [
            "./src/calc_crisis_regimes.py",
            *[
                OUTPUT_DIR / f"{name}{suffix}.csv"
                for name in CRISIS_REGIME_OUTPUTS
                for suffix in ("", "_ext")
            ],
        ],
        "clean": True,
        "verbosity": 2,
    }


def _extension_deps(suffix):
    """Extra dependencies of an extended-sample run: its dataset, validated first."""
    if suffix != "_ext":
        return [], []
    return BBT_DATASET_EXT, ["validate_data_ext"]


def task_evaluate_oos():
    """Tables 1/R1 and 2/R2 (R2OOS) and Figure R1, for both timings and the extension"""
    for suffix, flag, fdir, out in BBT_RESULT_RUNS:
        dataset, task_dep = _extension_deps(suffix)
        yield {
            "name": f"r2oos{suffix}",
            "actions": [f"python ./src/evaluate_oos.py {flag}"],
            "targets": [
                OUTPUT_DIR / f"table1_r2oos{out}.csv",
                OUTPUT_DIR / f"table2_r2oos{out}.csv",
                OUTPUT_DIR / f"table1_r2oos{out}.tex",
                OUTPUT_DIR / f"table2_r2oos{out}.tex",
                OUTPUT_DIR / f"figure_r1_sse{out}.png",
                # The published tables end in 2017:12: no comparison for the extension
                *([] if suffix == "_ext" else [OUTPUT_DIR / f"r2oos_vs_paper{out}.csv"]),
            ],
            "file_dep": ["./src/evaluate_oos.py", "./src/paper_tables.py",
                         *dataset, *_forecast_deps(fdir)],
            "task_dep": task_dep,
            "clean": True,
            "verbosity": 2,
        }


def task_portfolio():
    """Table 5 / R3 Panel A (mean-variance CER) and Table 6 (Sharpe ratios)"""
    for suffix, flag, fdir, out in BBT_RESULT_RUNS:
        dataset, task_dep = _extension_deps(suffix)
        yield {
            "name": f"cer{suffix}",
            "actions": [f"python ./src/portfolio.py {flag}"],
            "targets": [
                OUTPUT_DIR / f"table5_cer{out}.csv",
                OUTPUT_DIR / f"table5_cer_corrigendum{out}.csv",
                OUTPUT_DIR / f"table5_all_diagnostics{out}.csv",
                OUTPUT_DIR / f"table5_all_diagnostics{out}.tex",
                OUTPUT_DIR / f"table6_sharpe{out}.csv",
            ],
            "file_dep": ["./src/portfolio.py", "./src/paper_tables.py",
                         DATA_DIR / "usrec.parquet", *dataset, *_forecast_deps(fdir)],
            "task_dep": task_dep,
            "clean": True,
            "verbosity": 2,
        }


# Extended-sample results (#12): the tables of the extension, and how they compare
# with the replication. Only defined once the extension's forecasts are cached.
SAMPLE_COMPARISON_OUTPUTS = [
    OUTPUT_DIR / f"sample_comparison_{name}.{ext}"
    for name in ("r2oos", "summary", "cer")
    for ext in ("csv", "tex")
] + [OUTPUT_DIR / "sample_comparison_peaks.csv"]
# The 2022 bond drawdown, origins 2021:01-2022:11 of the extended sample
DRAWDOWN_OUTPUTS = [
    OUTPUT_DIR / f"drawdown_2022_{name}.{ext}"
    for name in ("r2oos", "cer")
    for ext in ("csv", "tex")
] + [
    OUTPUT_DIR / "drawdown_2022_summary.csv",
    OUTPUT_DIR / "drawdown_2022_forecasts.csv",
    OUTPUT_DIR / "drawdown_2022.png",
]
EXTENSION_RESULT_OUTPUTS = [
    OUTPUT_DIR / f
    for f in [
        "table1_r2oos_ext.csv",
        "table1_r2oos_ext.tex",
        "table2_r2oos_ext.csv",
        "table2_r2oos_ext.tex",
        "figure_r1_sse_ext.png",
        "table5_cer_corrigendum_ext.csv",
        "table5_cer_corrigendum_ext.tex",
        "table5_all_diagnostics_ext.csv",
        "table5_all_diagnostics_ext.tex",
        "table6_sharpe_ext.csv",
        "table6_sharpe_ext.tex",
    ]
] + SAMPLE_COMPARISON_OUTPUTS + DRAWDOWN_OUTPUTS

if BBT_EXT_AVAILABLE:

    def task_drawdown_2022():
        """Update: every model scored on the 2022 bond drawdown (origins 2021:01-2022:11)"""
        return {
            "actions": ["python ./src/drawdown_2022.py"],
            "targets": DRAWDOWN_OUTPUTS,
            "file_dep": [
                "./src/drawdown_2022.py",
                "./src/compare_samples.py",
                "./src/evaluate_oos.py",
                "./src/portfolio.py",
                *BBT_DATASET_EXT,
                *_forecast_deps("oos_forecasts_ext"),
            ],
            "clean": True,
        }

    def task_compare_samples():
        """Replication vs extended sample: R2OOS rankings and CER in five windows (#12)"""
        return {
            "actions": ["python ./src/compare_samples.py"],
            "targets": SAMPLE_COMPARISON_OUTPUTS,
            "file_dep": [
                "./src/compare_samples.py",
                "./src/evaluate_oos.py",
                "./src/portfolio.py",
                *BBT_DATASET,
                *BBT_DATASET_EXT,
                *_forecast_deps("oos_forecasts"),
                *_forecast_deps("oos_forecasts_ext"),
            ],
            "clean": True,
            "verbosity": 2,
        }


def task_variable_importance():
    """Figure 5: gradient-based importance of the macro variables"""
    for suffix, flag, fdir, out in BBT_TIMINGS:
        yield {
            "name": f"figure5{suffix}",
            "actions": [f"python ./src/variable_importance.py {flag}"],
            "targets": [
                OUTPUT_DIR / f"figure5_variable_importance{out}.png",
                OUTPUT_DIR / f"figure5_variable_importance{out}.csv",
                OUTPUT_DIR / f"figure5_paper_comparison{out}.csv",
                OUTPUT_DIR / f"figure5_paper_comparison{out}.tex",
            ],
            "file_dep": ["./src/variable_importance.py", "./src/paper_tables.py",
                         "./src/fred_md_metadata.py",
                         DATA_DIR / fdir / "Ensem1L_net.parquet"],
            "clean": True,
        }


def task_reconciliation():
    """Original vs. corrigendum: both timings against both papers"""
    deps = [
        OUTPUT_DIR / f"{name}{out}.csv"
        for _, _, _, out in BBT_TIMINGS
        for name in ("table1_r2oos", "table2_r2oos", "table5_cer",
                     "table5_cer_corrigendum")
    ]
    return {
        "actions": ["python ./src/reconciliation.py"],
        "targets": [
            OUTPUT_DIR / "reconciliation_r2oos.csv",
            OUTPUT_DIR / "reconciliation_r2oos.tex",
            OUTPUT_DIR / "reconciliation_cer.csv",
            OUTPUT_DIR / "reconciliation_scatter.png",
        ],
        "file_dep": ["./src/reconciliation.py", *deps],
        "clean": True,
    }


# Every output the report, tests, notebook, and site read
OUTPUT_FILES = [
    OUTPUT_DIR / f
    for f in [
        "data_summary_returns.tex",
        "data_summary_macro.csv",
        "data_summary_macro.tex",
        "data_coverage.png",
        "validation_checks.csv",
        "validation_checks.tex",
        "validation_yield_reconciliation.png",
        "table1_r2oos.tex",
        "table2_r2oos.tex",
        "table1_r2oos_lookahead.tex",
        "table2_r2oos_lookahead.tex",
        "table5_cer.csv",
        "table5_cer_lookahead.csv",
        "table5_all_diagnostics.csv",
        "table5_all_diagnostics.tex",
        "table5_all_diagnostics_lookahead.csv",
        "table5_all_diagnostics_lookahead.tex",
        "table6_sharpe.csv",
        "table6_sharpe_lookahead.csv",
        "figure_r1_sse.png",
        "r2oos_vs_paper.csv",
        "figure5_variable_importance.png",
        "figure5_variable_importance.csv",
        "figure5_paper_comparison.csv",
        "figure5_paper_comparison.tex",
        "figure5_paper_comparison_lookahead.csv",
        "reconciliation_r2oos.csv",
        "reconciliation_r2oos.tex",
        "reconciliation_scatter.png",
    ]
] + [  # the credit-stress extension (#13, #14, #15), quoted in the report, both samples
    *CRISIS_OUTPUTS,
    *[
        OUTPUT_DIR / f"{name}{suffix}.{ext}"
        for name in STRESS_REGRESSION_TABLES + CRISIS_REGIME_OUTPUTS
        for suffix in ("", "_ext")
        for ext in ("csv", "tex")
    ],
    *[OUTPUT_DIR / f"stress_regression{suffix}.png" for suffix in ("", "_ext")],
    OUTPUT_DIR / "crisis_regime_r2oos.png",
    *[
        OUTPUT_DIR / f"{name}.{ext}"
        for name in (
            "stress_regression_both",
            "crisis_regime_drop_one_both",
            "crisis_regime_matched_both",
        )
        for ext in ("csv", "tex")
    ],
    *(EXTENSION_RESULT_OUTPUTS if BBT_EXT_AVAILABLE else []),
]


# The interactive charts of the ChartBook site (chartbook.toml [charts])
CHART_FILES = [
    OUTPUT_DIR / f"{name}.html"
    for name in (
        "excess_returns",
        "yield_gap_liu_wu_gsw",
        "r2oos_vs_published",
        "r2oos_by_window",
        "drawdown_2022",
        "credit_stress_indicator",
    )
]


def task_charts():
    """Interactive charts and their dataframes for the ChartBook site"""
    return {
        "actions": ["python ./src/charts.py"],
        "targets": [
            DATA_DIR / "yield_curve_comparison.parquet",
            DATA_DIR / "r2oos_comparison.parquet",
            DATA_DIR / "r2oos_by_window.parquet",
            DATA_DIR / "drawdown_2022_forecasts.parquet",
            DATA_DIR / "credit_stress_indicator.parquet",
            *CHART_FILES,
        ],
        "file_dep": [
            "./src/charts.py",
            DATA_DIR / "liu_wu_yields.parquet",
            DATA_DIR / "fed_yield_curve.parquet",
            DATA_DIR / "crisis_measure.parquet",
            *BBT_DATASET,
            OUTPUT_DIR / "r2oos_vs_paper.csv",
            OUTPUT_DIR / "r2oos_vs_paper_lookahead.csv",
            OUTPUT_DIR / "sample_comparison_r2oos.csv",
            OUTPUT_DIR / "drawdown_2022_r2oos.csv",
            OUTPUT_DIR / "drawdown_2022_forecasts.csv",
        ],
        "clean": True,
    }


def task_report_numbers():
    """Every number quoted in the text of the report, as LaTeX macros"""
    return {
        "actions": ["python ./src/report_numbers.py"],
        "targets": [OUTPUT_DIR / "report_numbers.tex"],
        "file_dep": ["./src/report_numbers.py", "./src/drawdown_2022.py", "./src/settings.py",
                     *OUTPUT_FILES],
        "clean": True,
    }


def task_run_pytest():
    """Unit tests, and the replication tests against the published tables"""
    test_output = OUTPUT_DIR / "pytest_results.xml"

    def run_pytest():
        import subprocess

        # The interpreter running doit (the uv environment under `uv run doit`)
        result = subprocess.run(
            [sys.executable, "-m", "pytest", f"--junitxml={test_output}"], check=False
        )
        if result.returncode != 0:
            # Remove the XML so doit won't consider the target up-to-date
            Path(test_output).unlink(missing_ok=True)
            raise RuntimeError(f"pytest failed with exit code {result.returncode}")

    return {
        "actions": [run_pytest],
        "targets": [test_output],
        "file_dep": [*Path("./src").glob("*.py"), *OUTPUT_FILES],
        "clean": True,
        "verbosity": 2,
    }


# One notebook per deliverable. Each reads the pipeline's outputs and quotes
# its numbers from report_numbers.numbers(), as the LaTeX report does.
NOTEBOOK_DEPS = [
    *BBT_DATASET,
    *OUTPUT_FILES,
    OUTPUT_DIR / "report_numbers.tex",
    "./src/notebook_helpers.py",
    "./src/report_numbers.py",
]
notebook_tasks = {
    f"{name}.ipynb.py": {
        "path": f"./src/{name}.ipynb.py",
        "file_dep": NOTEBOOK_DEPS,
        "targets": [],
    }
    for name in (
        "01_data_panel",
        "02_out_of_sample_r2",
        "03_economic_value",
        "04_variable_importance",
        "05_reconciliation",
        "06_update_through_2024",
        "07_credit_stress_extension",
    )
}


# fmt: off
def task_run_notebooks():
    """Execute the notebooks and export them to HTML in OUTPUT_DIR"""
    for notebook in notebook_tasks:
        pyfile_path = Path(notebook_tasks[notebook]["path"])
        notebook_path = pyfile_path.with_suffix("")  # strips .py, leaves .ipynb
        notebook_name = notebook_path.stem
        yield {
            "name": notebook,
            "actions": [
                jupytext_to_notebook(pyfile_path, notebook_path),
                jupyter_execute_notebook(notebook_path),
                jupyter_to_html(notebook_path),
                mv(notebook_path, OUTPUT_DIR),
            ],
            "file_dep": [
                pyfile_path,
                *notebook_tasks[notebook]["file_dep"],
            ],
            "targets": [
                OUTPUT_DIR / f"{notebook_name}.html",
                OUTPUT_DIR / f"{notebook_name}.ipynb",
                *notebook_tasks[notebook]["targets"],
            ],
            "clean": True,
        }
# fmt: on


def compile_report(tex="./reports/bbt_report.tex"):
    """doit action: build the PDF with latexmk, or skip with a warning.

    LaTeX is the one tool uv cannot install. Without it, the rest of the
    pipeline (tables, figures, tests, notebook, site) still runs, and this
    task runs again on the next `doit` because its PDF is missing.
    """
    import subprocess

    latexmk = shutil.which("latexmk")
    if latexmk is None:
        print(
            "WARNING: latexmk was not found, so the PDF report was not built.\n"
            "Install a TeX distribution (MacTeX on macOS, TeX Live on Linux, "
            "MiKTeX or TeX Live on Windows), then run: uv run doit compile_latex_docs",
            flush=True,
        )
        return
    subprocess.run([latexmk, "-pdf", "-halt-on-error", "-cd", tex], check=True)
    subprocess.run([latexmk, "-pdf", "-halt-on-error", "-c", "-cd", tex], check=True)


def task_compile_latex_docs():
    """Compile the replication report (reports/bbt_report.tex) to PDF"""
    return {
        "actions": [compile_report],
        "targets": ["./reports/bbt_report.pdf"],
        "file_dep": [
            "./reports/bbt_report.tex",
            "./reports/bibliography.bib",
            OUTPUT_DIR / "report_numbers.tex",
            *OUTPUT_FILES,
        ],
        "clean": True,
        "verbosity": 2,  # show the warning if LaTeX is missing
    }


# The site shows the extension's pre-registration as a page. ChartBook reads no
# file outside the site folder, so the build copies it in (the copy is
# gitignored; docs_src/CRISIS_PREREG.md stays the committed version).
PREREG = Path("./docs_src/CRISIS_PREREG.md")
PREREG_PAGE = Path("./docs_src/site/project_overview/crisis_prereg.md")


def copy_prereg():
    PREREG_PAGE.write_text(PREREG.read_text())


def task_build_chartbook_site():
    """Build the ChartBook site into ./docs (published to GitHub Pages by CI)"""
    notebook_scripts = [Path(nb["path"]) for nb in notebook_tasks.values()]
    # The executed notebooks the site renders (targets of run_notebooks)
    executed = [OUTPUT_DIR / Path(nb).with_suffix("").name for nb in notebook_tasks]
    site_pages = [p for p in Path("./docs_src").rglob("*.md") if p != PREREG_PAGE]
    return {
        "actions": [copy_prereg, "chartbook docs build -f"],
        "targets": ["./docs/index.html"],
        "file_dep": [
            "./README.md",
            "./chartbook.toml",
            *site_pages,
            *notebook_scripts,
            *executed,
            *OUTPUT_FILES,
            *CHART_FILES,
        ],
        "task_dep": ["run_notebooks"],
        "clean": True,
    }
