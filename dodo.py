"""Run or update the project. This file uses the `doit` Python package. It works
like a Makefile, but is Python-based

"""

#######################################
## Configuration and Helpers for PyDoit
#######################################
## Make sure the src folder is in the path
import sys

sys.path.insert(1, "./src/")

import shutil
from os import environ
from pathlib import Path

from settings import config

DOIT_CONFIG = {"backend": "sqlite3", "dep_file": "./.doit-db.sqlite"}


BASE_DIR = config("BASE_DIR")
DATA_DIR = config("DATA_DIR")
MANUAL_DATA_DIR = config("MANUAL_DATA_DIR")
OUTPUT_DIR = config("OUTPUT_DIR")
OS_TYPE = config("OS_TYPE")
USER = config("USER")

## Helpers for handling Jupyter Notebook tasks
environ["PYDEVD_DISABLE_FILE_VALIDATION"] = "1"

# fmt: off
## Helper functions for automatic execution of Jupyter notebooks
def jupyter_execute_notebook(notebook_path):
    return f"jupyter nbconvert --execute --to notebook --ClearMetadataPreprocessor.enabled=True --inplace {notebook_path}"
def jupyter_to_html(notebook_path, output_dir=OUTPUT_DIR):
    return f"jupyter nbconvert --to html --output-dir={output_dir} {notebook_path}"
def jupyter_to_md(notebook_path, output_dir=OUTPUT_DIR):
    """Requires jupytext"""
    return f"jupytext --to markdown --output-dir={output_dir} {notebook_path}"
def jupyter_clear_output(notebook_path):
    """Clear the output of a notebook"""
    return f"jupyter nbconvert --ClearOutputPreprocessor.enabled=True --ClearMetadataPreprocessor.enabled=True --inplace {notebook_path}"
# fmt: on


def mv(from_path, to_path):
    """Move a file to a folder"""
    from_path = Path(from_path)
    to_path = Path(to_path)
    to_path.mkdir(parents=True, exist_ok=True)
    if OS_TYPE == "nix":
        command = f"mv {from_path} {to_path}"
    else:
        command = f"move {from_path} {to_path}"
    return command


def copy_file(origin_path, destination_path, mkdir=True):
    """Create a Python action for copying a file."""

    def _copy_file():
        origin = Path(origin_path)
        dest = Path(destination_path)
        if mkdir:
            dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origin, dest)

    return _copy_file


##################################
## Begin rest of PyDoit tasks here
##################################


def task_config():
    """Create empty directories for data and output if they don't exist"""
    return {
        "actions": ["python ./src/settings.py"],
        "targets": [DATA_DIR, OUTPUT_DIR],
        "file_dep": ["./src/settings.py"],
        "clean": [],
    }


def task_pull():
    """Pull data from external sources"""
    yield {
        "name": "fred",
        "doc": "Pull data from FRED",
        "actions": [
            "python ./src/settings.py",
            "python ./src/pull_fred.py",
        ],
        "targets": [DATA_DIR / "fred.parquet"],
        "file_dep": ["./src/settings.py", "./src/pull_fred.py"],
        "clean": [],
    }
    yield {
        "name": "ofr",
        "doc": "Pull data from OFR API",
        "actions": [
            "python ./src/settings.py",
            "python ./src/pull_ofr_api_data.py",
        ],
        "targets": [DATA_DIR / "ofr_public_repo_data.parquet"],
        "file_dep": ["./src/settings.py", "./src/pull_ofr_api_data.py"],
        "clean": [],
    }
    yield {
        "name": "crsp_stock",
        "doc": "Pull CRSP stock data from WRDS",
        "actions": [
            "python ./src/settings.py",
            "python ./src/pull_CRSP_stock.py",
        ],
        "targets": [DATA_DIR / "CRSP_monthly_stock.parquet"],
        "file_dep": ["./src/settings.py", "./src/pull_CRSP_stock.py"],
        "clean": [],
    }
    yield {
        "name": "crsp_compustat",
        "doc": "Pull CRSP Compustat data from WRDS",
        "actions": [
            "python ./src/settings.py",
            "python ./src/pull_CRSP_Compustat.py",
        ],
        "targets": [DATA_DIR / "CRSP_Compustat.parquet"],
        "file_dep": ["./src/settings.py", "./src/pull_CRSP_Compustat.py"],
        "clean": [],
    }


##################################################################
## Replication of Bianchi, Buchner, and Tamoni (2021)
##################################################################
# `doit` with no arguments runs only the replication (DOIT_CONFIG below). The
# template's example tasks (CRSP pulls from WRDS, repo-rate charts, example
# notebooks, LaTeX examples) can still be run by name.

from bbt_models import sklearn_models
from bbt_nn import NN_SPECS

BBT_SKLEARN_MODELS = list(sklearn_models())
BBT_NN_MODELS = list(NN_SPECS)
BBT_ALL_MODELS = BBT_SKLEARN_MODELS + BBT_NN_MODELS
BBT_DATASET = [
    DATA_DIR / f
    for f in [
        "bbt_forward_rates.parquet",
        "bbt_macro.parquet",
        "bbt_excess_returns.parquet",
        "bbt_macro_groups.parquet",
    ]
]
BBT_LOOKAHEAD_FLAG = "--BBT_NO_LOOKAHEAD=False"
# Timing runs: (doit sub-task suffix, CLI flag, forecast dir, output suffix)
BBT_TIMINGS = [
    ("", "", "oos_forecasts", ""),
    ("_lookahead", BBT_LOOKAHEAD_FLAG, "oos_forecasts_lookahead", "_lookahead"),
]
DOIT_CONFIG["default_tasks"] = [
    "pull_bbt",
    "build_bbt_dataset",
    "data_summary",
    "forecast_oos",
    "evaluate_oos",
    "portfolio",
    "variable_importance",
    "reconciliation",
]


def task_pull_bbt():
    """Pull Liu-Wu and GSW yields, the FRED-MD macro panel, and USREC"""
    yield {
        "name": "liu_wu_yields",
        "doc": "Liu and Wu (2021) zero-coupon yields (used in the paper)",
        "actions": ["python ./src/settings.py", "python ./src/load_liu_wu.py"],
        "targets": [DATA_DIR / "liu_wu_yields.parquet"],
        "file_dep": ["./src/settings.py", "./src/load_liu_wu.py"],
        "clean": [],
    }
    yield {
        "name": "gsw_yields",
        "doc": "Gurkaynak, Sack, and Wright (2007) yield curve (robustness)",
        "actions": ["python ./src/settings.py", "python ./src/load_fed_yield_curve.py"],
        "targets": [DATA_DIR / "fed_yield_curve.parquet"],
        "file_dep": ["./src/settings.py", "./src/load_fed_yield_curve.py"],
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


def task_build_bbt_dataset():
    """Forward rates, excess returns, and transformed macro predictors"""
    return {
        "actions": ["python ./src/build_bbt_dataset.py"],
        "targets": BBT_DATASET,
        "file_dep": [
            "./src/build_bbt_dataset.py",
            DATA_DIR / "liu_wu_yields.parquet",
            DATA_DIR / "fred_md_raw.parquet",
            DATA_DIR / "fred_md_tcodes.parquet",
        ],
        "clean": True,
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
                "clean": True,
                "verbosity": 2,
            }


def _forecast_deps(fdir):
    return [DATA_DIR / fdir / f"{m}.parquet" for m in BBT_ALL_MODELS]


def task_evaluate_oos():
    """Tables 1/R1 and 2/R2 (R2OOS) and Figure R1, for both timings"""
    for suffix, flag, fdir, out in BBT_TIMINGS:
        yield {
            "name": f"r2oos{suffix}",
            "actions": [f"python ./src/evaluate_oos.py {flag}"],
            "targets": [
                OUTPUT_DIR / f"table1_r2oos{out}.csv",
                OUTPUT_DIR / f"table2_r2oos{out}.csv",
                OUTPUT_DIR / f"table1_r2oos{out}.tex",
                OUTPUT_DIR / f"table2_r2oos{out}.tex",
                OUTPUT_DIR / f"r2oos_vs_paper{out}.csv",
                OUTPUT_DIR / f"figure_r1_sse{out}.png",
            ],
            "file_dep": ["./src/evaluate_oos.py", "./src/paper_tables.py",
                         *_forecast_deps(fdir)],
            "clean": True,
            "verbosity": 2,
        }


def task_portfolio():
    """Table 5 / R3 Panel A (mean-variance CER) and Table 6 (Sharpe ratios)"""
    for suffix, flag, fdir, out in BBT_TIMINGS:
        yield {
            "name": f"cer{suffix}",
            "actions": [f"python ./src/portfolio.py {flag}"],
            "targets": [
                OUTPUT_DIR / f"table5_cer{out}.csv",
                OUTPUT_DIR / f"table5_cer_corrigendum{out}.csv",
                OUTPUT_DIR / f"table6_sharpe{out}.csv",
            ],
            "file_dep": ["./src/portfolio.py", "./src/paper_tables.py",
                         DATA_DIR / "usrec.parquet", *_forecast_deps(fdir)],
            "clean": True,
            "verbosity": 2,
        }


def task_variable_importance():
    """Figure 5: gradient-based importance of the macro variables"""
    for suffix, flag, fdir, out in BBT_TIMINGS:
        yield {
            "name": f"figure5{suffix}",
            "actions": [f"python ./src/variable_importance.py {flag}"],
            "targets": [OUTPUT_DIR / f"figure5_variable_importance{out}.png"],
            "file_dep": ["./src/variable_importance.py",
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


def task_summary_stats():
    """Generate summary statistics tables"""
    file_dep = ["./src/example_table.py"]
    file_output = [
        "example_table.tex",
        "pandas_to_latex_simple_table1.tex",
    ]
    targets = [OUTPUT_DIR / file for file in file_output]

    return {
        "actions": [
            "python ./src/example_table.py",
            "python ./src/pandas_to_latex_demo.py",
        ],
        "targets": targets,
        "file_dep": file_dep,
        "clean": True,
    }


def task_example_plot():
    """Example plots"""
    file_dep = [Path("./src") / file for file in ["example_plot.py", "pull_fred.py"]]
    file_output = ["example_plot.png"]
    targets = [OUTPUT_DIR / file for file in file_output]

    return {
        "actions": [
            "python ./src/example_plot.py",
        ],
        "targets": targets,
        "file_dep": file_dep,
        "clean": True,
    }


def task_chart_repo_rates():
    """Example charts for Chartbook"""
    file_dep = [
        "./src/pull_fred.py",
        "./src/chart_relative_repo_rates.py",
    ]
    targets = [
        DATA_DIR / "repo_public.parquet",
        DATA_DIR / "repo_public.xlsx",
        DATA_DIR / "repo_public_relative_fed.parquet",
        DATA_DIR / "repo_public_relative_fed.xlsx",
        OUTPUT_DIR / "repo_rates.html",
        OUTPUT_DIR / "repo_rates_normalized.html",
        OUTPUT_DIR / "repo_rates_normalized_w_balance_sheet.html",
    ]

    return {
        "actions": [
            "python ./src/chart_relative_repo_rates.py",
        ],
        "targets": targets,
        "file_dep": file_dep,
        "clean": True,
    }


notebook_tasks = {
    "01_example_notebook_interactive.ipynb.py": {
        "path": "./src/01_example_notebook_interactive.ipynb.py",
        "file_dep": [],
        "targets": [],
    },
    "02_example_with_dependencies.ipynb.py": {
        "path": "./src/02_example_with_dependencies.ipynb.py",
        "file_dep": ["./src/pull_fred.py"],
        "targets": [OUTPUT_DIR / "GDP_graph.png"],
    },
    "03_public_repo_summary_charts.ipynb.py": {
        "path": "./src/03_public_repo_summary_charts.ipynb.py",
        "file_dep": [
            "./src/pull_fred.py",
            "./src/pull_ofr_api_data.py",
            "./src/pull_public_repo_data.py",
        ],
        "targets": [
            OUTPUT_DIR / "repo_rate_spikes_and_relative_reserves_levels.png",
            OUTPUT_DIR / "rates_relative_to_midpoint.png",
        ],
    },
}


# fmt: off
def task_run_notebooks():
    """Preps the notebooks for presentation format.
    Execute notebooks if the script version of it has been changed.
    """
    for notebook in notebook_tasks.keys():
        pyfile_path = Path(notebook_tasks[notebook]["path"])
        notebook_path = pyfile_path.with_suffix("")  # strips .py, leaves .ipynb
        notebook_name = notebook_path.stem  # e.g. "01_example_notebook_interactive"
        yield {
            "name": notebook,
            "actions": [
                """python -c "import sys; from datetime import datetime; print(f'Start """ + notebook + """: {datetime.now()}', file=sys.stderr)" """,
                f"jupytext --to notebook --output {notebook_path} {pyfile_path}",
                jupyter_execute_notebook(notebook_path),
                jupyter_to_html(notebook_path),
                mv(notebook_path, OUTPUT_DIR),
                """python -c "import sys; from datetime import datetime; print(f'End """ + notebook + """: {datetime.now()}', file=sys.stderr)" """,
            ],
            "file_dep": [
                pyfile_path,
                *notebook_tasks[notebook]["file_dep"],
            ],
            "targets": [
                OUTPUT_DIR / f"{notebook_name}.html",
                *notebook_tasks[notebook]["targets"],
            ],
            "clean": True,
        }
# fmt: on

###############################################################
## Task below is for LaTeX compilation
###############################################################


def task_compile_latex_docs():
    """Compile the LaTeX documents to PDFs"""
    file_dep = [
        "./reports/report_example.tex",
        "./reports/my_article_header.sty",
        "./reports/slides_example.tex",
        "./reports/my_beamer_header.sty",
        "./reports/my_common_header.sty",
        "./reports/report_simple_example.tex",
        "./reports/slides_simple_example.tex",
        # Generated inputs. The reports typeset a placeholder for a missing one
        # instead of failing, so list them here to have doit build them first.
        OUTPUT_DIR / "example_plot.png",
        OUTPUT_DIR / "example_table.tex",
        OUTPUT_DIR / "pandas_to_latex_simple_table1.tex",
    ]
    targets = [
        "./reports/report_example.pdf",
        "./reports/slides_example.pdf",
        "./reports/report_simple_example.pdf",
        "./reports/slides_simple_example.pdf",
    ]

    return {
        "actions": [
            # My custom LaTeX templates
            "latexmk -xelatex -halt-on-error -cd ./reports/report_example.tex",  # Compile
            "latexmk -xelatex -halt-on-error -c -cd ./reports/report_example.tex",  # Clean
            "latexmk -xelatex -halt-on-error -cd ./reports/slides_example.tex",  # Compile
            "latexmk -xelatex -halt-on-error -c -cd ./reports/slides_example.tex",  # Clean
            # Simple templates based on small adjustments to Overleaf templates
            "latexmk -xelatex -halt-on-error -cd ./reports/report_simple_example.tex",  # Compile
            "latexmk -xelatex -halt-on-error -c -cd ./reports/report_simple_example.tex",  # Clean
            "latexmk -xelatex -halt-on-error -cd ./reports/slides_simple_example.tex",  # Compile
            "latexmk -xelatex -halt-on-error -c -cd ./reports/slides_simple_example.tex",  # Clean
        ],
        "targets": targets,
        "file_dep": file_dep,
        "clean": True,
    }

sphinx_targets = [
    "./docs/index.html",
]


def task_build_chartbook_site():
    """Compile Sphinx Docs"""
    notebook_scripts = [
        Path(notebook_tasks[notebook]["path"])
        for notebook in notebook_tasks.keys()
    ]
    file_dep = [
        "./README.md",
        "./chartbook.toml",
        *notebook_scripts,
    ]

    return {
        "actions": [
            "chartbook docs build -f",
        ],  # Use docs as build destination
        "targets": sphinx_targets,
        "file_dep": file_dep,
        "task_dep": [
            "run_notebooks",
        ],
        "clean": True,
    }


def task_run_pytest():
    """Run pytest and save results to OUTPUT_DIR"""
    src_py_files = list(Path("./src").glob("*.py"))
    test_output = OUTPUT_DIR / "pytest_results.xml"

    def run_pytest():
        import subprocess

        result = subprocess.run(
            ["pytest", f"--junitxml={test_output}"],
        )
        if result.returncode != 0:
            # Remove the XML so doit won't consider the target up-to-date
            Path(test_output).unlink(missing_ok=True)
            raise RuntimeError(f"pytest failed with exit code {result.returncode}")

    return {
        "actions": [run_pytest],
        "targets": [test_output],
        "file_dep": src_py_files,
        "clean": True,
        "verbosity": 2,
    }
