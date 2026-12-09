"""
Crisis Test 1: forecast performance during credit stress vs. normal months (issue #14).

Does the neural-network ensemble's edge over the linear benchmark hold during
credit stress? This module splits the existing out-of-sample forecasts by the
credit-stress flag from #13 and computes R2OOS in each group. Nothing is
retrained or retuned.

Pre-registered setup (``docs_src/CRISIS_PREREG.md``, section 3):

- Models: the corrigendum Table R2 equal-weight combination of the neural
  networks (``NNavgEW_macro``) and the linear forward-rate benchmark
  (``PCA10_fwd``: OLS on all ten forward rates), from the cached forecasts.
- Split: the flag at the forecast origin t labels the forecast made at t
  (the same convention as ``table6()`` in ``portfolio.py``). The flag is read
  from ``DATA_DIR/crisis_measure.parquet`` and never recomputed here.
- Statistic: R2OOS against the historical mean (``r2_oos()`` from
  ``evaluate_oos.py``), for each maturity and the equal-weighted portfolio,
  on the same realized dates for both models.
- Every number is reported with its month count and the number of separate
  stress runs.
- Fragility check: drop one stress run at a time and recompute.
- Robustness splits (from 1990): VIX above 30, and the safe-haven regime.
- Matched information sets (a robustness check added after the pre-registered
  run): the forward-rate-only network combination (``NNavgEW_fwd``) against
  the same benchmark, so both models use forward rates only.

The pre-registration requires the neural-net replication gap (#7) to be
closed or explained first. #7 was closed with a written explanation (README,
known gap 1), so the ``doit`` tasks ``crisis_regimes`` and
``crisis_regimes_ext`` now run it.

Outputs (``OUTPUT_DIR``):

- ``crisis_regime_r2oos.csv/.tex``: R2OOS (percent) by split, regime and model,
  with month and run counts.
- ``crisis_regime_drop_one.csv/.tex``: equal-weighted portfolio R2OOS in
  stress months, dropping one stress run at a time.
- ``crisis_regime_matched.csv/.tex`` and
  ``crisis_regime_drop_one_matched.csv/.tex``: the same two tables for the
  matched-information pair (``MATCHED_MODELS``).
With ``--both-samples``, after both samples have run, it builds the report's
outputs that cover both:

- ``crisis_regime_r2oos.png``: equal-weighted portfolio R2OOS by regime for
  each split, one row per sample.
- ``crisis_regime_drop_one_both.csv/.tex``: the drop-one table of both samples.
- ``crisis_regime_matched_both.csv/.tex``: the matched-information R2OOS of
  both samples, stress and normal months for every split.

With ``--BBT_SAMPLE=extended`` it splits the extended sample's forecasts
(origins through 2024-12, from the committed extension cache) and every output
file name ends in ``_ext``, so the paper-sample results are never overwritten:

    python src/calc_crisis_regimes.py                         # 1989-2017
    python src/calc_crisis_regimes.py --BBT_SAMPLE=extended   # 1989-2024
    python src/calc_crisis_regimes.py --both-samples          # the report's figure and drop-one table
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from calc_crisis_measure import find_flagged_runs, latex_frame
from evaluate_oos import build_common_sample, r2_oos
from settings import config

DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))
SAMPLE_SUFFIX = config("BBT_SAMPLE_SUFFIX")  # "" for the paper sample, "_ext" for the extension

# Pre-registered models (cached forecast names) and the benchmark R2OOS is measured against
MODELS = {"Network combination": "NNavgEW_macro",  # corrigendum Table R2, equal weight across all networks
          "PCA(10)": "PCA10_fwd"}  # linear forward-rate benchmark: OLS on all ten forward rates
BENCHMARK = "HistoricalMean"

# Robustness check, not pre-registered: the pre-registered pair differs in information set (the networks also see
# macro data), so the same split is repeated with the forward-rate-only networks (corrigendum Table R1) against the
# same linear benchmark. Both then use forward rates only, and the comparison isolates the model, not the inputs.
MATCHED_MODELS = {"Network combination (forward rates)": "NNavgEW_fwd",  # corrigendum Table R1, equal weight
                  "PCA(10)": "PCA10_fwd"}

# Splits: column of crisis_measure.parquet -> label. The first is the main test.
SPLITS = {"credit_stress_flag": "Credit stress (main)",
          "vix_stress_flag": "VIX > 30 (from 1990)",
          "safe_haven_regime": "Safe-haven regime (from 1993)"}
MAIN_SPLIT = "credit_stress_flag"

# Panel titles in the Test 1 figure, by split label (the tables keep the split labels)
PANEL_TITLES = {"Credit stress (main)": "Credit Stress (Main Specification)",
                "VIX > 30 (from 1990)": "Elevated Equity Market Volatility (VIX > 30)",
                "Safe-haven regime (from 1993)": "Treasury Safe-Haven Regime"}
SAMPLE_LABELS = {"": "1989:01–2017:12", "_ext": "1989:01–2024:12"}  # as in the report's tables

# Notes printed under each LaTeX table
TABLE_NOTES = {"crisis_regime_r2oos": ("R2OOS in percent against the historical mean, on the same realized dates "
                                       "for both models. Each forecast is labeled by the flag at its origin month. "
                                       "Months where a split has no data (VIX before 1990, the safe-haven score "
                                       "before 1993) are left out of that split. Runs are separate stretches of "
                                       "consecutive flagged months; with this few runs, the results are robustness "
                                       "evidence, not proof of regime dependence."),
               "crisis_regime_drop_one": ("Equal-weighted portfolio R2OOS (percent) in credit-stress months, "
                                          "leaving out one stress run at a time. If one run drives the result, "
                                          "the gap changes sign or shrinks sharply when that run is left out.")}


########################################################
## Sample and labels
########################################################
def label_origins(origins, regime_flag):
    """
    Label each forecast origin with the flag in that month.

    The flag at t is known at the end of month t, when the forecast is made,
    so the forecast made at t takes the flag at t, not the flag when the
    return is realized (t + 12).

    Args:
        origins (pd.DatetimeIndex): Forecast origins (month-end).
        regime_flag (pd.Series): Monthly flag (True, False or NA), month-end dates.

    Returns:
        pd.Series: Flag at each origin; NA where the flag has no data.
    """
    regime_flag = regime_flag.copy()
    regime_flag.index = pd.DatetimeIndex(regime_flag.index).as_unit(origins.unit)
    return regime_flag.reindex(origins).astype("boolean")


########################################################
## R2OOS by regime
########################################################
def r2_by_model(sample, origins):
    """
    R2OOS (percent) of every model on a subset of origins.

    Args:
        sample (dict of pd.DataFrame): Output of ``evaluate_oos.build_common_sample``.
        origins (pd.DatetimeIndex): Origins to score.

    Returns:
        dict: Model label -> pd.Series of R2OOS by column (maturities and EW).
    """
    realized, benchmark = sample["realized"].loc[origins], sample["benchmark"].loc[origins]
    model_labels = [key for key in sample if key not in ("realized", "benchmark")]
    r2 = {}
    for label in model_labels:
        forecast = sample[label].loc[origins]
        r2[label] = pd.Series({column: 100 * r2_oos(realized[column], forecast[column], benchmark[column])
                               for column in realized.columns})
    return r2


def r2_by_regime(sample, labels):
    """
    R2OOS of every model in flagged months, other months and all labeled months.

    Args:
        sample (dict of pd.DataFrame): Output of ``evaluate_oos.build_common_sample``.
        labels (pd.Series): Flag at each origin (output of ``label_origins``).

    Returns:
        pd.DataFrame: One row per (regime, model) with R2OOS for each maturity
            and EW, the number of months, and the number of separate stress runs.
    """
    labeled = labels.dropna().astype(bool)
    regimes = {"Stress": labeled.index[labeled.to_numpy()],
               "Normal": labeled.index[~labeled.to_numpy()],
               "All labeled months": labeled.index}
    n_runs = len(find_flagged_runs(labeled))
    rows = []
    for regime, origins in regimes.items():
        for model, r2 in r2_by_model(sample, origins).items():
            rows.append({"regime": regime, "model": model, **r2.to_dict(),
                         "months": len(origins), "stress runs": n_runs if regime != "Normal" else np.nan})
    return pd.DataFrame(rows).set_index(["regime", "model"])


def r2_dropping_each_run(sample, labels, column="EW"):
    """
    R2OOS in stress months, leaving out one stress run at a time.

    Args:
        sample (dict of pd.DataFrame): Output of ``evaluate_oos.build_common_sample``.
        labels (pd.Series): Flag at each origin (output of ``label_origins``).
        column (str): Maturity or ``"EW"``.

    Returns:
        pd.DataFrame: One row for no run dropped, then one per stress run, with
            each model's R2OOS in the remaining stress months, the gap between
            the first two models, and the months left.
    """
    stress = labels.fillna(False).astype(bool)
    runs = [("None", None, None)] + [(f"{first:%Y-%m} to {last:%Y-%m}", first, last)
                                     for first, last in find_flagged_runs(stress)]
    model_labels = [key for key in sample if key not in ("realized", "benchmark")]
    rows = []
    for name, first, last in runs:
        kept = stress.copy()
        if first is not None:
            kept.loc[first:last] = False
        origins = kept.index[kept.to_numpy()]
        r2 = {model: values[column] for model, values in r2_by_model(sample, origins).items()}
        rows.append({"run dropped": name, **r2,
                     f"{model_labels[0]} minus {model_labels[1]}": r2[model_labels[0]] - r2[model_labels[1]],
                     "stress months left": len(origins)})
    return pd.DataFrame(rows).set_index("run dropped")


########################################################
## Figure and output
########################################################
def plot_regime_r2(regime_tables, path, column="EW"):
    """
    Bar chart of R2OOS by regime and model: one row of panels per sample, one panel per split.

    Rows are labelled "(a)", "(b)", ... in order, and the models share one legend, centred below the last row. The figure has no
    titles beyond that: like the replication figures, it is described by its caption in the report.

    Args:
        regime_tables (dict): Sample label -> R2OOS table indexed by (split, regime, model), as saved by ``main``.
        path (Path): Where to save the PNG.
        column (str): Maturity or ``"EW"`` to plot.

    Returns:
        None
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    first_table = next(iter(regime_tables.values()))
    splits = list(first_table.index.get_level_values("split").unique())
    models = list(first_table.index.get_level_values("model").unique())
    regimes = ["Stress", "Normal"]
    colors = ["tab:blue", "dimgray"]
    bar_width = 0.8 / len(models)
    n_rows = len(regime_tables)

    legend_height = 0.35  # inches, a strip under the last row for the shared legend
    fig = plt.figure(figsize=(11, 4.1 * n_rows + legend_height))
    *rows, legend_fig = fig.subfigures(n_rows + 1, 1, height_ratios=[4.1] * n_rows + [legend_height])
    for letter, row_fig, table in zip("abcdefgh", rows, regime_tables.values()):
        row_axes = row_fig.subplots(1, len(splits), sharey=True)
        row_fig.subplots_adjust(left=0.08, right=0.98, top=0.82, bottom=0.17, wspace=0.08)
        row_fig.suptitle(f"({letter})", x=0.08, y=0.97, ha="left", va="top", fontsize=11)  # the caption names it
        for ax, split in zip(row_axes, splits):
            for i, (model, color) in enumerate(zip(models, colors)):
                values = [table.loc[(split, regime, model), column] for regime in regimes]
                positions = np.arange(len(regimes)) + (i - (len(models) - 1) / 2) * bar_width
                ax.bar(positions, values, width=bar_width, color=color, label=model)
            months = [int(table.loc[(split, regime, models[0]), "months"]) for regime in regimes]
            ax.set_xticks(np.arange(len(regimes)), [f"{regime}\n({n} months)" for regime, n in zip(regimes, months)])
            ax.axhline(0, color="black", lw=0.8)
            ax.set_title(PANEL_TITLES.get(split, split), loc="center", fontsize=10)
            ax.grid(axis="y", alpha=0.3)
        row_axes[0].set_ylabel("Out-of-sample R² (%)")
    handles, labels = row_axes[0].get_legend_handles_labels()
    # One legend for the whole figure, centred under the last row
    legend_fig.legend(handles, labels, loc="center", ncol=len(models), frameon=False, fontsize=9.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def drop_one_both_samples(drop_one_tables):
    """
    Stack the drop-one tables of both samples into the report's table, one block of rows per sample.

    Args:
        drop_one_tables (dict): Sample label -> table from ``r2_dropping_each_run``, as saved by ``main``.

    Returns:
        pd.DataFrame: Indexed by (sample, episode excluded); stress months left, both models' R2OOS and the gap.

    >>> table = pd.DataFrame({"Network combination": [3.0, 5.0], "PCA(10)": [-160.0, -100.0],
    ...                       "Network combination minus PCA(10)": [163.0, 105.0], "stress months left": [32, 29]},
    ...                      index=pd.Index(["None", "2008-09 to 2009-01"], name="run dropped"))
    >>> drop_one_both_samples({"1989:01–2017:12": table}).index.tolist()
    [('1989:01–2017:12', 'None'), ('1989:01–2017:12', '2008:09–2009:01')]
    """
    blocks = {}
    for sample, table in drop_one_tables.items():
        models = [column for column in table.columns if column in MODELS or column in MATCHED_MODELS]
        gap = table.drop(columns=models + ["stress months left"]).iloc[:, 0]
        block = table[["stress months left", *models]].assign(**{"difference (pp)": gap})
        block = block.rename(columns={"stress months left": "stress months"})
        block.index = ["None" if run == "None" else run.replace("-", ":").replace(" to ", "–") for run in table.index]
        block.index.name = "episode excluded"
        blocks[sample] = block
    return pd.concat(blocks, names=["sample"])


def matched_both_samples(regime_tables, column="EW"):
    """
    Stack the matched-information R2OOS of both samples: stress and normal months for every split.

    Args:
        regime_tables (dict): Sample label -> table from ``r2_by_regime`` for ``MATCHED_MODELS``, indexed by
            (split, regime, model), as saved by ``main``.
        column (str): Maturity or ``"EW"``.

    Returns:
        pd.DataFrame: Indexed by (sample, split, regime); months, both models' R2OOS and the gap in pp.

    >>> nn, linear = MATCHED_MODELS
    >>> rows = [("Credit stress (main)", regime, model) for regime in ("Stress", "Normal", "All labeled months")
    ...         for model in (nn, linear)]
    >>> table = pd.DataFrame({"EW": [6.0, -160.0, 1.0, -36.0, 2.0, -50.0], "months": [32, 32, 316, 316, 348, 348]},
    ...                      index=pd.MultiIndex.from_tuples(rows, names=["split", "regime", "model"]))
    >>> out = matched_both_samples({"1989:01–2017:12": table})
    >>> out["difference (pp)"].tolist(), out.index.get_level_values("regime").tolist()
    ([166.0, 37.0], ['Stress', 'Normal'])
    """
    nn, linear = MATCHED_MODELS
    blocks = {}
    for sample, table in regime_tables.items():
        rows = []
        for split in table.index.get_level_values("split").unique():
            for regime in ("Stress", "Normal"):
                nn_r2, linear_r2 = table.loc[(split, regime, nn), column], table.loc[(split, regime, linear), column]
                rows.append({"split": split, "regime": regime, "months": int(table.loc[(split, regime, nn), "months"]),
                             nn: nn_r2, linear: linear_r2, "difference (pp)": nn_r2 - linear_r2})
        blocks[sample] = pd.DataFrame(rows).set_index(["split", "regime"])
    return pd.concat(blocks, names=["sample"])


def both_samples(column="EW"):
    """
    Build the report's Test 1 figure and drop-one table from the saved tables of both samples.

    Run after ``main`` has run on each sample, so both samples' ``crisis_regime_*`` CSV files exist.

    Args:
        column (str): Maturity or ``"EW"`` to plot.

    Returns:
        None
    """
    tables = {title: pd.read_csv(OUTPUT_DIR / f"crisis_regime_r2oos{suffix}.csv", index_col=[0, 1, 2])
              for suffix, title in SAMPLE_LABELS.items()}
    plot_regime_r2(tables, OUTPUT_DIR / "crisis_regime_r2oos.png", column)
    drop_one = {label: pd.read_csv(OUTPUT_DIR / f"crisis_regime_drop_one{suffix}.csv", index_col=0,
                                   keep_default_na=False)  # keep the "None" row's label as text
                for suffix, label in SAMPLE_LABELS.items()}
    save_table(drop_one_both_samples(drop_one), "crisis_regime_drop_one_both", float_format="%.1f")
    matched = {label: pd.read_csv(OUTPUT_DIR / f"crisis_regime_matched{suffix}.csv", index_col=[0, 1, 2])
               for suffix, label in SAMPLE_LABELS.items()}
    save_table(matched_both_samples(matched, column), "crisis_regime_matched_both", float_format="%.1f")


def save_table(table, name, float_format="%.2f"):
    """
    Save a table as CSV and LaTeX in ``OUTPUT_DIR``, with its note under the LaTeX table.

    Args:
        table (pd.DataFrame): Table to save.
        name (str): File name without extension or sample suffix; also the key in ``TABLE_NOTES``.
        float_format (str): Number format for the LaTeX file.

    Returns:
        None
    """
    table.to_csv(OUTPUT_DIR / f"{name}{SAMPLE_SUFFIX}.csv")
    frame, keep_index = latex_frame(table)  # one header row, as in the report's other tables
    latex = frame.to_latex(index=keep_index, float_format=float_format, na_rep="", escape=True)
    latex = re.sub(r"(?<= )-(?=\d)", "$-$", latex)  # a true minus sign on negative numbers, as in the report
    if name in TABLE_NOTES:  # a threeparttable, so the note wraps at the table's width
        note = TABLE_NOTES[name]
        notes = f"\\begin{{tablenotes}}\\footnotesize\n\\item \\textit{{Note:}} {note}\n\\end{{tablenotes}}\n"
        latex = f"\\begin{{threeparttable}}\n{latex}{notes}\\end{{threeparttable}}\n"
    (OUTPUT_DIR / f"{name}{SAMPLE_SUFFIX}.tex").write_text(latex)


def main():
    """
    Split the cached forecasts by each regime flag, compute R2OOS, and save the tables and figure.

    Args:
        None

    Returns:
        None
    """
    from build_bbt_dataset import load_dataset
    from evaluate_oos import add_combinations, load_forecasts

    forecasts = add_combinations(load_forecasts())
    realized = load_dataset()["excess_returns"]
    crisis_dataset = pd.read_parquet(DATA_DIR / "crisis_measure.parquet")
    sample = build_common_sample(forecasts, realized, MODELS)
    origins = sample["realized"].index
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. R2OOS by regime for the main split and the robustness splits
    regime_tables = {label: r2_by_regime(sample, label_origins(origins, crisis_dataset[column]))
                     for column, label in SPLITS.items()}
    regime_table = pd.concat(regime_tables, names=["split"])
    save_table(regime_table, "crisis_regime_r2oos")

    # 2. Does one stress run drive the result?
    drop_one_table = r2_dropping_each_run(sample, label_origins(origins, crisis_dataset[MAIN_SPLIT]))
    save_table(drop_one_table, "crisis_regime_drop_one")

    # 3. Robustness (not pre-registered): the same splits with matched information sets
    matched = build_common_sample(forecasts, realized, MATCHED_MODELS)
    matched_origins = matched["realized"].index
    matched_table = pd.concat({label: r2_by_regime(matched, label_origins(matched_origins, crisis_dataset[column]))
                               for column, label in SPLITS.items()}, names=["split"])
    save_table(matched_table, "crisis_regime_matched")
    matched_drop_one = r2_dropping_each_run(matched, label_origins(matched_origins, crisis_dataset[MAIN_SPLIT]))
    save_table(matched_drop_one, "crisis_regime_drop_one_matched")

    with pd.option_context("display.width", 200, "display.precision", 2):
        print(f"Origins {origins[0]:%Y-%m} to {origins[-1]:%Y-%m} ({len(origins)} months)")
        print(regime_table.to_string())
        print(drop_one_table.to_string())
        print("Matched information sets (robustness):")
        print(matched_table.to_string())


if __name__ == "__main__":
    if "--both-samples" in sys.argv:  # lower case, so settings.py leaves it alone
        both_samples()
    else:
        main()
