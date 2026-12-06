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

The pre-registration requires the neural-net replication gap (#7) to be
closed or explained first. #7 was closed with a written explanation (README,
known gap 1), so the ``doit`` tasks ``crisis_regimes`` and
``crisis_regimes_ext`` now run it.

Outputs (``OUTPUT_DIR``):

- ``crisis_regime_r2oos.csv/.tex``: R2OOS (percent) by split, regime and model,
  with month and run counts.
- ``crisis_regime_drop_one.csv/.tex``: equal-weighted portfolio R2OOS in
  stress months, dropping one stress run at a time.
- ``crisis_regime_r2oos.png``: equal-weighted portfolio R2OOS by regime for
  each split.

With ``--BBT_SAMPLE=extended`` it splits the extended sample's forecasts
(origins through 2024-12, from the committed extension cache) and every output
file name ends in ``_ext``, so the paper-sample results are never overwritten:

    python src/calc_crisis_regimes.py                         # 1989-2017
    python src/calc_crisis_regimes.py --BBT_SAMPLE=extended   # 1989-2024
"""

from pathlib import Path

import numpy as np
import pandas as pd

from calc_crisis_measure import find_flagged_runs
from evaluate_oos import build_common_sample, r2_oos
from settings import config

DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))
SAMPLE_SUFFIX = config("BBT_SAMPLE_SUFFIX")  # "" for the paper sample, "_ext" for the extension

# Pre-registered models (cached forecast names) and the benchmark R2OOS is measured against
MODELS = {"NN combination": "NNavgEW_macro",  # corrigendum Table R2, equal weight across all networks
          "Linear forward rates": "PCA10_fwd"}  # OLS on all ten forward rates
BENCHMARK = "HistoricalMean"

# Splits: column of crisis_measure.parquet -> label. The first is the main test.
SPLITS = {"credit_stress_flag": "Credit stress (main)",
          "vix_stress_flag": "VIX > 30 (from 1990)",
          "safe_haven_regime": "Safe-haven regime (from 1993)"}
MAIN_SPLIT = "credit_stress_flag"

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
def plot_regime_r2(regime_table, path, column="EW", period=""):
    """
    Bar chart of R2OOS by regime and model, one panel per split.

    Args:
        regime_table (pd.DataFrame): Output of ``main``'s combined table,
            indexed by (split, regime, model).
        path (Path): Where to save the PNG.
        column (str): Maturity or ``"EW"`` to plot.
        period (str): Forecast origins covered, shown in the subtitle (e.g. ``"1989-01 to 2017-12"``).

    Returns:
        None
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    splits = list(regime_table.index.get_level_values("split").unique())
    models = list(regime_table.index.get_level_values("model").unique())
    regimes = ["Stress", "Normal"]
    colors = ["tab:blue", "dimgray"]
    bar_width = 0.8 / len(models)

    fig, axes = plt.subplots(1, len(splits), figsize=(11, 4.6), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.68, bottom=0.18, wspace=0.08)
    fig.text(0.08, 0.96, "Out-of-Sample R² During Credit Stress and Normal Months",
             fontsize=13, fontweight="bold", va="top")
    origins_text = f", forecast origins {period}" if period else ""
    fig.text(0.08, 0.9, f"Equal-weighted bond portfolio, R² against the historical mean{origins_text}.\n"
                        "Each forecast is labeled by the flag at its origin month.",
             fontsize=10, style="italic", color="dimgray", va="top")
    for ax, split in zip(np.atleast_1d(axes), splits):
        for i, (model, color) in enumerate(zip(models, colors)):
            values = [regime_table.loc[(split, regime, model), column] for regime in regimes]
            positions = np.arange(len(regimes)) + (i - (len(models) - 1) / 2) * bar_width
            ax.bar(positions, values, width=bar_width, color=color, label=model)
        months = [int(regime_table.loc[(split, regime, models[0]), "months"]) for regime in regimes]
        ax.set_xticks(np.arange(len(regimes)), [f"{regime}\n({n} months)" for regime, n in zip(regimes, months)])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(split, loc="left", fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("R² out of sample (%)")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.075, 0.82), ncol=len(models), frameon=False,
               fontsize=9.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)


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
    latex = table.to_latex(float_format=float_format, na_rep="")
    if name in TABLE_NOTES:
        latex += f"\\par\\smallskip\n{{\\footnotesize \\textit{{Note:}} {TABLE_NOTES[name]}}}\n"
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

    plot_regime_r2(regime_table, OUTPUT_DIR / f"crisis_regime_r2oos{SAMPLE_SUFFIX}.png",
                   period=f"{origins[0]:%Y-%m} to {origins[-1]:%Y-%m}")

    with pd.option_context("display.width", 200, "display.precision", 2):
        print(f"Origins {origins[0]:%Y-%m} to {origins[-1]:%Y-%m} ({len(origins)} months)")
        print(regime_table.to_string())
        print(drop_one_table.to_string())


if __name__ == "__main__":
    main()
