"""
Crisis Test 2: does the credit-stress flag improve the linear forward-rate benchmark? (issue #15)

The stress-adjusted regression

    rx(t+12) = a + b'F(t) + g*Stress(t) + e

is estimated by ``forecast_oos.py`` with the same schedule and 12-month
training gap as every other model (``PCAFwdWithDummies`` and
``stress_models()`` in ``bbt_models.py``). This module scores the saved
forecasts.

Pre-registered comparisons (``docs_src/CRISIS_PREREG.md``, sections 4 and 5),
each an adjusted model against its null model (the same regression without
the flag):

- Main: PCA(10) forward rates + flag vs. PCA(10) (the Cochrane-Piazzesi
  regression on all forward rates); PCA(3) as robustness.
- Beyond recessions: F + NBER dummy + flag vs. F + NBER dummy. NBER dates are
  announced months later, which favours the recession dummy.
- Robustness: every cell of #13's sensitivity grid, and the Baa-Aaa flag.
- Secondary only: flag x factor interactions with PCA(3).

For each comparison and each maturity and the equal-weighted portfolio:

- R2OOS of the null and the adjusted model against the historical mean, and
- R2OOS of the adjusted model against the null model, with the one-sided
  Clark-West p-value (Newey-West, 12 lags) for H0: the flag adds nothing.

All models are scored on the same forecast origins.

Outputs (``OUTPUT_DIR``):

- ``stress_regression_r2oos.csv/.tex``: every comparison, equal-weighted portfolio.
- ``stress_regression_by_maturity.csv/.tex``: every comparison and maturity.
- ``stress_regression.png``: gains against the null model, main comparisons
  and the sensitivity grid.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from calc_crisis_measure import grid_column_name
from evaluate_oos import build_common_sample, clark_west_pvalue, r2_oos
from settings import config

DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))
BENCHMARK = "HistoricalMean"
GRID_CHANGE_MONTHS = (1, 3, 6)
GRID_QUANTILES = (0.85, 0.90, 0.95)


def grid_model_name(change_months, quantile):
    """
    Name of the PCA(10) model that uses one cell of the sensitivity grid.

    Args:
        change_months (int): Months in the spread change.
        quantile (float): Threshold quantile.

    Returns:
        str: Model name, as in ``stress_models()``.

    >>> grid_model_name(6, 0.95)
    'PCA10_fwd_6m_q95'
    """
    return "PCA10_fwd_" + grid_column_name(change_months, quantile)[len("credit_stress_flag_"):]


# (group, comparison) -> (adjusted model, null model)
COMPARISONS = {("Main", "PCA(10) + stress vs. PCA(10)"): ("PCA10_fwd_stress", "PCA10_fwd"),
               ("Main", "PCA(3) + stress vs. PCA(3)"): ("PCA3_fwd_stress", "PCA3_fwd"),
               ("Beyond recessions", "PCA(10) + NBER + stress vs. PCA(10) + NBER"):
                   ("PCA10_fwd_nber_stress", "PCA10_fwd_nber"),
               ("Beyond recessions", "PCA(3) + NBER + stress vs. PCA(3) + NBER"):
                   ("PCA3_fwd_nber_stress", "PCA3_fwd_nber"),
               ("Robustness", "PCA(10) + Baa-Aaa flag vs. PCA(10)"): ("PCA10_fwd_baa_aaa", "PCA10_fwd"),
               **{("Sensitivity grid", f"PCA(10) + {m}-month change > {q:.0%} quantile vs. PCA(10)"):
                  (grid_model_name(m, q), "PCA10_fwd")
                  for m in GRID_CHANGE_MONTHS for q in GRID_QUANTILES},
               ("Secondary", "PCA(3) + stress + stress x factors vs. PCA(3)"): ("PCA3_fwd_stress_x", "PCA3_fwd")}

TABLE_NOTES = {"stress_regression_r2oos": ("Equal-weighted bond portfolio. R2OOS in percent. \\emph{vs. HM}: "
                                           "against the historical mean; \\emph{vs. null}: the adjusted model "
                                           "against the same regression without the flag, with the one-sided "
                                           "Clark-West p-value (Newey-West, 12 lags). All models use the same "
                                           "forecast origins and the 12-month training gap. NBER dates are "
                                           "announced months later, which favours the recession dummy. The "
                                           "interaction model is a secondary check only."),
               "stress_regression_by_maturity": ("R2OOS in percent; Clark-West p-value of the adjusted model "
                                                 "against the null model.")}


########################################################
## Scoring
########################################################
def compare_models(sample, adjusted, null, column):
    """
    Score an adjusted model against its null model and the historical mean.

    Args:
        sample (dict of pd.DataFrame): Output of ``evaluate_oos.build_common_sample`` with
            both models in it (keyed by model name).
        adjusted (str): Name of the model with the flag.
        null (str): Name of the same model without the flag.
        column (str): Maturity or ``"EW"``.

    Returns:
        dict: R2OOS (percent) of the null and the adjusted model against the
            historical mean, of the adjusted model against the null, and the
            Clark-West p-value for the adjusted model against the null.
    """
    realized, benchmark = sample["realized"][column], sample["benchmark"][column]
    null_forecast, adjusted_forecast = sample[null][column], sample[adjusted][column]
    return {"null R2 vs. HM": 100 * r2_oos(realized, null_forecast, benchmark),
            "adjusted R2 vs. HM": 100 * r2_oos(realized, adjusted_forecast, benchmark),
            "R2 vs. null": 100 * r2_oos(realized, adjusted_forecast, null_forecast),
            "Clark-West p": clark_west_pvalue(realized, adjusted_forecast, null_forecast)}


def score_comparisons(sample, comparisons=COMPARISONS):
    """
    Score every comparison for every maturity and the equal-weighted portfolio.

    Args:
        sample (dict of pd.DataFrame): Output of ``evaluate_oos.build_common_sample``.
        comparisons (dict): (group, comparison) -> (adjusted model, null model).

    Returns:
        pd.DataFrame: One row per (group, comparison, column), with the scores
            from ``compare_models``, the two model names and the months scored.
    """
    rows = []
    for (group, comparison), (adjusted, null) in comparisons.items():
        for column in sample["realized"].columns:
            rows.append({"group": group, "comparison": comparison, "column": column,
                         **compare_models(sample, adjusted, null, column),
                         "adjusted model": adjusted, "null model": null, "months": len(sample["realized"])})
    return pd.DataFrame(rows).set_index(["group", "comparison", "column"])


########################################################
## Figure and output
########################################################
def plot_stress_regression(scores, path):
    """
    Plot the gains from adding the flag: main comparisons as bars, the sensitivity grid as a heat map.

    Args:
        scores (pd.DataFrame): Output of ``score_comparisons``.
        path (Path): Where to save the PNG.

    Returns:
        None
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ew = scores.xs("EW", level="column")
    bars = ew.drop(index="Sensitivity grid", level="group")
    grid = np.array([[ew.loc[("Sensitivity grid", f"PCA(10) + {m}-month change > {q:.0%} quantile vs. PCA(10)"),
                             "R2 vs. null"] for q in GRID_QUANTILES] for m in GRID_CHANGE_MONTHS])

    fig, (ax_bars, ax_grid) = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [1.9, 1]})
    fig.subplots_adjust(left=0.3, right=0.9, top=0.8, bottom=0.12, wspace=0.35)
    fig.text(0.02, 0.96, "Does the Credit-Stress Flag Improve the Linear Forward-Rate Benchmark?",
             fontsize=13, fontweight="bold", va="top")
    fig.text(0.02, 0.9, "Out-of-sample R² of each model with the flag against the same model without it, "
                        "equal-weighted bond portfolio.", fontsize=10, style="italic", color="dimgray", va="top")

    labels = [comparison for _, comparison in bars.index][::-1]
    values = bars["R2 vs. null"].to_numpy()[::-1]
    p_values = bars["Clark-West p"].to_numpy()[::-1]
    ax_bars.barh(labels, values, color=["tab:blue" if v > 0 else "dimgray" for v in values])
    for y, (value, p) in enumerate(zip(values, p_values)):
        ax_bars.annotate(f"p = {p:.2f}", (value, y), xytext=(4 if value >= 0 else -4, 0),
                         textcoords="offset points", va="center", ha="left" if value >= 0 else "right", fontsize=8.5)
    ax_bars.axvline(0, color="black", lw=0.8)
    ax_bars.set_xlabel("R² against the model without the flag (%)")
    ax_bars.set_title("Main, Recession and Robustness Comparisons", loc="left", fontsize=11, fontweight="bold")
    ax_bars.tick_params(axis="y", labelsize=8.5)
    ax_bars.margins(x=0.35)  # room for the p-value labels

    limit = max(np.abs(grid).max(), 1e-9)
    image = ax_grid.imshow(grid, cmap="RdBu", vmin=-limit, vmax=limit)
    for i in range(len(GRID_CHANGE_MONTHS)):
        for j in range(len(GRID_QUANTILES)):
            text_color = "white" if abs(grid[i, j]) > 0.6 * limit else "black"  # readable on dark cells
            ax_grid.text(j, i, f"{grid[i, j]:.1f}", ha="center", va="center", fontsize=9, color=text_color)
    ax_grid.set_xticks(range(len(GRID_QUANTILES)), [f"{q:.0%}" for q in GRID_QUANTILES])
    ax_grid.set_yticks(range(len(GRID_CHANGE_MONTHS)), [f"{m} month{'s' if m > 1 else ''}" for m in GRID_CHANGE_MONTHS])
    ax_grid.set_xlabel("Threshold quantile")
    ax_grid.set_ylabel("Spread change over")
    ax_grid.set_title("Sensitivity Grid, PCA(10)", loc="left", fontsize=11, fontweight="bold")
    fig.colorbar(image, ax=ax_grid, fraction=0.046, pad=0.04, label="R² vs. no flag (%)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_table(table, name, float_format="%.2f"):
    """
    Save a table as CSV and LaTeX in ``OUTPUT_DIR``, with its note under the LaTeX table.

    Args:
        table (pd.DataFrame): Table to save.
        name (str): File name without extension; also the key in ``TABLE_NOTES``.
        float_format (str): Number format for the LaTeX file.

    Returns:
        None
    """
    table.to_csv(OUTPUT_DIR / f"{name}.csv")
    latex = table.to_latex(float_format=float_format, na_rep="")
    if name in TABLE_NOTES:
        latex += f"\\par\\smallskip\n{{\\footnotesize \\textit{{Note:}} {TABLE_NOTES[name]}}}\n"
    (OUTPUT_DIR / f"{name}.tex").write_text(latex)


def main():
    """
    Score every pre-registered comparison and save the tables and figure.

    Args:
        None

    Returns:
        None
    """
    from build_bbt_dataset import load_dataset
    from evaluate_oos import load_forecasts

    forecasts = load_forecasts()
    model_names = sorted({name for pair in COMPARISONS.values() for name in pair})
    missing = [name for name in model_names if name not in forecasts]
    if missing:
        raise FileNotFoundError(f"Forecasts missing for {missing}; run `doit stress_forecasts` first")
    sample = build_common_sample(forecasts, load_dataset()["excess_returns"],
                                 models={name: name for name in model_names}, benchmark=BENCHMARK)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    scores = score_comparisons(sample)
    save_table(scores.drop(columns=["adjusted model", "null model"]), "stress_regression_by_maturity")
    ew_scores = scores.xs("EW", level="column")
    save_table(ew_scores, "stress_regression_r2oos")
    plot_stress_regression(scores, OUTPUT_DIR / "stress_regression.png")

    origins = sample["realized"].index
    with pd.option_context("display.width", 220, "display.precision", 3, "display.max_colwidth", 70):
        print(f"Origins {origins[0]:%Y-%m} to {origins[-1]:%Y-%m} ({len(origins)} months)")
        print(ew_scores.drop(columns=["adjusted model", "null model"]).to_string())


if __name__ == "__main__":
    main()
