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
  Clark-West p-value (Newey-West, 12 lags) for H0: the flag adds nothing, and
- the size of the effect: the flag's fitted coefficient (percentage points of
  annual excess return), averaged over forecast origins. Each origin's
  coefficient comes from the same training window as its forecast.

All models are scored on the same forecast origins.

Outputs (``OUTPUT_DIR``):

- ``stress_regression_r2oos.csv/.tex``: every comparison, equal-weighted portfolio.
- ``stress_regression_by_maturity.csv/.tex``: every comparison and maturity.
- ``stress_regression_coefficients.csv/.tex``: the flag's coefficient and the
  Clark-West p-value for every comparison, equal-weighted portfolio.
- ``stress_regression.png``: gains against the null model, main comparisons
  and the sensitivity grid.

With ``--BBT_SAMPLE=extended`` the module scores the extended sample's
forecasts (origins through 2024-12) and every output file name ends in ``_ext``,
so the paper-sample results are never overwritten.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from calc_crisis_measure import find_flagged_runs, grid_column_name
from evaluate_oos import build_common_sample, clark_west_pvalue, r2_oos, with_ew
from settings import config

DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))
SAMPLE_SUFFIX = config("BBT_SAMPLE_SUFFIX")  # "" for the paper sample, "_ext" for the extension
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

# Shorter bar labels for the figure, by adjusted model, long ones on two lines. The x-axis already says each bar is
# measured against the same model without the flag, so the null model is not repeated.
FIGURE_LABELS = {"PCA10_fwd_stress": "PCA(10) + Credit Stress",
                 "PCA3_fwd_stress": "PCA(3) + Credit Stress",
                 "PCA10_fwd_nber_stress": "PCA(10) + Recession Control\n+ Credit Stress",
                 "PCA3_fwd_nber_stress": "PCA(3) + Recession Control\n+ Credit Stress",
                 "PCA10_fwd_baa_aaa": "PCA(10) + Alternative\nCredit Stress (Baa–Aaa)",
                 "PCA3_fwd_stress_x": "PCA(3) + Credit Stress\n+ Factor Interactions"}

COEF_NOTE = ("Equal-weighted bond portfolio. \\emph{flag coef (pp)}: the flag's fitted coefficient in percentage "
             "points of annual excess return, averaged over forecast origins (each from that origin's training "
             "window); the interaction model has no comparable coefficient. \\emph{Clark-West p}: one-sided test "
             "of the adjusted model against the same regression without the flag (Newey-West, 12 lags).")
# Filled in by ``main()`` with the flagged months and separate runs in the scored sample.
WHY_NULL_NOTE = ("Two reasons the flag may add little. The Baa-Treasury spread includes the 10-year Treasury "
                 "yield, whose information the forward-rate factors already carry; the Baa-Aaa flag, which has no "
                 "Treasury leg, checks this. The {months} flagged months scored here fall in only {runs} separate "
                 "runs, so each comparison rests on few independent stress episodes.")
TABLE_NOTES = {"stress_regression_r2oos": ("Equal-weighted bond portfolio. R2OOS in percent. \\emph{vs. HM}: "
                                           "against the historical mean; \\emph{vs. null}: the adjusted model "
                                           "against the same regression without the flag, with the one-sided "
                                           "Clark-West p-value (Newey-West, 12 lags). All models "
                                           "use the same forecast origins and the 12-month training gap. NBER "
                                           "dates are announced months later, which favours the recession dummy. "
                                           "The interaction model is a secondary check only."),
               "stress_regression_by_maturity": ("R2OOS in percent; Clark-West p-value of the adjusted model "
                                                 "against the null model."),
               "stress_regression_coefficients": COEF_NOTE}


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


def flag_coefficients(model, dummies, forwards, returns, train_ends):
    """
    The flag's fitted coefficient at each forecast origin.

    The flag is the model's last dummy column (the NBER models list the NBER
    dummy first). Each origin's coefficient is fitted on the training rows its
    forecast uses, so it never sees data after the origin.

    Args:
        model (PCAFwdWithDummies): Adjusted model.
        dummies (np.ndarray): Dummies in ``model.dummy_columns`` order (T x d).
        forwards (np.ndarray): Forward rates (T x 10).
        returns (np.ndarray): Excess returns in percent (T x maturities).
        train_ends (np.ndarray): Exclusive end row of each origin's training window.

    Returns:
        np.ndarray: Coefficient (percentage points), one row per origin and one
            column per maturity.
    """
    return np.array([model.dummy_coefficients(dummies[:end], forwards[:end], returns[:end])[-1]
                     for end in train_ends])


def coefficient_table(models, scored_origins, comparisons=COMPARISONS):
    """
    Average flag coefficient over the scored origins, for every comparison.

    Args:
        models (dict): Adjusted models by name (``stress_models()``).
        scored_origins (pd.DatetimeIndex): Origins in the common scoring sample.
        comparisons (dict): (group, comparison) -> (adjusted model, null model).

    Returns:
        pd.DataFrame: ``flag coef (pp)`` per (group, comparison, column), with
            ``EW`` the mean over maturities (the EW return is their mean, and
            OLS is linear). NaN for the interaction model.
    """
    from build_bbt_dataset import load_dataset
    from forecast_oos import forecast_schedule, regime_dummies

    data = load_dataset()
    dates, returns = data["forwards"].index, data["excess_returns"]
    origins, train_ends, _ = forecast_schedule(dates)
    keep = pd.DatetimeIndex(dates[origins]).isin(scored_origins)

    rows = []
    for (group, comparison), (adjusted, _) in comparisons.items():
        model = models[adjusted]
        if model.interact:
            coefs = pd.DataFrame(np.nan, index=[0], columns=returns.columns)
        else:
            dummies = regime_dummies(model.dummy_columns, dates)
            coefs = pd.DataFrame(flag_coefficients(model, dummies, data["forwards"].to_numpy(),
                                                   returns.to_numpy(), train_ends[keep]),
                                 columns=returns.columns)
        for column, value in with_ew(coefs).mean().items():
            rows.append({"group": group, "comparison": comparison, "column": column, "flag coef (pp)": value})
    return pd.DataFrame(rows).set_index(["group", "comparison", "column"])


def count_scored_flags(scored_origins, flag_column="credit_stress_flag"):
    """
    Flagged months and separate runs of the main flag among the scored origins.

    Args:
        scored_origins (pd.DatetimeIndex): Origins in the common scoring sample.
        flag_column (str): Column of ``crisis_measure.parquet``.

    Returns:
        tuple of (int, int): Flagged months and number of separate runs.
    """
    crisis = pd.read_parquet(DATA_DIR / "crisis_measure.parquet")
    crisis.index = pd.DatetimeIndex(crisis.index).as_unit(scored_origins.unit)
    flag = crisis[flag_column].reindex(scored_origins).fillna(False).astype(bool)
    return int(flag.sum()), len(find_flagged_runs(flag))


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

    fig, (ax_bars, ax_grid) = plt.subplots(1, 2, figsize=(12, 6.2), gridspec_kw={"width_ratios": [1.2, 1]})
    fig.subplots_adjust(left=0.19, right=0.91, top=0.76, bottom=0.2, wspace=0.34)
    fig.text(0.02, 0.96, "Does Credit Market Stress Improve Bond Return Forecasts?",
             fontsize=13, fontweight="bold", va="top")
    fig.text(0.02, 0.905, "Out-of-sample forecasting performance of linear forward-rate models with and without the "
                          "credit-stress indicator.", fontsize=10, style="italic", color="dimgray", va="top")
    fig.text(0.02, 0.025, "Note: Positive out-of-sample R² indicates improved forecasting accuracy relative to the "
                          "corresponding model without the credit-stress indicator; negative values indicate "
                          "deterioration.\nReported p-values are from one-sided Clark–West tests with Newey–West "
                          "standard errors (12 lags).", fontsize=9, color="dimgray", va="bottom",
             linespacing=1.4)

    labels = [FIGURE_LABELS[model] for model in bars["adjusted model"]][::-1]
    values = bars["R2 vs. null"].to_numpy()[::-1]
    p_values = bars["Clark-West p"].to_numpy()[::-1]
    ax_bars.barh(labels, values, color=["tab:blue" if v > 0 else "dimgray" for v in values])
    for y, (value, p) in enumerate(zip(values, p_values)):
        # Every label sits just right of the bar's end or the zero line, so none runs into the row names.
        ax_bars.annotate(f"CW p = {p:.2f}", (max(value, 0), y), xytext=(4, 0), textcoords="offset points",
                         va="center", ha="left", fontsize=8.5)
    ax_bars.axvline(0, color="black", lw=0.8)
    ax_bars.set_xlabel("Out-of-Sample R² Relative to the\nModel Without Credit Stress (%)")
    ax_bars.set_title("A. Incremental Predictive Power of Credit Stress\nAcross Model Specifications", loc="left",
                      fontsize=11, fontweight="bold")
    ax_bars.tick_params(axis="y", labelsize=8.5)
    low, high = min(values.min(), 0), max(values.max(), 0)
    ax_bars.set_xlim(low - 0.08 * (high - low), high + 0.45 * (high - low))  # room on the right for the labels

    limit = max(np.abs(grid).max(), 1e-9)
    image = ax_grid.imshow(grid, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")  # fill the panel height
    for i in range(len(GRID_CHANGE_MONTHS)):
        for j in range(len(GRID_QUANTILES)):
            text_color = "white" if abs(grid[i, j]) > 0.6 * limit else "black"  # readable on dark cells
            ax_grid.text(j, i, f"{grid[i, j]:.1f}", ha="center", va="center", fontsize=9, color=text_color)
    ax_grid.set_xticks(range(len(GRID_QUANTILES)), [f"{round(q * 100)}th" for q in GRID_QUANTILES])
    ax_grid.set_yticks(range(len(GRID_CHANGE_MONTHS)), [f"{m} month{'s' if m > 1 else ''}" for m in GRID_CHANGE_MONTHS])
    ax_grid.set_xlabel("Historical Stress Threshold (Percentile)")
    ax_grid.set_ylabel("Spread Widening Horizon")
    ax_grid.set_title("B. Forecast Performance Across\nCredit Stress Definitions", loc="left", fontsize=11,
                      fontweight="bold")
    fig.colorbar(image, ax=ax_grid, fraction=0.08, aspect=25, pad=0.04, label="Relative Out-of-Sample R² (%)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_table(table, name, float_format="%.2f", extra_note=""):
    """
    Save a table as CSV and LaTeX in ``OUTPUT_DIR``, with its note under the LaTeX table.

    Args:
        table (pd.DataFrame): Table to save.
        name (str): File name without extension or sample suffix; also the key in ``TABLE_NOTES``.
        float_format (str): Number format for the LaTeX file.
        extra_note (str): Text added after the table's note.

    Returns:
        None
    """
    table.to_csv(OUTPUT_DIR / f"{name}{SAMPLE_SUFFIX}.csv")
    latex = table.to_latex(float_format=float_format, na_rep="", escape=True)  # labels hold % and _
    note = " ".join(part for part in (TABLE_NOTES.get(name, ""), extra_note) if part)
    if note:  # a threeparttable, so the note wraps at the table's width
        latex = ("\\begin{threeparttable}\n" + latex
                 + f"\\begin{{tablenotes}}\\footnotesize\n\\item \\textit{{Note:}} {note}\n"
                 + "\\end{tablenotes}\n\\end{threeparttable}\n")
    (OUTPUT_DIR / f"{name}{SAMPLE_SUFFIX}.tex").write_text(latex)


def main():
    """
    Score every pre-registered comparison and save the tables and figure.

    Args:
        None

    Returns:
        None
    """
    from bbt_models import stress_models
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

    origins = sample["realized"].index
    scores = score_comparisons(sample)
    flagged_months, flagged_runs = count_scored_flags(origins)
    why_null = WHY_NULL_NOTE.format(months=flagged_months, runs=flagged_runs)
    save_table(scores.drop(columns=["adjusted model", "null model"]), "stress_regression_by_maturity")
    ew_scores = scores.xs("EW", level="column")
    save_table(ew_scores, "stress_regression_r2oos", extra_note=why_null)
    coefficients = coefficient_table(stress_models(), origins).xs("EW", level="column")
    save_table(coefficients.join(ew_scores["Clark-West p"]), "stress_regression_coefficients")
    plot_stress_regression(scores, OUTPUT_DIR / f"stress_regression{SAMPLE_SUFFIX}.png")

    with pd.option_context("display.width", 220, "display.precision", 3, "display.max_colwidth", 70):
        print(f"Origins {origins[0]:%Y-%m} to {origins[-1]:%Y-%m} ({len(origins)} months); "
              f"{flagged_months} flagged months in {flagged_runs} runs")
        print(ew_scores.drop(columns=["adjusted model", "null model"]).to_string())
        print(coefficients.join(ew_scores["Clark-West p"]).to_string())


if __name__ == "__main__":
    main()
