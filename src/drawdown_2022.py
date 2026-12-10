"""The 2022 bond drawdown in the extended sample (the update deliverable).

The extended sample (``--BBT_SAMPLE=extended``, origins through 2024:12)
covers the 2022 bond drawdown. This module scores every row of Tables R1 and
R2 on one window of forecast origins, defined by the calendar alone:

    F  2022 drawdown   origins 2021:01 to 2022:11: every origin whose
                       12-month holding period (months t+1 to t+12)
                       includes a month of 2022

It reuses the windows machinery of ``compare_samples.py`` (window D, the
post-publication months 2018:01 to 2024:12, is the reference), so the
forecasts, the historical-mean benchmark, and the Clark-West test are the
same as in the extended-sample tables. All forecasts use the corrigendum
timing.

Outputs (``OUTPUT_DIR``):

- ``drawdown_2022_r2oos.csv/.tex``: EW R2OOS in windows D and F, the 10-year
  R2OOS in F, and the mean 10-year forecast in F, for every row of Tables
  R1 and R2.
- ``drawdown_2022_summary.csv``: the realized returns in F, the historical
  mean's forecast, F's share of the historical mean's squared errors, the
  worst 24-origin window of the extended sample, and how many models beat
  the historical mean in F.
- ``drawdown_2022_cer.csv/.tex``: Table R3 Panel A certainty-equivalent
  gains (10-year bond) in windows D and F.
- ``drawdown_2022_forecasts.csv``: the realized 10-year excess return and the
  forecasts of a few models from 2018:01 on (the figure and the site chart).
- ``drawdown_2022.png``: that figure, with window F shaded.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from compare_samples import (
    EXT_END,
    POST_START,
    TABLES,
    _starred,
    cer_comparison,
    load_sample,
    restrict,
    window_scores,
)
from evaluate_oos import BENCHMARK, with_ew
from paper_tables import all_rows
from portfolio import Allocation
from settings import config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))

DRAWDOWN = ("2021-01", "2022-11")  # window F
REFERENCE = (str(POST_START), None)  # window D, post-publication
REFERENCE_LABEL = f"{POST_START:%Y:%m}--{EXT_END:%Y:%m}"  # LaTeX en dash
WINDOWS = {"D": REFERENCE, "F": DRAWDOWN}

# Models drawn in the figure: the benchmark, the Cochrane-Piazzesi regression
# on all ten forward rates, the two network combinations of Figure R1, and
# extreme trees with macro variables, a tree model for comparison.
FIGURE_MODELS = {
    "Historical mean": BENCHMARK,
    "Cochrane-Piazzesi (PCA, 10 of 10)": "PCA10_fwd",
    "Networks, forward rates (EW)": "NNavgEW_fwd",
    "Networks, fwd + macro (EW)": "NNavgEW_macro",
    "Extreme trees, fwd + macro": "ET_macro_fwd",
}


def _ym(s):
    """``"2021-01"`` -> ``"2021:01"``."""
    return s.replace("-", ":")


def holds_2022(origin):
    """True when the 12-month holding period after ``origin`` (months t+1 to
    t+12) includes a month of 2022: the definition of window F.

    >>> [holds_2022(pd.Period(m, "M")) for m in ("2020-12", "2021-01", "2022-11", "2022-12")]
    [False, True, True, False]
    """
    return (origin + 1).year <= 2022 <= (origin + 12).year


def worst_window(realized, length):
    """Start and mean of the ``length``-origin window with the lowest mean
    realized return (``realized`` is one series, indexed by origin).

    >>> idx = pd.date_range("2000-01-31", periods=5, freq="ME")
    >>> start, mean = worst_window(pd.Series([1.0, -2.0, -4.0, 3.0, 0.0], idx), 2)
    >>> f"{start:%Y-%m}", mean
    ('2000-02', -3.0)
    """
    rolling = realized.rolling(length).mean().dropna()
    end = rolling.idxmin()
    start = realized.index[realized.index.get_loc(end) - length + 1]
    return start, float(rolling.loc[end])


def sse_share(realized, benchmark, start, end):
    """Share (0-1) of the benchmark's squared errors that fall in ``start`` to
    ``end`` (inclusive month strings).

    >>> idx = pd.date_range("2000-01-31", periods=4, freq="ME")
    >>> y = pd.Series([0.0, 0.0, 3.0, 1.0], idx)
    >>> sse_share(y, pd.Series(0.0, idx), "2000-03", "2000-04")
    1.0
    """
    err = np.square(realized - benchmark).dropna()
    return float(err.loc[start:end].sum() / err.sum())


def r2_frame(scores, forecasts):
    """One row per Table R1/R2 row: EW R2OOS by window, the 10-year R2OOS in
    F, and the mean 10-year forecast in F (percent)."""
    rows = []
    for table_name, table in TABLES.items():
        for _panel, model, label, _orig, _corr in all_rows(table):
            if not all(model in r2.index for r2, _ in scores.values()):
                continue
            row = {"table": table_name, "model": model, "label": label}
            for w, (r2, pv) in scores.items():
                row[f"EW_{w}"] = r2.loc[model, "EW"]
                row[f"p_{w}"] = pv.loc[model, "EW"]
            r2_f, pv_f = scores["F"]
            row["xr10_F"] = r2_f.loc[model, "xr10"]
            row["p_xr10_F"] = pv_f.loc[model, "xr10"]
            row["mean_forecast_xr10_F"] = forecasts[model].loc[slice(*DRAWDOWN), "xr10"].mean()
            rows.append(row)
    return pd.DataFrame(rows).set_index(["table", "model"])


def summary(ranked, forecasts, realized, origins):
    """Key facts about window F, as a one-column table (``value``)."""
    window = slice(*DRAWDOWN)
    y = realized.loc[origins["F"]]
    y_ew = with_ew(realized)["EW"]
    bench = forecasts[BENCHMARK]
    oos = origins["B"]
    start, mean = worst_window(realized.loc[oos, "xr10"], len(origins["F"]))
    out = {
        "origins F": len(origins["F"]),
        "origins extended OOS": len(oos),
        "realized mean xr2 F": y["xr2"].mean(),
        "realized mean xr5 F": y["xr5"].mean(),
        "realized mean xr10 F": y["xr10"].mean(),
        "realized mean EW F": y_ew.loc[origins["F"]].mean(),
        "realized min xr10 F": y["xr10"].min(),
        "realized min xr10 F origin": f"{y['xr10'].idxmin():%Y-%m}",
        "realized mean xr10 extended OOS": realized.loc[oos, "xr10"].mean(),
        "benchmark mean xr10 F": bench.loc[window, "xr10"].mean(),
        "benchmark SSE share xr10 F": sse_share(
            realized.loc[oos, "xr10"], bench.loc[oos, "xr10"], *DRAWDOWN
        ),
        "benchmark SSE share EW F": sse_share(
            y_ew.loc[oos], with_ew(bench)["EW"].loc[oos], *DRAWDOWN
        ),
        "worst window xr10 start": f"{start:%Y-%m}",
        "worst window xr10 mean": mean,
    }
    for table_name, tag in (("Table 1/R1", "R1"), ("Table 2/R2", "R2")):
        block = ranked.loc[table_name]
        out[f"models {tag}"] = len(block)
        for w in WINDOWS:
            out[f"positive {tag} {w}"] = int((block[f"EW_{w}"] > 0).sum())
        mean_f = block["mean_forecast_xr10_F"]
        out[f"negative mean forecast xr10 {tag} F"] = int((mean_f < 0).sum())
        out[f"negative mean forecast xr10 {tag} F models"] = "; ".join(
            f"{block.loc[m, 'label']}, {mean_f[m]:+.1f}% on average" for m in mean_f.index[mean_f < 0]
        )
        out[f"below benchmark mean forecast xr10 {tag} F"] = int(
            (mean_f < out["benchmark mean xr10 F"]).sum()
        )
        out[f"EW F above D {tag}"] = int((block["EW_F"] > block["EW_D"]).sum())
        best = block["EW_F"].idxmax()
        out[f"best {tag} F"] = block.loc[best, "label"]
        out[f"best EW {tag} F"] = block.loc[best, "EW_F"]
    return pd.Series(out, name="value").rename_axis("statistic")


def r2_latex(ranked):
    """LaTeX tabular for ``r2_frame()``."""
    window_f = f"2022 drawdown, origins {_ym(DRAWDOWN[0])}--{_ym(DRAWDOWN[1])}"
    header = rf" & \multicolumn{{1}}{{c}}{{{REFERENCE_LABEL}}} & \multicolumn{{3}}{{c}}{{{window_f}}} \\"
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        header,
        r"\cmidrule(lr){2-2}\cmidrule(lr){3-5}",
        r"Model & EW $R^2_{OOS}$ & EW $R^2_{OOS}$ & 10-year $R^2_{OOS}$ & Mean 10-year forecast \\",
        r"\midrule",
    ]
    for table_name, block in ranked.groupby("table", sort=False):
        lines.append(rf"\multicolumn{{5}}{{l}}{{\textit{{{table_name}}}}} \\")
        for _, r in block.iterrows():
            lines.append(
                rf"\quad {r['label']} & {_starred(r['EW_D'], r['p_D'])}"
                rf" & {_starred(r['EW_F'], r['p_F'])} & {_starred(r['xr10_F'], r['p_xr10_F'])}"
                rf" & ${r['mean_forecast_xr10_F']:.1f}$ \\"
            )
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [
        r"\end{tabular}",
        "",
        "% R2OOS and forecasts in percent. Stars (shown only when R2OOS > 0): Clark-West",
        "% one-sided p-value < 0.10 (*), 0.05 (**), 0.01 (***).",
    ]
    return "\n".join(lines)


def cer_latex(cer):
    """LaTeX tabular: 10-year CER gains in windows D and F."""
    ten = cer[(cer["assets"] == "10y") & cer["forecasts"].isin(["fwd", "macro"])]
    wide = ten.pivot_table(index="row", columns=["forecasts", "window"], values="cer", sort=False)
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Forward rates} & \multicolumn{2}{c}{Fwd rates + macro} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        rf"Model & {REFERENCE_LABEL} & 2022 drawdown & {REFERENCE_LABEL} & 2022 drawdown \\",
        r"\midrule",
    ]
    for label, r in wide.iterrows():
        cells = [
            "" if pd.isna(r.get((tag, w))) else f"{r[(tag, w)]:.2f}"
            for tag in ("fwd", "macro")
            for w in WINDOWS
        ]
        lines.append(rf"{label} & " + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        "",
        "% Annualized CER gain over the historical-mean investor, percent, gamma = 5,",
        f"% 10-year bond. 2022 drawdown: origins {_ym(DRAWDOWN[0])}-{_ym(DRAWDOWN[1])}.",
    ]
    return "\n".join(lines)


def figure_data(forecasts, realized, start=str(POST_START)):
    """Long table: origin, series (realized or a model), 10-year value (percent)."""
    wide = pd.DataFrame(
        {"Realized": realized["xr10"]}
        | {label: forecasts[model]["xr10"] for label, model in FIGURE_MODELS.items()}
    ).loc[start:]
    wide = wide.dropna(subset=["Realized"])
    long = wide.reset_index(names="date").melt(
        id_vars="date", var_name="series", value_name="xr10"
    )
    long["drawdown_window"] = long["date"].between(*pd.to_datetime(DRAWDOWN) + pd.offsets.MonthEnd(0))
    return long


def plot(data, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wide = data.pivot(index="date", columns="series", values="xr10")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    start, end = pd.to_datetime(DRAWDOWN) + pd.offsets.MonthEnd(0)
    ax.axvspan(start, end, color="#f4cccc", alpha=0.6, lw=0, label="2022 drawdown window")
    ax.plot(wide.index, wide["Realized"], color="black", lw=2, label="Realized")
    styles = ["--", "-", "-", "-", "-"]
    for style, label in zip(styles, FIGURE_MODELS):
        ax.plot(wide.index, wide[label], lw=1.2, ls=style, label=label)
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_ylabel("10-year excess return over the next 12 months (%)")
    ax.set_xlabel("Forecast origin")
    ax.legend(fontsize=8, ncol=2, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    forecasts, realized = load_sample("extended")
    scores, origins = {}, {}
    for w, (start, end) in WINDOWS.items():
        r2, pv, origins[w] = window_scores(forecasts, realized, start, end)
        scores[w] = (r2, pv)
    origins["B"] = window_scores(forecasts, realized)[2]

    ranked = r2_frame(scores, forecasts)
    facts = summary(ranked, forecasts, realized, origins)

    alloc = Allocation(forecasts, realized, no_lookahead=True)
    cer = cer_comparison({w: restrict(alloc, s, e) for w, (s, e) in WINDOWS.items()})

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ranked.round(4).to_csv(OUTPUT_DIR / "drawdown_2022_r2oos.csv")
    (OUTPUT_DIR / "drawdown_2022_r2oos.tex").write_text(r2_latex(ranked))
    facts.to_csv(OUTPUT_DIR / "drawdown_2022_summary.csv")
    cer.round(4).to_csv(OUTPUT_DIR / "drawdown_2022_cer.csv", index=False)
    (OUTPUT_DIR / "drawdown_2022_cer.tex").write_text(cer_latex(cer))
    data = figure_data(forecasts, realized)
    data.round({"xr10": 4}).to_csv(OUTPUT_DIR / "drawdown_2022_forecasts.csv", index=False)
    plot(data, OUTPUT_DIR / "drawdown_2022.png")

    with pd.option_context("display.width", 200):
        print(facts.to_string())


if __name__ == "__main__":
    main()
