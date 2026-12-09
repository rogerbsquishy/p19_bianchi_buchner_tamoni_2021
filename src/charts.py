"""Interactive charts and their dataframes for the ChartBook site.

ChartBook renders charts from HTML files, so this module writes Plotly
versions of six exhibits, plus the tidy dataframes behind them
(registered in ``chartbook.toml``):

- ``excess_returns.html``: 12-month excess returns on 2-, 5-, and 10-year
  bonds (dataframe ``bbt_excess_returns``).
- ``yield_gap_liu_wu_gsw.html``: Liu-Wu minus GSW yields, the data
  validation's reconciliation (dataframe ``yield_curve_comparison``).
- ``r2oos_vs_published.html``: our out-of-sample R2 against the published
  values, both timings (dataframe ``r2oos_comparison``).
- ``r2oos_by_window.html``: EW out-of-sample R2 of every model in the
  replication, the extended sample and its sub-windows, including the 2022
  drawdown (dataframe ``r2oos_by_window``).
- ``drawdown_2022.html``: realized 10-year excess returns and model forecasts
  around the 2022 bond drawdown (dataframe ``drawdown_2022_forecasts``).
- ``credit_stress_indicator.html``: the Baa-Treasury spread, its three-month
  change against the expanding 90th percentile, and the stress months of the
  extension (dataframe ``credit_stress_indicator``).
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from build_bbt_dataset import N_FORWARDS, load_dataset, monthly_yields
from settings import config

DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))


def yield_curve_comparison(lw, gsw, start, end):
    """Long table of Liu-Wu and GSW yields and their gap (bp), by maturity.

    >>> idx = pd.date_range("2000-01-31", periods=2, freq="ME")
    >>> lw = pd.DataFrame({"y1": [5.0, 5.1]}, index=idx)
    >>> gsw = pd.DataFrame({"y1": [4.9, 5.1]}, index=idx)
    >>> yield_curve_comparison(lw, gsw, idx[0], idx[-1])["gap_bp"].round(6).tolist()
    [10.0, 0.0]
    """
    rows = []
    for col in lw.columns.intersection(gsw.columns):
        df = pd.DataFrame({"liu_wu": lw[col], "gsw": gsw[col]}).loc[start:end]
        df["gap_bp"] = 100 * (df["liu_wu"] - df["gsw"])
        df["maturity"] = int(col[1:])
        rows.append(df)
    out = pd.concat(rows).reset_index(names="date")
    return out[["date", "maturity", "liu_wu", "gsw", "gap_bp"]]


def r2oos_comparison(output_dir=OUTPUT_DIR):
    """Long table: model, maturity, timing, our R2OOS, published R2OOS."""
    frames = []
    for suffix, timing, target in (
        ("", "corrigendum", "corrigendum"),
        ("_lookahead", "original", "original"),
    ):
        df = pd.read_csv(output_dir / f"r2oos_vs_paper{suffix}.csv")
        df = df.rename(columns={target: "published"})
        df["timing"] = timing
        frames.append(
            df[["table", "model", "label", "column", "timing", "ours", "published"]]
        )
    return pd.concat(frames, ignore_index=True)


# Window letters of compare_samples.py and drawdown_2022.py, as chart labels
WINDOW_NAMES = {
    "A": "A. Replication, 1989-2017",
    "B": "B. Extended, 1989-2024",
    "C": "C. Extended, cut to 1989-2017",
    "D": "D. Post-publication, 2018-2024",
    "E": "E. Extended without 2020",
    "F": "F. 2022 drawdown (origins 2021:01-2022:11)",
}


def r2oos_by_window(output_dir=OUTPUT_DIR):
    """Long table: table, model, label, window, EW R2OOS and its Clark-West
    p-value, for windows A-E (``compare_samples.py``) and F (``drawdown_2022.py``)."""
    ranked = pd.read_csv(output_dir / "sample_comparison_r2oos.csv")
    drawdown = pd.read_csv(output_dir / "drawdown_2022_r2oos.csv")
    frames = []
    for w in "ABCDE":
        frames.append(ranked[["table", "model", "label", f"EW_{w}", f"p_{w}"]].set_axis(
            ["table", "model", "label", "r2oos", "p_value"], axis=1).assign(window=w))
    frames.append(drawdown[["table", "model", "label", "EW_F", "p_F"]].set_axis(
        ["table", "model", "label", "r2oos", "p_value"], axis=1).assign(window="F"))
    out = pd.concat(frames, ignore_index=True)
    out["window_name"] = out["window"].map(WINDOW_NAMES)
    return out


def credit_stress_indicator(data_dir=DATA_DIR):
    """The credit-stress indicator of the extension, from its threshold's start."""
    cols = {
        "baa_treasury_spread": "spread",
        "baa_treasury_change": "change_3m",
        "baa_treasury_threshold": "threshold",
        "credit_stress_flag": "stress",
        "nber_recession": "nber_recession",
        "vix": "vix",
    }
    df = pd.read_parquet(data_dir / "crisis_measure.parquet")[list(cols)].rename(columns=cols)
    df = df.loc[df["threshold"].first_valid_index():].dropna(subset=["spread"])
    df["stress"] = df["stress"].astype(bool)
    return df.reset_index(names="date")


def plot_r2oos_by_window(df, path, xlim=(-60, 45)):
    """Dot plot of EW R2OOS by model and window, one panel per table; extreme
    values are clipped to the axis (hover shows the value)."""
    df = df.assign(label=df["label"].str.split().str.join(" "))
    fig = make_subplots(rows=2, cols=1, subplot_titles=list(df["table"].unique()),
                        vertical_spacing=0.06, shared_xaxes=True)
    colors = px.colors.qualitative.Plotly
    for row, (table, block) in enumerate(df.groupby("table", sort=False), start=1):
        for i, (window, w) in enumerate(block.groupby("window_name", sort=True)):
            fig.add_trace(
                go.Scatter(
                    x=w["r2oos"].clip(*xlim), y=w["label"], mode="markers", name=window,
                    legendgroup=window, showlegend=row == 1,
                    marker={"color": colors[i], "size": 8},
                    customdata=w[["r2oos", "p_value"]],
                    hovertemplate="%{y}<br>R2OOS %{customdata[0]:.1f}%"
                    "<br>Clark-West p %{customdata[1]:.3f}<extra>" + window + "</extra>",
                ),
                row=row, col=1,
            )
        fig.update_yaxes(autorange="reversed", row=row, col=1)
    fig.add_vline(x=0, line_color="black", line_width=1)
    fig.update_xaxes(range=list(xlim), title_text="EW R2OOS (%), clipped at the axis", row=2, col=1)
    fig.update_layout(height=1300, legend={"orientation": "h", "y": -0.06}, margin={"l": 10})
    fig.write_html(path, include_plotlyjs="cdn")


def plot_drawdown(df, path):
    fig = px.line(
        df,
        x="date",
        y="xr10",
        color="series",
        labels={"xr10": "10-year excess return, next 12 months (%)", "date": "Forecast origin"},
    )
    window = df.loc[df["drawdown_window"], "date"]
    fig.add_vrect(x0=window.min(), x1=window.max(), fillcolor="#f4cccc", opacity=0.5, layer="below",
                  line_width=0, annotation_text="2022 drawdown window")
    fig.update_traces(line_width=1.5)
    fig.update_traces(line={"width": 3, "color": "black"}, selector={"name": "Realized"})
    fig.update_layout(legend={"orientation": "h", "y": -0.25, "title": None}, height=550,
                      hovermode="x unified")
    fig.write_html(path, include_plotlyjs="cdn")


def plot_credit_stress(df, path):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=("Baa-Treasury spread (stress months in red)",
                                        "Three-month change and its expanding 90th percentile"))
    fig.add_trace(go.Scatter(x=df["date"], y=df["spread"], name="spread", line={"color": "#333"}),
                  row=1, col=1)
    stress = df[df["stress"]]
    fig.add_trace(go.Scatter(x=stress["date"], y=stress["spread"], mode="markers",
                             name="stress month", marker={"color": "#c00000", "size": 5}),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=df["date"], y=df["change_3m"], name="3-month change",
                             line={"color": "#1f77b4", "width": 1}), row=2, col=1)
    fig.add_trace(go.Scatter(x=df["date"], y=df["threshold"], name="90th percentile",
                             line={"color": "#c00000", "dash": "dash"}), row=2, col=1)
    fig.update_yaxes(title_text="pp", row=1, col=1)
    fig.update_yaxes(title_text="pp", row=2, col=1)
    fig.update_layout(height=650, hovermode="x unified")
    fig.write_html(path, include_plotlyjs="cdn")


def main():
    from pull_fed_yield_curve import load_fed_yield_curve
    from pull_liu_wu import load_liu_wu

    data = load_dataset()
    xr = data["excess_returns"]
    start, end = xr.index[0], xr.index[-1]

    lw = load_liu_wu(DATA_DIR)[[f"y{n}" for n in range(1, N_FORWARDS + 1)]]
    gsw = monthly_yields(load_fed_yield_curve(DATA_DIR), N_FORWARDS)
    ycc = yield_curve_comparison(lw, gsw, start, end)
    ycc.to_parquet(DATA_DIR / "yield_curve_comparison.parquet", index=False)

    r2 = r2oos_comparison()
    r2.to_parquet(DATA_DIR / "r2oos_comparison.parquet", index=False)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    long_xr = (
        xr[["xr2", "xr5", "xr10"]]
        .reset_index()
        .melt(id_vars="date", var_name="bond", value_name="excess return (%)")
    )
    fig = px.line(long_xr, x="date", y="excess return (%)", color="bond")
    fig.write_html(OUTPUT_DIR / "excess_returns.html", include_plotlyjs="cdn")

    sub = ycc[ycc["maturity"].isin([1, 2, 5, 10])]
    fig = px.line(
        sub,
        x="date",
        y="gap_bp",
        color="maturity",
        labels={"gap_bp": "Liu-Wu minus GSW (bp)"},
    )
    fig.write_html(OUTPUT_DIR / "yield_gap_liu_wu_gsw.html", include_plotlyjs="cdn")

    fig = px.scatter(
        r2,
        x="published",
        y="ours",
        color="table",
        facet_col="timing",
        hover_data=["label", "column"],
        labels={"published": "Published R2OOS (%)", "ours": "Our R2OOS (%)"},
    )
    fig.write_html(OUTPUT_DIR / "r2oos_vs_published.html", include_plotlyjs="cdn")

    windows = r2oos_by_window()
    windows.to_parquet(DATA_DIR / "r2oos_by_window.parquet", index=False)
    plot_r2oos_by_window(windows, OUTPUT_DIR / "r2oos_by_window.html")

    drawdown = pd.read_csv(OUTPUT_DIR / "drawdown_2022_forecasts.csv", parse_dates=["date"])
    drawdown.to_parquet(DATA_DIR / "drawdown_2022_forecasts.parquet", index=False)
    plot_drawdown(drawdown, OUTPUT_DIR / "drawdown_2022.html")

    stress = credit_stress_indicator()
    stress.to_parquet(DATA_DIR / "credit_stress_indicator.parquet", index=False)
    plot_credit_stress(stress, OUTPUT_DIR / "credit_stress_indicator.html")


if __name__ == "__main__":
    main()
