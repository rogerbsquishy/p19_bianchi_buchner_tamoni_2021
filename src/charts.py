"""Interactive charts and their dataframes for the ChartBook site.

ChartBook renders charts from HTML files, so this module writes Plotly
versions of three exhibits, plus the tidy dataframes behind them
(registered in ``chartbook.toml``):

- ``excess_returns.html``: 12-month excess returns on 2-, 5-, and 10-year
  bonds (dataframe ``bbt_excess_returns``).
- ``yield_gap_liu_wu_gsw.html``: Liu-Wu minus GSW yields, the data
  validation's reconciliation (dataframe ``yield_curve_comparison``).
- ``r2oos_vs_published.html``: our out-of-sample R2 against the published
  values, both timings (dataframe ``r2oos_comparison``).
"""

from pathlib import Path

import pandas as pd
import plotly.express as px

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


if __name__ == "__main__":
    main()
