"""Data panel: summary statistics table and coverage figure.

The paper has no counterpart; this documents the dataset our forecasts use
and lets us check it against the paper's description (Section 2.1): monthly
data from 1971:08, forward rates and excess returns built from the Liu-Wu
curve, and 128 FRED-MD series in eight McCracken-Ng groups.

Outputs (``OUTPUT_DIR``):

- ``data_summary_returns.csv/.tex``: mean, standard deviation, min, max, and
  first-order autocorrelation of the forward rates and the annual excess
  returns over the estimation sample, plus the correlation of our excess
  returns with those from the GSW curve when both are available.
- ``data_summary_macro.csv/.tex``: number of macro series per McCracken-Ng
  group in our panel, compared with the paper's counts.
- ``data_coverage.png``: monthly availability of every macro series (grouped)
  and of the yield curve, with the estimation sample and the out-of-sample
  start marked.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from build_bbt_dataset import SAMPLE_END, SAMPLE_START, YIELD_SOURCE
from forecast_oos import OOS_START
from fred_md_metadata import GROUP_NAMES
from settings import config

DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))

# Paper, footnote 8: 128 predictors, 124 in eight groups (16 + 31 + 10 + 10 +
# 14 + 22 + 16 + 5) and four left unclassified
PAPER_GROUP_COUNTS = {
    "Output and income": 16,
    "Labor market": 31,
    "Housing": 10,
    "Consumption, orders, and inventories": 10,
    "Money and credit": 14,
    "Interest and exchange rates": 22,
    "Prices": 16,
    "Stock market": 5,
}


def describe(df):
    out = pd.DataFrame(
        {
            "mean": df.mean(),
            "std": df.std(),
            "min": df.min(),
            "max": df.max(),
            "AR(1)": df.apply(lambda s: s.autocorr(1)),
        }
    )
    out["N"] = df.notna().sum()
    return out


def returns_summary(data, gsw_xr=None):
    fwd, xr = data["forwards"], data["excess_returns"]
    tab = pd.concat({"Forward rate": describe(fwd), "Excess return": describe(xr)})
    if gsw_xr is not None:
        corr = {c: xr[c].corr(gsw_xr[c].reindex(xr.index)) for c in xr.columns}
        tab["corr. with GSW"] = np.nan
        for c, v in corr.items():
            tab.loc[("Excess return", c), "corr. with GSW"] = v
    return tab


def macro_summary(data):
    groups = data["macro_groups"]["group"].map(lambda g: GROUP_NAMES[int(g)])
    ours = groups.value_counts()
    tab = pd.DataFrame(
        {
            "paper": pd.Series(PAPER_GROUP_COUNTS),
            "ours": ours.reindex(PAPER_GROUP_COUNTS.keys()).fillna(0).astype(int),
        }
    )
    tab.loc["Total"] = tab.sum()
    return tab


def plot_coverage(raw_macro, info, yields, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    info = info.dropna(subset=["group"]).sort_values("group")
    cols = [c for c in info.index if c in raw_macro.columns]
    avail = raw_macro[cols].notna().astype(float)
    avail.index = pd.to_datetime(avail.index)
    avail = avail.loc["1960":]
    y_avail = yields[["y1", "y10"]].notna().all(axis=1).astype(float)
    y_avail = y_avail.reindex(avail.index, method="nearest").to_numpy()

    fig, (ax0, ax1) = plt.subplots(
        2, 1, figsize=(12, 9), gridspec_kw={"height_ratios": [1, 12]}, sharex=True
    )
    x = matplotlib.dates.date2num(avail.index.to_pydatetime())
    extent = [x[0], x[-1], 0, 1]
    ax0.imshow(
        y_avail[None, :], aspect="auto", cmap="Greys", extent=extent, vmin=0, vmax=1
    )
    ax0.set_yticks([])
    ax0.set_title(f"Yield curve ({YIELD_SOURCE}): 1- to 10-year yields available")
    ax1.imshow(
        avail.T.to_numpy(),
        aspect="auto",
        cmap="Greys",
        interpolation="nearest",
        extent=[x[0], x[-1], len(cols), 0],
        vmin=0,
        vmax=1,
    )
    grp = info.loc[cols, "group"].astype(int).to_numpy()
    ticks, labels = [], []
    for g in np.unique(grp):
        pos = np.flatnonzero(grp == g)
        ax1.axhline(pos[-1] + 1, color="tab:red", linewidth=0.5)
        ticks.append(pos.mean() + 0.5)
        labels.append(f"{GROUP_NAMES[g]} ({len(pos)})")
    ax1.set_yticks(ticks)
    ax1.set_yticklabels(labels, fontsize=8)
    ax1.set_title(
        f"Macro panel availability, {len(cols)} series by McCracken-Ng group "
        "(black = observed; dashed = sample, solid = OOS start)"
    )
    for ax in (ax0, ax1):
        for d, style in ((SAMPLE_START, "--"), (OOS_START, "-"), (SAMPLE_END, "--")):
            ax.axvline(
                matplotlib.dates.date2num(pd.Period(d, "M").to_timestamp()),
                color="tab:blue",
                linestyle=style,
                linewidth=1,
            )
    ax1.xaxis_date()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    from build_bbt_dataset import excess_returns, load_dataset, load_monthly_yields
    from pull_fred_md import load_fred_md

    data = load_dataset()
    yields = load_monthly_yields()
    gsw_xr = None
    if YIELD_SOURCE != "gsw" and (DATA_DIR / "fed_yield_curve.parquet").exists():
        gsw_xr = excess_returns(load_monthly_yields("gsw"))
    raw, info = load_fred_md()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    t1 = returns_summary(data, gsw_xr)
    t1.round(3).to_csv(OUTPUT_DIR / "data_summary_returns.csv")
    (OUTPUT_DIR / "data_summary_returns.tex").write_text(
        t1.round(3).to_latex(float_format="%.3f", na_rep="")
    )
    t2 = macro_summary(data)
    t2.to_csv(OUTPUT_DIR / "data_summary_macro.csv")
    (OUTPUT_DIR / "data_summary_macro.tex").write_text(t2.to_latex())
    plot_coverage(raw, info, yields, OUTPUT_DIR / "data_coverage.png")

    vintage = info["vintage"].iloc[0] if "vintage" in info else "unlabelled"
    print(
        f"Sample {SAMPLE_START} to {SAMPLE_END}, yields: {YIELD_SOURCE}, "
        f"macro source: {info['source'].iloc[0]} (vintage {vintage})"
    )
    with pd.option_context("display.width", 160, "display.precision", 3):
        print(t1.to_string())
        print(t2.to_string())


if __name__ == "__main__":
    main()
