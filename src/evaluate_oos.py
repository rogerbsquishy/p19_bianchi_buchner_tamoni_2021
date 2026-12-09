"""Evaluate out-of-sample forecasts: Tables 1/R1 and 2/R2 and Figure R1.

Ports ``R2OOS`` and ``RSZ_Signif`` from the provided replication code. The
benchmark is the historical-mean forecast produced by ``forecast_oos.py``
(model ``HistoricalMean``), so it uses exactly the training window of the
other models.

    R2OOS = 1 - sum (y - y_hat)^2 / sum (y - y_bar)^2

Significance follows Clark and West (2007) / Rapach, Strauss, and Zhou
(2010): regress ``(y - y_bar)^2 - (y - y_hat)^2 + (y_bar - y_hat)^2`` on a
constant with Newey-West (12 lags) standard errors and report the one-sided
p-value. As in the paper, p-values are shown only when R2OOS > 0.

The "EW" column is the equal-weighted portfolio of the six bonds: its return
is the average excess return across maturities and its forecast is the average
forecast.

Forecast combinations (corrigendum Tables R1 and R2) are built here from the
saved network forecasts: an equal-weighted average across all networks of a
table, and an average weighted by the inverse of each network's validation
loss at each origin.

Outputs (in ``OUTPUT_DIR``, with a ``_lookahead`` suffix when
``BBT_NO_LOOKAHEAD=False``):

- ``table1_r2oos.csv`` / ``table2_r2oos.csv``: R2OOS (percent) and p-values
  for every row, maturity, and EW, in the paper's row order.
- ``table1_r2oos.tex`` / ``table2_r2oos.tex``: LaTeX tables in the paper's
  layout.
- ``r2oos_vs_paper.csv``: our R2OOS next to the target table (corrigendum for
  the default timing, original paper for the look-ahead timing). Not written
  for the extended sample (``_ext``): the published tables end in 2017:12.
- ``figure_r1_sse.png``: cumulative difference in squared forecast errors
  versus the benchmark for the 10-year bond (corrigendum Figure R1).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import t as tdist

from forecast_oos import FORECAST_DIR, NO_LOOKAHEAD, RUN_SUFFIX, SAMPLE_SUFFIX
from paper_tables import COLS, FIGURE_R1_MODELS, TABLE1, TABLE2, all_rows
from settings import config

DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))
BENCHMARK = "HistoricalMean"


def r2_oos(y_true, y_forecast, y_bench):
    """Out-of-sample R^2 relative to a benchmark forecast.

    Observations where any input is missing are ignored.

    >>> y = np.array([1.0, 2.0, 3.0])
    >>> round(r2_oos(y, y, np.zeros(3)), 6)
    1.0
    >>> round(r2_oos(y, np.zeros(3), np.zeros(3)), 6)
    0.0
    """
    y_true, y_forecast, y_bench = map(np.asarray, (y_true, y_forecast, y_bench))
    ok = ~(np.isnan(y_true) | np.isnan(y_forecast) | np.isnan(y_bench))
    ss_res = np.sum(np.square(y_true[ok] - y_forecast[ok]))
    ss_tot = np.sum(np.square(y_true[ok] - y_bench[ok]))
    return float(1 - ss_res / ss_tot)


def clark_west_pvalue(y_true, y_forecast, y_bench, maxlags=12):
    """One-sided p-value for H0: R2OOS <= 0 (``RSZ_Signif`` in provided code)."""
    y_true, y_forecast, y_bench = map(np.asarray, (y_true, y_forecast, y_bench))
    ok = ~(np.isnan(y_true) | np.isnan(y_forecast) | np.isnan(y_bench))
    y, f, b = y_true[ok], y_forecast[ok], y_bench[ok]
    adj = np.square(y - b) - np.square(y - f) + np.square(b - f)
    res = sm.OLS(adj, np.ones_like(adj)).fit(
        cov_type="HAC", cov_kwds={"maxlags": maxlags}
    )
    return float(1 - tdist.cdf(res.tvalues[0], res.nobs - 1))


def with_ew(df):
    """Append the equal-weighted portfolio column ``EW`` (row mean)."""
    out = df.copy()
    out["EW"] = df.mean(axis=1)
    return out


def build_common_sample(forecasts, realized, models, benchmark=BENCHMARK):
    """Line up realized returns, the benchmark and every model on the same origins.

    An origin is kept only when the realized return, the benchmark and every
    model have a value for every maturity, so all models are scored on
    identical realized dates. The ``EW`` column is added after the dates are
    chosen. Used by the crisis extension (#14, #15).

    Args:
        forecasts (dict of pd.DataFrame): Forecasts by model name, one row per
            origin and one column per maturity.
        realized (pd.DataFrame): Realized excess returns, row t holding the
            return from t to t + 12 (the same index as the forecasts).
        models (dict): Label -> model name in ``forecasts``.
        benchmark (str): Name of the benchmark forecast.

    Returns:
        dict of pd.DataFrame: ``"realized"``, ``"benchmark"`` and one entry per
            model label, all with the same index and columns (maturities and EW).
    """
    frames = {
        "realized": realized,
        "benchmark": forecasts[benchmark],
        **{label: forecasts[name] for label, name in models.items()},
    }
    columns = list(forecasts[benchmark].columns)
    has_all = pd.concat(
        [f.reindex(columns=columns).notna().all(axis=1) for f in frames.values()],
        axis=1,
        join="inner",
    ).all(axis=1)
    origins = has_all.index[has_all.to_numpy()]
    return {key: with_ew(f.loc[origins, columns]) for key, f in frames.items()}


def load_forecasts(forecast_dir=FORECAST_DIR):
    forecast_dir = Path(forecast_dir)
    return {p.stem: pd.read_parquet(p) for p in sorted(forecast_dir.glob("*.parquet"))}


def load_agg_val_loss(name, index, forecast_dir=FORECAST_DIR):
    """Per-origin validation loss of a network's averaged ensemble."""
    path = Path(forecast_dir) / f"{name}_members.npz"
    if not path.exists():
        return None
    z = np.load(path)
    s = pd.Series(np.nan, index=index)
    s.iloc[z["origins"]] = z["agg_val_loss"]
    return s


def add_combinations(forecasts, forecast_dir=FORECAST_DIR):
    """Add the EW and inverse-validation-loss NN combinations per table."""
    from bbt_nn import NN_FWD_MODELS, NN_MACRO_MODELS

    for tag, names in (("fwd", NN_FWD_MODELS), ("macro", NN_MACRO_MODELS)):
        names = [n for n in names if n in forecasts]
        if len(names) < 2:
            continue
        stack = np.stack([forecasts[n].to_numpy() for n in names])  # (N, T, M)
        index, columns = forecasts[names[0]].index, forecasts[names[0]].columns
        forecasts[f"NNavgEW_{tag}"] = pd.DataFrame(
            stack.mean(axis=0), index=index, columns=columns
        )
        losses = [load_agg_val_loss(n, index, forecast_dir) for n in names]
        if all(v is not None for v in losses):
            w = 1.0 / np.stack([v.to_numpy() for v in losses])  # (N, T)
            w = w / w.sum(axis=0, keepdims=True)
            forecasts[f"NNavgVL_{tag}"] = pd.DataFrame(
                np.einsum("nt,ntm->tm", w, stack), index=index, columns=columns
            )
    return forecasts


def evaluate(forecasts, realized, benchmark=BENCHMARK):
    """R2OOS (percent) and p-values for every model, maturity, and EW."""
    bench = forecasts[benchmark]
    oos = bench.dropna(how="all").index
    y = with_ew(realized.loc[oos])
    b = with_ew(bench.loc[oos])
    r2, pv = {}, {}
    for name, fc in forecasts.items():
        if name == benchmark:
            continue
        f = with_ew(fc.loc[oos])
        r2[name] = {c: 100 * r2_oos(y[c], f[c], b[c]) for c in y.columns}
        pv[name] = {c: clark_west_pvalue(y[c], f[c], b[c]) for c in y.columns}
    return pd.DataFrame(r2).T, pd.DataFrame(pv).T


def table_frame(table, r2, pv):
    """Rows of a paper table with our R2OOS and p-values (p only if R2 > 0)."""
    rows = []
    for panel, model, label, _, _ in all_rows(table):
        if model not in r2.index:
            continue
        row = {"panel": panel, "model": model, "label": label}
        for c in COLS:
            row[c] = r2.loc[model, c]
        for c in COLS:
            p = pv.loc[model, c]
            row[f"p_{c}"] = p if r2.loc[model, c] > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def _stars(r2, p):
    if not (r2 > 0) or np.isnan(p):
        return ""
    return "^{***}" if p < 0.01 else "^{**}" if p < 0.05 else "^{*}" if p < 0.10 else ""


def to_latex_table(frame, caption):
    """LaTeX tabular in the paper's layout (R2OOS with significance stars)."""
    head = " & ".join([f"$xr^{{({c[2:]})}}$" for c in COLS[:-1]] + [r"$xr^{(EW)}$"])
    lines = [
        r"\begin{tabular}{l" + "r" * len(COLS) + "}",
        r"\toprule",
        rf"Model & {head} \\",
        r"\midrule",
    ]
    for panel, block in frame.groupby("panel", sort=False):
        lines.append(rf"\multicolumn{{{len(COLS) + 1}}}{{l}}{{\textit{{{panel}}}}} \\")
        for _, row in block.iterrows():
            cells = " & ".join(
                f"${row[c]:.1f}{_stars(row[c], row[f'p_{c}'])}$" for c in COLS
            )
            lines.append(rf"\quad {row['label']} & {cells} \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [
        r"\end{tabular}",
        "",
        f"% {caption}",
        "% R2OOS in percent relative to the historical mean. Stars (shown only",
        "% when R2OOS > 0): Clark-West one-sided p-value < 0.10 (*), 0.05 (**),",
        "% 0.01 (***).",
    ]
    return "\n".join(lines)


def versus_paper(r2, no_lookahead=NO_LOOKAHEAD):
    """Our R2OOS next to the published row it replicates, with the gap.

    The target is the corrigendum for the default timing and the original
    paper for the look-ahead timing.
    """
    target = "corrigendum" if no_lookahead else "original"
    rows = []
    for table_name, table in (("Table 1", TABLE1), ("Table 2", TABLE2)):
        for panel, model, label, orig, corr in all_rows(table):
            paper = corr if no_lookahead else orig
            if paper is None or model not in r2.index:
                continue
            for c, p in zip(COLS, paper):
                rows.append(
                    {
                        "table": table_name,
                        "model": model,
                        "label": label,
                        "column": c,
                        "ours": r2.loc[model, c],
                        target: p,
                        "gap": r2.loc[model, c] - p,
                    }
                )
    return pd.DataFrame(rows)


def plot_figure_r1(forecasts, realized, path, benchmark=BENCHMARK, maturity="xr10"):
    """Corrigendum Figure R1: cumulative scaled squared-error difference."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bench = forecasts[benchmark][maturity].dropna()
    y = realized.loc[bench.index, maturity]
    scale = (len(y) - 1) * y.var()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    titles = {
        "fwd": "Neural net, forward rates, 10-year maturity",
        "macro": "Neural net, macro + fwd rates, 10-year maturity",
    }
    for ax, (tag, model) in zip(axes, FIGURE_R1_MODELS.items()):
        if model in forecasts:
            f = forecasts[model].loc[bench.index, maturity]
            diff = (np.square(y - bench) - np.square(y - f)) / scale
            ax.plot(diff.index, diff.cumsum(), linewidth=1.2, label=model)
            ax.legend(fontsize=8)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(titles[tag], fontsize=10)
    axes[0].set_ylabel("Cumulative scaled SSE(EH) - SSE(model)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    from build_bbt_dataset import load_dataset

    data = load_dataset()
    realized = data["excess_returns"]
    forecasts = load_forecasts()
    if BENCHMARK not in forecasts:
        raise FileNotFoundError(
            f"Run `python src/forecast_oos.py --models {BENCHMARK}` first."
        )
    forecasts = add_combinations(forecasts)
    r2, pv = evaluate(forecasts, realized)

    oos = forecasts[BENCHMARK].dropna(how="all").index
    timing = "no look-ahead (corrigendum)" if NO_LOOKAHEAD else "look-ahead (original)"
    caption = f"Forecast origins {oos[0]:%Y:%m}--{oos[-1]:%Y:%m}, {timing} timing."

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for i, table in ((1, TABLE1), (2, TABLE2)):
        frame = table_frame(table, r2, pv)
        frame.round(4).to_csv(OUTPUT_DIR / f"table{i}_r2oos{RUN_SUFFIX}.csv")
        (OUTPUT_DIR / f"table{i}_r2oos{RUN_SUFFIX}.tex").write_text(
            to_latex_table(frame, f"Table {i}. {caption}")
        )
        with pd.option_context("display.width", 160, "display.precision", 1):
            print(f"\nTable {i}: R2OOS (%), {caption}")
            print(frame[["label", *COLS]].to_string())

    if SAMPLE_SUFFIX:
        # The published tables end in 2017:12, so a gap to them on a longer
        # sample would measure the sample, not the replication.
        print("\nExtended sample: no comparison with the published tables.")
    else:
        vs = versus_paper(r2)
        vs.round(2).to_csv(OUTPUT_DIR / f"r2oos_vs_paper{RUN_SUFFIX}.csv", index=False)
        summary = vs.groupby(["table", "model"], sort=False)["gap"].apply(
            lambda g: g.abs().mean()
        )
        print("\nMean absolute gap to the published table (pp):")
        print(summary.round(1).to_string())

    plot_figure_r1(forecasts, realized, OUTPUT_DIR / f"figure_r1_sse{RUN_SUFFIX}.png")


if __name__ == "__main__":
    main()
