"""Compare the replication sample with the extended sample (issue #12).

Does the corrected (corrigendum-timing) result hold on a longer sample? Four
windows answer it, all from forecasts already on disk:

    A  replication     paper forecasts, origins 1989:01 to 2017:12
    B  extended        extended forecasts, 1989:01 to 2024:12
    C  extended, trimmed   extended forecasts cut back to 1989:01 to 2017:12
    D  post-publication    extended forecasts, 2018:01 to 2024:12
    E  extended, no 2020   window B without the 2020 origins

Window E is a robustness check. After the 2020 macro shock several macro models
forecast returns of hundreds of percent (one reaches 7,000 percent in 2020:04),
and a few origins then decide a model's R2OOS. The models are still trained
on 2020; only those origins are left out of the scoring.

Window C is the like-for-like check. The extended forecasts are not a pure
continuation of the replication: the extension drops one macro series
(``MZMSL``) and re-estimates the networks with new seeds, so macro models and
networks differ from A even on the months both cover (yields-only linear
models do not). Comparing A with C isolates that change; comparing C with B
and D isolates the new months.

Outputs (``OUTPUT_DIR``):

- ``sample_comparison_r2oos.csv/.tex``: EW R2OOS (percent) and its rank within
  Table 1/R1 or 2/R2 in each window, with the Clark-West p-value of the EW
  column.
- ``sample_comparison_summary.csv/.tex``: per table and window, how many models
  beat the historical mean, how many do so significantly, the Spearman
  correlation of the ranking with window A, and the best model.
- ``sample_comparison_cer.csv/.tex``: Table R3 Panel A certainty-equivalent
  returns for the 10-year bond and the six-bond allocation in each window.
- ``sample_comparison_peaks.csv``: the largest 10-year forecast of every model
  at the 2020 origins left out of window E.

Run without ``--BBT_SAMPLE``: both samples are read by name, so the flag has no
effect. The economic-value windows reuse the utilities of the full run and only
restrict which origins are averaged, which is valid because the covariance
estimate at an origin uses only errors realized by then.
"""

import copy
from pathlib import Path

import numpy as np
import pandas as pd

from build_bbt_dataset import dataset_files
from evaluate_oos import BENCHMARK, add_combinations, evaluate, load_forecasts
from paper_tables import TABLE1, TABLE2, all_rows
from portfolio import Allocation, table5
from settings import SAMPLES, config

DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))

PAPER_END = pd.Period(SAMPLES["paper"]["end"], "M")
EXT_END = pd.Period(SAMPLES["extended"]["end"], "M")
POST_START = PAPER_END + 1

# Origins left out of window E: the year of the 2020 macro shock
EXCLUDE_2020 = ("2020-01", "2020-12")

# window -> (sample, first origin, last origin, origins left out, description)
WINDOWS = {
    "A": ("paper", None, None, None, f"Replication, 1989:01--{PAPER_END:%Y:%m}"),
    "B": ("extended", None, None, None, f"Extended, 1989:01--{EXT_END:%Y:%m}"),
    "C": (
        "extended",
        None,
        str(PAPER_END),
        None,
        f"Extended, cut to 1989:01--{PAPER_END:%Y:%m}",
    ),
    "D": (
        "extended",
        str(POST_START),
        None,
        None,
        f"Post-publication, {POST_START:%Y:%m}--{EXT_END:%Y:%m}",
    ),
    "E": ("extended", None, None, EXCLUDE_2020, "Extended, without the 2020 origins"),
}
TABLES = {"Table 1/R1": TABLE1, "Table 2/R2": TABLE2}
SIGNIFICANCE = 0.10


def origins_in(index, start=None, end=None, exclude=None):
    """The origins of ``index`` from ``start`` to ``end`` (inclusive month
    strings, ``None`` = open), without those in the ``exclude`` range.

    >>> idx = pd.date_range("2000-01-31", periods=6, freq="ME")
    >>> [f"{d:%m}" for d in origins_in(idx, "2000-02", "2000-06", ("2000-04", "2000-05"))]
    ['02', '03', '06']
    """
    kept = pd.Series(index, index=index).loc[start:end]
    if exclude is not None:
        kept = kept.drop(kept.loc[exclude[0] : exclude[1]].index)
    return pd.DatetimeIndex(kept.index)


def slice_window(frames, start=None, end=None, exclude=None):
    """Restrict every forecast frame to the origins of a window (``origins_in``).

    >>> idx = pd.date_range("2000-01-31", periods=6, freq="ME")
    >>> out = slice_window({"m": pd.DataFrame({"xr2": range(6)}, index=idx)}, "2000-03", "2000-05")
    >>> out["m"]["xr2"].tolist()
    [2, 3, 4]
    """
    return {name: f.loc[origins_in(f.index, start, end, exclude)] for name, f in frames.items()}


def restrict(alloc, start=None, end=None, exclude=None):
    """Copy of an ``Allocation`` that averages utilities over fewer origins.

    The utilities themselves are kept (they are shared with ``alloc``): the
    covariance at an origin uses only errors realized by then, so cutting the
    sample afterwards does not change them.
    """
    out = copy.copy(alloc)
    out.oos = origins_in(alloc.oos, start, end, exclude)
    return out


def window_scores(forecasts, realized, start=None, end=None, exclude=None):
    """R2OOS and Clark-West p-values (EW column) of every model in a window."""
    f = slice_window(forecasts, start, end, exclude)
    r2, pv = evaluate(f, realized)
    origins = f[BENCHMARK].dropna(how="all").index
    return r2, pv, origins


def ranked_table(scores):
    """EW R2OOS, its p-value and its rank in each window, for every table row.

    ``scores`` maps a window name to ``(r2, pv)``. A row is kept when every
    window has a forecast for it. Ranks run within a table, 1 = highest R2OOS.
    """
    rows = []
    for table_name, table in TABLES.items():
        for _panel, model, label, _orig, _corr in all_rows(table):
            if not all(model in r2.index for r2, _ in scores.values()):
                continue
            row = {"table": table_name, "model": model, "label": label}
            for w, (r2, pv) in scores.items():
                row[f"EW_{w}"] = r2.loc[model, "EW"]
                row[f"p_{w}"] = pv.loc[model, "EW"]
            rows.append(row)
    out = pd.DataFrame(rows).set_index(["table", "model"])
    for w in scores:
        out[f"rank_{w}"] = (
            out.groupby("table")[f"EW_{w}"].rank(ascending=False, method="min").astype(int)
        )
    return out


def summarize(ranked, origins):
    """One row per table and window: models above the historical mean, how
    many significantly, rank agreement with window A, and the best model."""
    rows = []
    for table_name, block in ranked.groupby("table", sort=False):
        for w, idx in origins.items():
            ew, p = block[f"EW_{w}"], block[f"p_{w}"]
            best = ew.idxmax()
            rows.append(
                {
                    "table": table_name,
                    "window": w,
                    "origins": len(idx),
                    "models": len(block),
                    "positive": int((ew > 0).sum()),
                    "significant": int(((ew > 0) & (p < SIGNIFICANCE)).sum()),
                    "spearman_vs_A": float(ew.corr(block["EW_A"], method="spearman")),
                    "best_model": block.loc[best, "label"],
                    "best_EW": float(ew.loc[best]),
                }
            )
    return pd.DataFrame(rows).set_index(["table", "window"])


def peak_forecasts(forecasts, exclude=EXCLUDE_2020, maturity="xr10"):
    """Largest absolute forecast (percent) of every model at the origins of a
    range, largest first. Window E leaves these origins out.

    >>> idx = pd.date_range("2020-01-31", periods=3, freq="ME")
    >>> f = {"a": pd.DataFrame({"xr10": [1.0, -9.0, 2.0]}, index=idx),
    ...      "b": pd.DataFrame({"xr10": [5.0, 1.0, 0.0]}, index=idx)}
    >>> peak_forecasts(f, ("2020-02", "2020-03")).to_dict()
    {'a': 9.0, 'b': 1.0}
    """
    peaks = {m: f.loc[exclude[0] : exclude[1], maturity].abs().max() for m, f in forecasts.items()}
    return pd.Series(peaks).sort_values(ascending=False).rename("peak forecast (%)")


def cer_comparison(allocations):
    """CER (percent) of every Table R3 Panel A row in each window.

    ``allocations`` maps a window name to an ``Allocation`` already restricted
    to that window. Long format: one row per table row, asset set, forecast
    set (forward rates, forward rates + macro, difference) and window.
    """
    rows = []
    for w, alloc in allocations.items():
        frame = table5(alloc, "corrigendum")
        for label, r in frame.iterrows():
            for key in ("2y", "10y", "All"):
                for tag in ("fwd", "macro", "delta"):
                    rows.append(
                        {
                            "row": label,
                            "assets": key,
                            "forecasts": tag,
                            "window": w,
                            "cer": r[f"{key}_{tag}"],
                            "p": r[f"{key}_{tag}_p"],
                        }
                    )
    return pd.DataFrame(rows)


def r2_latex(ranked, windows):
    """LaTeX tabular: EW R2OOS and its rank by window, in the paper's row order."""
    n = len(windows)
    head = " & ".join(windows)
    lines = [
        r"\begin{tabular}{l" + "r" * (2 * n) + "}",
        r"\toprule",
        rf" & \multicolumn{{{n}}}{{c}}{{EW $R^2_{{OOS}}$ (\%)}} & \multicolumn{{{n}}}{{c}}{{Rank}} \\",
        rf"\cmidrule(lr){{2-{n + 1}}}\cmidrule(lr){{{n + 2}-{2 * n + 1}}}",
        rf"Model & {head} & {head} \\",
        r"\midrule",
    ]
    for table_name, block in ranked.groupby("table", sort=False):
        lines.append(rf"\multicolumn{{{2 * n + 1}}}{{l}}{{\textit{{{table_name}}}}} \\")
        for _, row in block.iterrows():
            ew = " & ".join(_starred(row[f"EW_{w}"], row[f"p_{w}"]) for w in windows)
            rk = " & ".join(str(row[f"rank_{w}"]) for w in windows)
            lines.append(rf"\quad {row['label']} & {ew} & {rk} \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [
        r"\end{tabular}",
        "",
        "% " + "; ".join(f"{w} = {WINDOWS[w][4]}" for w in windows) + ".",
        "% Stars (shown only when R2OOS > 0): Clark-West one-sided p-value < 0.10 (*),",
        "% 0.05 (**), 0.01 (***). Rank 1 = highest EW R2OOS within the table.",
    ]
    return "\n".join(lines)


def _starred(r2, p):
    """``12.3^{**}`` for a positive R2OOS with its Clark-West stars."""
    stars = ""
    if r2 > 0 and not np.isnan(p):
        stars = "^{***}" if p < 0.01 else "^{**}" if p < 0.05 else "^{*}" if p < 0.10 else ""
    return f"${r2:.1f}{stars}$"


def summary_latex(summary):
    """LaTeX tabular for ``summarize()``."""
    lines = [
        r"\begin{tabular}{llrrrrrl}",
        r"\toprule",
        r"Table & Window & Origins & Models & $R^2_{OOS}>0$ & Significant"
        r" & Rank corr. with A & Best model (EW $R^2_{OOS}$) \\",
        r"\midrule",
    ]
    for table_name, block in summary.groupby("table", sort=False):
        for (_, w), r in block.iterrows():
            lines.append(
                f"{table_name} & {w} & {r['origins']} & {r['models']} & {r['positive']}"
                f" & {r['significant']} & {r['spearman_vs_A']:.2f}"
                f" & {r['best_model']} ({r['best_EW']:.1f}) \\\\"
            )
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [
        r"\end{tabular}",
        "",
        f"% Significant: EW R2OOS > 0 with Clark-West one-sided p-value < {SIGNIFICANCE}.",
        "% Windows: " + "; ".join(f"{w} = {WINDOWS[w][4]}" for w in WINDOWS) + ".",
    ]
    return "\n".join(lines)


def cer_latex(cer, windows):
    """LaTeX tabular: Table R3 Panel A CER by window, 10-year bond and six-bond allocation."""
    n = len(windows)
    head = " & ".join(windows)
    lines = [
        r"\begin{tabular}{l" + "r" * (2 * n) + "}",
        r"\toprule",
        rf" & \multicolumn{{{n}}}{{c}}{{Forward rates}} & \multicolumn{{{n}}}{{c}}{{Fwd rates + macro}} \\",
        rf"\cmidrule(lr){{2-{n + 1}}}\cmidrule(lr){{{n + 2}-{2 * n + 1}}}",
        rf"Model & {head} & {head} \\",
        r"\midrule",
    ]
    for assets, title in (("10y", "10-year maturity"), ("All", "All maturities (multivariate)")):
        lines.append(rf"\multicolumn{{{2 * n + 1}}}{{l}}{{\textit{{{title}}}}} \\")
        block = cer[(cer["assets"] == assets) & cer["forecasts"].isin(["fwd", "macro"])]
        wide = block.pivot_table(
            index="row", columns=["forecasts", "window"], values="cer", sort=False
        )
        for label, r in wide.iterrows():
            cells = [
                "" if pd.isna(r.get((tag, w))) else f"{r[(tag, w)]:.2f}"
                for tag in ("fwd", "macro")
                for w in windows
            ]
            lines.append(rf"\quad {label} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [
        r"\end{tabular}",
        "",
        "% Annualized CER gain over the expectations-hypothesis investor, percent, gamma = 5.",
        "% Windows: " + "; ".join(f"{w} = {WINDOWS[w][4]}" for w in windows) + ".",
    ]
    return "\n".join(lines)


def load_sample(sample):
    """Forecasts (with the network combinations) and realized returns of a sample."""
    suffix = SAMPLES[sample]["suffix"]
    forecast_dir = DATA_DIR / f"oos_forecasts{suffix}"
    realized = pd.read_parquet(DATA_DIR / dataset_files(suffix)["excess_returns"])
    forecasts = add_combinations(load_forecasts(forecast_dir), forecast_dir)
    return forecasts, realized


def main():
    samples = {name: load_sample(name) for name in ("paper", "extended")}

    scores, origins = {}, {}
    for w, (sample, start, end, exclude, _) in WINDOWS.items():
        forecasts, realized = samples[sample]
        r2, pv, origins[w] = window_scores(forecasts, realized, start, end, exclude)
        scores[w] = (r2, pv)

    ranked = ranked_table(scores)
    summary = summarize(ranked, origins)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ranked.round(4).to_csv(OUTPUT_DIR / "sample_comparison_r2oos.csv")
    (OUTPUT_DIR / "sample_comparison_r2oos.tex").write_text(r2_latex(ranked, list(WINDOWS)))
    summary.round(4).to_csv(OUTPUT_DIR / "sample_comparison_summary.csv")
    (OUTPUT_DIR / "sample_comparison_summary.tex").write_text(summary_latex(summary))

    allocs = {
        sample: Allocation(forecasts, realized, no_lookahead=True)
        for sample, (forecasts, realized) in samples.items()
    }
    windowed = {
        w: restrict(allocs[sample], start, end, exclude)
        for w, (sample, start, end, exclude, _) in WINDOWS.items()
    }
    cer = cer_comparison(windowed)
    cer.round(4).to_csv(OUTPUT_DIR / "sample_comparison_cer.csv", index=False)
    (OUTPUT_DIR / "sample_comparison_cer.tex").write_text(cer_latex(cer, list(WINDOWS)))

    peaks = peak_forecasts({m: f for m, f in samples["extended"][0].items() if m != BENCHMARK})
    peaks.round(2).rename_axis("model").to_csv(OUTPUT_DIR / "sample_comparison_peaks.csv")

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("EW R2OOS summary by window")
        print(summary.round(2).to_string())
        print("\nCER, 10-year bond, forward rates + macro")
        show = cer[(cer["assets"] == "10y") & (cer["forecasts"] == "macro")]
        print(show.pivot_table(index="row", columns="window", values="cer", sort=False).round(2))


if __name__ == "__main__":
    main()
