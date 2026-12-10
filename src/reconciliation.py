"""Reconciliation of the original paper with the corrigendum.

The corrigendum changes one thing: the training window no longer contains
the 11 annual returns that are not yet realized at the forecast date. Our
pipeline runs both timings (``BBT_NO_LOOKAHEAD=False`` reproduces the
original, the default reproduces the corrigendum), so we can check that this
single switch moves our results from the original tables to the corrigendum
tables.

Reads the outputs of ``evaluate_oos.py`` and ``portfolio.py`` for both
timings and writes (``OUTPUT_DIR``):

- ``reconciliation_r2oos.csv/.tex``: for every row of Tables 1 and 2, the EW
  R2OOS and the mean absolute gap across maturities for (original paper,
  ours with look-ahead) and (corrigendum, ours without look-ahead).
- ``reconciliation_cer.csv``: Table 5 / R3 CERs against their targets.
- ``reconciliation_scatter.png``: our R2OOS against the published value for
  every row and maturity, one panel per timing.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from paper_tables import COLS, REPLICATION_TOLERANCE_PP, TABLE1, TABLE2, all_rows
from settings import config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
MATS = COLS[:-1]


def _load(name):
    path = OUTPUT_DIR / name
    return pd.read_csv(path, index_col=0) if path.exists() else None


def r2_reconciliation():
    runs = {}
    for i in (1, 2):
        runs[(i, "orig")] = _load(f"table{i}_r2oos_lookahead.csv")
        runs[(i, "corr")] = _load(f"table{i}_r2oos.csv")
    rows = []
    for i, table in ((1, TABLE1), (2, TABLE2)):
        for panel, model, label, orig, corr in all_rows(table):
            row = {
                "table": f"Table {i}",
                "panel": panel,
                "model": model,
                "label": label,
            }
            for tag, paper in (("orig", orig), ("corr", corr)):
                ours = runs[(i, tag)]
                have = ours is not None and model in ours.index and paper is not None
                row[f"{tag}_paper_EW"] = paper[-1] if paper is not None else np.nan
                row[f"{tag}_ours_EW"] = ours.loc[model, "EW"] if have else np.nan
                row[f"{tag}_mean_abs_gap"] = (
                    float(
                        np.mean(
                            np.abs(
                                ours.loc[model, MATS].to_numpy() - np.array(paper[:-1])
                            )
                        )
                    )
                    if have
                    else np.nan
                )
            rows.append(row)
    return pd.DataFrame(rows), runs


def mag_cell(gap, tol=REPLICATION_TOLERANCE_PP):
    r"""Format a mean absolute gap, in bold when the row matches (gap within ``tol`` pp).

    >>> mag_cell(2.44), mag_cell(5.0), mag_cell(7.71), mag_cell(float("nan"))
    ('\\textbf{2.4}', '\\textbf{5.0}', '7.7', '')
    """
    if pd.isna(gap):
        return ""
    return rf"\textbf{{{gap:.1f}}}" if gap <= tol else f"{gap:.1f}"


def r2_latex(df):
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Original timing} & \multicolumn{3}{c}{Corrigendum timing} \\",
        r"Model & Paper EW & Ours EW & MAG & Paper EW & Ours EW & MAG \\",
        r"\midrule",
    ]
    f = lambda v: "" if pd.isna(v) else f"{v:.1f}"
    for table, block in df.groupby("table", sort=False):
        lines.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{table}}}}} \\")
        for _, r in block.iterrows():
            cells = [
                f(r["orig_paper_EW"]),
                f(r["orig_ours_EW"]),
                mag_cell(r["orig_mean_abs_gap"]),  # bold: within the replication tolerance
                f(r["corr_paper_EW"]),
                f(r["corr_ours_EW"]),
                mag_cell(r["corr_mean_abs_gap"]),
            ]
            lines.append(rf"\quad {r['label']} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [
        r"\end{tabular}",
        "",
        "% R2OOS (%) of the equal-weighted bond portfolio (EW) and the mean absolute",
        "% gap (MAG, pp) between our R2OOS and the published value across the six",
        "% maturities. Original timing = look-ahead training window as in the",
        "% published paper; corrigendum timing = training targets realized by t.",
        f"% Bold MAG: within the {REPLICATION_TOLERANCE_PP:.0f} pp replication tolerance.",
    ]
    return "\n".join(lines)


def cer_reconciliation():
    out = []
    for layout, fname in (
        ("original", "table5_cer"),
        ("corrigendum", "table5_cer_corrigendum"),
    ):
        suffix = "_lookahead" if layout == "original" else ""
        df = _load(f"{fname}{suffix}.csv")
        if df is None:
            continue
        for row, r in df.iterrows():
            for key in ("2y", "10y", "All"):
                for tag in ("fwd", "macro"):
                    paper = r.get(f"{key}_{tag}_paper", np.nan)
                    if pd.isna(paper):
                        continue
                    out.append(
                        {
                            "target": layout,
                            "row": row,
                            "assets": key,
                            "predictors": tag,
                            "paper": paper,
                            "ours": r.get(f"{key}_{tag}"),
                        }
                    )
    return pd.DataFrame(out)


def plot_scatter(runs, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, tag, title in (
        (axes[0], "orig", "Original paper vs. ours (look-ahead)"),
        (axes[1], "corr", "Corrigendum vs. ours (no look-ahead)"),
    ):
        for i, table, color in ((1, TABLE1, "tab:blue"), (2, TABLE2, "tab:orange")):
            ours = runs[(i, tag)]
            if ours is None:
                continue
            xs, ys = [], []
            for _, model, _, orig, corr in all_rows(table):
                paper = orig if tag == "orig" else corr
                if paper is None or model not in ours.index:
                    continue
                xs += paper[:-1]
                ys += ours.loc[model, MATS].tolist()
            ax.scatter(xs, ys, s=10, alpha=0.6, color=color, label=f"Table {i}")
        lim = [-100, 40]
        ax.plot(lim, lim, color="black", linewidth=0.8)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel("Published R2OOS (%)")
        ax.set_ylabel("Our R2OOS (%)")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    df, runs = r2_reconciliation()
    df.round(2).to_csv(OUTPUT_DIR / "reconciliation_r2oos.csv", index=False)
    (OUTPUT_DIR / "reconciliation_r2oos.tex").write_text(r2_latex(df))
    cer = cer_reconciliation()
    cer.round(3).to_csv(OUTPUT_DIR / "reconciliation_cer.csv", index=False)
    plot_scatter(runs, OUTPUT_DIR / "reconciliation_scatter.png")
    with pd.option_context("display.width", 200, "display.precision", 1):
        print(df.drop(columns=["panel", "label"]).to_string(index=False))
        if len(cer):
            print(cer.to_string(index=False))


if __name__ == "__main__":
    main()
