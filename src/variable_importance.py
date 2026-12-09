"""Figure 5: relative importance of the macro variables.

Following Section 4.3 of the paper, the importance of input ``i`` for the
``n``-year bond is the absolute gradient of the network forecast with
respect to that input, evaluated at the in-sample mean of the inputs
(equation 7). It is computed at every forecast origin for the
group-ensembled network with a separate forward-rate network
(``Ensem1L_net``, the best network of Table 2), averaged over the members
kept in the ensemble, then averaged over the out-of-sample period.
Gradients are taken with respect to the inputs after scaling to [-1, 1], so
they are comparable across series.

Panels (a) and (b): the 20 most important series for the 2- and 10-year
bonds, labelled with short descriptions from the FRED-MD appendix and the
FRED-MD code in brackets. Panels (c) and (d): importance averaged within each
McCracken-Ng group. Each panel is normalized to sum to one.

Comparison with the paper
-------------------------
The paper describes its Figure 5 in words, not numbers (``FIGURE5_PAPER_FINDINGS``
in ``paper_tables.py``), so we compare rankings with fixed rules:

- "important at every maturity": the group is among our top
  ``TOP_GROUPS`` groups for both the 2- and the 10-year bond;
- "more important for the short end": its share is larger for the 2-year bond
  than for the 10-year bond;
- "more important for the long end": its share is larger for the 10-year bond.

A group the paper discusses but our macro panel lacks (the stock market) is
reported as missing rather than as a disagreement.

Outputs (``OUTPUT_DIR``): ``figure5_variable_importance.png``,
``figure5_variable_importance.csv`` (with descriptions), and
``figure5_paper_comparison.csv`` / ``.tex``.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from forecast_oos import FORECAST_DIR, RUN_SUFFIX
from fred_md_metadata import GROUP_NAMES, describe
from paper_tables import FIGURE5_MODEL, FIGURE5_PAPER_FINDINGS
from settings import config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
MATURITY_INDEX = {"xr2": 0, "xr10": 5}
TOP_GROUPS = 3  # "important at every maturity" = in our top 3 at 2 and 10 years
FINDING_TEXT = {
    "all": "important at every maturity",
    "short": "more important for the short end",
    "long": "more important for the long end",
}


def series_label(series_id):
    """Bar label: description with the FRED-MD code in brackets.

    >>> series_label("USFIRE")
    'Employees: financial activities (USFIRE)'
    """
    return f"{describe(series_id)} ({series_id})"


def paper_comparison(by_group, findings=FIGURE5_PAPER_FINDINGS, top=TOP_GROUPS):
    """Our group ranking next to what the paper says about each group.

    Parameters
    ----------
    by_group : DataFrame with columns ``xr2`` and ``xr10``, normalized group
        importance (rows are group names).

    Returns
    -------
    DataFrame, one row per group the paper names, with our shares (percent)
    and ranks at 2 and 10 years, the paper's finding, and whether ours agrees
    (``"yes"``, ``"no"``, or ``"missing"`` if the group is not in our panel).

    >>> g = pd.DataFrame({"xr2": [0.6, 0.3, 0.1], "xr10": [0.2, 0.3, 0.5]},
    ...                  index=["Labor market", "Prices", "Output and income"])
    >>> c = paper_comparison(g, top=2)
    >>> c.loc[["Labor market", "Prices", "Output and income", "Stock market"],
    ...       "agrees"].tolist()
    ['yes', 'yes', 'yes', 'missing']
    """
    ranks = by_group.rank(ascending=False, method="min")
    rows = []
    for group, finding in findings.items():
        row = {
            "group": group,
            "paper finding": FINDING_TEXT.get(finding, "not discussed"),
        }
        if group not in by_group.index:
            rows.append({**row, "agrees": "missing" if finding else ""})
            continue
        two, ten = by_group.loc[group, "xr2"], by_group.loc[group, "xr10"]
        r2, r10 = int(ranks.loc[group, "xr2"]), int(ranks.loc[group, "xr10"])
        if finding == "all":
            ok = r2 <= top and r10 <= top
        elif finding == "short":
            ok = two > ten
        elif finding == "long":
            ok = ten > two
        else:
            ok = None
        rows.append(
            {
                **row,
                "share 2y (%)": 100 * two,
                "rank 2y": r2,
                "share 10y (%)": 100 * ten,
                "rank 10y": r10,
                "agrees": "" if ok is None else ("yes" if ok else "no"),
            }
        )
    return pd.DataFrame(rows).set_index("group")


def comparison_latex(comp, n_groups):
    """LaTeX tabular of ``paper_comparison`` for the report."""
    lines = [
        r"\begin{tabular}{lrrrrll}",
        r"\toprule",
        r" & \multicolumn{2}{c}{2-year bond} & \multicolumn{2}{c}{10-year bond} & & \\",
        r"Group & Share (\%) & Rank & Share (\%) & Rank & Paper's finding & Agrees \\",
        r"\midrule",
    ]
    for group, r in comp.iterrows():
        if pd.isna(r.get("rank 2y")):
            cells = ["--", "--", "--", "--"]
        else:
            cells = [
                f"{r['share 2y (%)']:.1f}",
                f"{int(r['rank 2y'])}",
                f"{r['share 10y (%)']:.1f}",
                f"{int(r['rank 10y'])}",
            ]
        name = group.replace("&", r"\&")
        lines.append(
            f"{name} & "
            + " & ".join(cells)
            + f" & {r['paper finding']} & {r['agrees']} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        "",
        f"% Ranks among our {n_groups} groups. Rules: see src/variable_importance.py.",
    ]
    return "\n".join(lines)


def importance_table(grads, series, groups, columns):
    """Average absolute gradients over origins.

    Parameters
    ----------
    grads : array (n_origins, K, M)
    series : list of K series names; groups : K group numbers;
    columns : M maturity names.

    Returns
    -------
    by_series : DataFrame (K x M), each column normalized to sum to one.
    by_group : DataFrame (groups x M), group averages, normalized.
    """
    avg = np.nanmean(grads, axis=0)  # (K, M)
    by_series = pd.DataFrame(avg, index=series, columns=columns)
    by_series["group"] = [GROUP_NAMES.get(int(g), str(g)) for g in groups]
    by_group = by_series.groupby("group").mean()
    by_series = by_series.drop(columns="group")
    return by_series / by_series.sum(), by_group / by_group.sum()


def plot(by_series, by_group, path, top=20):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Drawn close to the size it is printed at (the report's text width), so the labels stay legible
    fig, axes = plt.subplots(2, 2, figsize=(13, 11), layout="constrained")
    for col, (ax_s, ax_g), years in (
        ("xr2", axes[:, 0], 2),
        ("xr10", axes[:, 1], 10),
    ):
        s = by_series[col].sort_values(ascending=False).head(top)[::-1]
        ax_s.barh([series_label(c) for c in s.index], s.values, color="#4C72B0")
        ax_s.set_title(
            f"({'a' if years == 2 else 'b'}) Top {top} series, {years}-year bond",
            fontsize=12,
        )
        g = by_group[col].sort_values()
        ax_g.barh(g.index, g.values, color="#55A868")
        ax_g.set_title(
            f"({'c' if years == 2 else 'd'}) By group, {years}-year bond", fontsize=12
        )
        for ax in (ax_s, ax_g):
            ax.set_xlabel("Relative importance", fontsize=11)
            ax.tick_params(axis="x", labelsize=10)
            ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax_s.tick_params(axis="y", labelsize=9.5)
        ax_g.tick_params(axis="y", labelsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    from build_bbt_dataset import load_dataset

    data = load_dataset()
    path = Path(FORECAST_DIR) / f"{FIGURE5_MODEL}_members.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Run `python src/forecast_oos.py --models {FIGURE5_MODEL}` first."
        )
    z = np.load(path)
    grads = z["grads"]
    # Use the series the network was trained on (stored with the gradients);
    # a cached run may come from a different macro panel than the local one.
    series = (
        [str(s) for s in z["series"]]
        if "series" in z.files
        else list(data["macro"].columns)
    )
    groups_all = data["macro_groups"]["group"]
    from fred_md_metadata import FRED_MD_METADATA

    groups = np.array(
        [groups_all.get(s, FRED_MD_METADATA["group"].get(s, np.nan)) for s in series]
    )
    cols = list(data["excess_returns"].columns)
    by_series, by_group = importance_table(grads, series, groups, cols)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = pd.concat(
        {"series": by_series[["xr2", "xr10"]], "group": by_group[["xr2", "xr10"]]}
    )
    out["description"] = [
        describe(name) if kind == "series" else name for kind, name in out.index
    ]
    out.round(5).to_csv(OUTPUT_DIR / f"figure5_variable_importance{RUN_SUFFIX}.csv")
    comp = paper_comparison(by_group[["xr2", "xr10"]])
    comp.round(2).to_csv(OUTPUT_DIR / f"figure5_paper_comparison{RUN_SUFFIX}.csv")
    (OUTPUT_DIR / f"figure5_paper_comparison{RUN_SUFFIX}.tex").write_text(
        comparison_latex(comp, len(by_group))
    )
    plot(
        by_series, by_group, OUTPUT_DIR / f"figure5_variable_importance{RUN_SUFFIX}.png"
    )
    print("Importance by group (normalized):")
    print(by_group[["xr2", "xr10"]].round(3).to_string())
    print("\nComparison with the paper's Figure 5:")
    print(comp.round(1).to_string())


if __name__ == "__main__":
    main()
