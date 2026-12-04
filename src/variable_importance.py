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
bonds. Panels (c) and (d): importance averaged within each McCracken-Ng
group. Each panel is normalized to sum to one.

Outputs: ``figure5_variable_importance.png`` and
``figure5_variable_importance.csv`` in ``OUTPUT_DIR``.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from forecast_oos import FORECAST_DIR, RUN_SUFFIX
from fred_md_metadata import GROUP_NAMES
from paper_tables import FIGURE5_MODEL
from settings import config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
MATURITY_INDEX = {"xr2": 0, "xr10": 5}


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

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for col, (ax_s, ax_g), years in (
        ("xr2", axes[:, 0], 2),
        ("xr10", axes[:, 1], 10),
    ):
        s = by_series[col].sort_values(ascending=False).head(top)[::-1]
        ax_s.barh(s.index, s.values, color="#4C72B0")
        ax_s.set_title(
            f"({'a' if years == 2 else 'b'}) Top {top} series, {years}-year bond"
        )
        g = by_group[col].sort_values()
        ax_g.barh(g.index, g.values, color="#55A868")
        ax_g.set_title(f"({'c' if years == 2 else 'd'}) By group, {years}-year bond")
        for ax in (ax_s, ax_g):
            ax.set_xlabel("Relative importance")
            ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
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
    out.round(5).to_csv(OUTPUT_DIR / f"figure5_variable_importance{RUN_SUFFIX}.csv")
    plot(
        by_series, by_group, OUTPUT_DIR / f"figure5_variable_importance{RUN_SUFFIX}.png"
    )
    print("Importance by group (normalized):")
    print(by_group[["xr2", "xr10"]].round(3).to_string())


if __name__ == "__main__":
    main()
