"""Economic value of the forecasts: Table 5 / R3 (Panel A) and Table 6.

Mean-variance investor (Section 5.1 of the paper)
--------------------------------------------------
At each origin ``t`` the investor holds the risky bonds with weights

    w_t = (1 / gamma) * Sigma_{t+1|t}^{-1} * xr_hat_{t+1},   gamma = 5,

(``w = xr_hat / (gamma * sigma^2)`` for a single bond), winsorized to
``-1 <= w <= 2``. ``Sigma_{t+1|t}`` is the Thornton and Valente (2012)
exponentially weighted estimator of the forecast-error covariance with decay
``alpha = 0.05``: weights ``alpha * exp(-alpha * l)`` on the forecast errors
``l`` months back, normalized to sum to one. Only errors that are realized by
``t`` enter (returns realized by ``t`` under the default timing; the provided
code's look-ahead timing uses errors up to ``t - 1``). Before a model has its
own realized out-of-sample errors, the recursive historical-mean errors from
the in-sample period fill the window, the same for every model.

Realized utility is ``u_{t+1} = w_t' xr_{t+1} - gamma / 2 * w_t' Sigma w_t``
with returns in decimals. The certainty equivalent return (CER) of a model is
its average utility minus that of the expectations-hypothesis (historical
mean) investor, in percent per year (returns are annual). Significance uses a
one-sided Diebold and Mariano (1995) test of the utility difference with the
Harvey, Leybourne, and Newbold (1997) small-sample correction for a 12-month
horizon and Newey-West (12 lags) standard errors.

Table 6
-------
Annualized Sharpe ratios of the single-bond (2- or 10-year) mean-variance
portfolio, computed separately for NBER expansion and recession months (FRED
``USREC``, classified by the month of the forecast origin).

Outputs (``OUTPUT_DIR``, ``_lookahead`` suffix for the look-ahead timing):
``table5_cer.csv/.tex`` (original layout), ``table5_cer_corrigendum.csv/.tex``
(R3 layout), ``table6_sharpe.csv/.tex``.
"""

from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import t as tdist

from forecast_oos import NO_LOOKAHEAD, RUN_SUFFIX
from paper_tables import TABLE5_CORRIGENDUM, TABLE5_ORIGINAL, TABLE6
from settings import config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
GAMMA = 5.0
ALPHA = 0.05
W_MIN, W_MAX = -1.0, 2.0
HORIZON = 12
BENCHMARK = "HistoricalMean"
MATS = ["xr2", "xr3", "xr4", "xr5", "xr7", "xr10"]


def expanding_mean_errors(y, gap=HORIZON, min_obs=12):
    """Errors of the recursive historical-mean forecast (no look-ahead).

    The forecast at row ``t`` is the mean of rows ``0 .. t - gap``.

    >>> y = pd.DataFrame({"a": np.arange(30.0)})
    >>> float(expanding_mean_errors(y).iloc[23, 0])  # mean(0..11) = 5.5
    17.5
    """
    mean = y.expanding(min_periods=min_obs).mean().shift(gap)
    return y - mean


def ewma_cov(errors, t, gap, alpha=ALPHA):
    """Thornton-Valente covariance at origin row ``t`` from errors realized by
    ``t`` (rows ``<= t - gap``)."""
    past = errors[: t - gap + 1]
    past = past[~np.isnan(past).any(axis=1)]
    if len(past) == 0:
        return None
    lags = np.arange(len(past))[::-1]
    w = alpha * np.exp(-alpha * lags)
    w = w / w.sum()
    return (past * w[:, None]).T @ past


def realized_utilities(forecast, realized, prefill_errors, assets, gap):
    """Utility series and portfolio excess returns for one model.

    ``forecast`` and ``realized`` are DataFrames (percent) on the full date
    index; ``forecast`` is NaN outside the out-of-sample period.
    """
    f = forecast[assets].to_numpy() / 100
    y = realized[assets].to_numpy() / 100
    errors = prefill_errors[assets].to_numpy() / 100
    oos = ~np.isnan(f).any(axis=1)
    errors = np.where(oos[:, None], y - f, errors)
    util = np.full(len(f), np.nan)
    port = np.full(len(f), np.nan)
    for t in np.flatnonzero(oos):
        S = ewma_cov(errors, t, gap)
        if S is None:
            continue
        w = np.linalg.solve(S, f[t]) / GAMMA
        w = np.clip(w, W_MIN, W_MAX)
        port[t] = w @ y[t]
        util[t] = port[t] - GAMMA / 2 * w @ S @ w
    idx = forecast.index
    return pd.Series(util, index=idx), pd.Series(port, index=idx)


def dm_hln_pvalue(d, h=HORIZON, maxlags=12):
    """One-sided Diebold-Mariano p-value for H0: E[d] <= 0, HLN-corrected."""
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    T = len(d)
    res = sm.OLS(d, np.ones(T)).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    hln = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return float(1 - tdist.cdf(res.tvalues[0] * hln, T - 1))


class Allocation:
    """Utilities for every model and asset set, relative to the EH investor."""

    ASSET_SETS: ClassVar[dict] = {"2y": ["xr2"], "10y": ["xr10"], "All": MATS}

    def __init__(self, forecasts, realized, no_lookahead=NO_LOOKAHEAD):
        self.forecasts = forecasts
        self.realized = realized
        self.gap = HORIZON if no_lookahead else 1
        self.prefill = expanding_mean_errors(realized, gap=self.gap)
        self._cache = {}
        bench_idx = forecasts[BENCHMARK].dropna(how="all").index
        self.oos = bench_idx

    def utilities(self, model, assets_key):
        key = (model, assets_key)
        if key not in self._cache:
            self._cache[key] = realized_utilities(
                self.forecasts[model],
                self.realized,
                self.prefill,
                self.ASSET_SETS[assets_key],
                self.gap,
            )
        return self._cache[key]

    def cer(self, model, assets_key, versus=BENCHMARK):
        """CER (percent) of ``model`` over ``versus`` and its DM/HLN p-value."""
        u = self.utilities(model, assets_key)[0].loc[self.oos]
        v = self.utilities(versus, assets_key)[0].loc[self.oos]
        d = (u - v).dropna()
        return 100 * d.mean(), dm_hln_pvalue(d)


def _fmt(v, p=None):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    s = f"{v:.3f}"
    return s + (f" ({p:.3f})" if p is not None else "")


def table5(alloc, layout):
    """Table 5 Panel A (``original``) or R3 Panel A (``corrigendum``)."""
    spec = TABLE5_ORIGINAL if layout == "original" else TABLE5_CORRIGENDUM
    rows = []
    for label, ((m_fwd, m_mac), paper) in spec.items():
        row = {"row": label}
        for j, key in enumerate(["2y", "10y", "All"]):
            for tag, m in (("fwd", m_fwd), ("macro", m_mac)):
                if m is None or m not in alloc.forecasts:
                    row[f"{key}_{tag}"], row[f"{key}_{tag}_p"] = np.nan, np.nan
                    continue
                row[f"{key}_{tag}"], row[f"{key}_{tag}_p"] = alloc.cer(m, key)
            # Delta column: macro relative to fwd (group ensemble: vs best fwd NN)
            base = m_fwd
            if base is None and layout == "corrigendum":
                base = spec["Best performing NN"][0][0]
            if base in alloc.forecasts and m_mac in alloc.forecasts:
                row[f"{key}_delta"], row[f"{key}_delta_p"] = alloc.cer(m_mac, key, base)
            else:
                row[f"{key}_delta"], row[f"{key}_delta_p"] = np.nan, np.nan
            row[f"{key}_fwd_paper"] = paper[2 * j]
            row[f"{key}_macro_paper"] = paper[2 * j + 1]
        rows.append(row)
    if layout == "original":
        (nn_f, nn_m), _ = spec["Neural net"]
        (et_f, et_m), _ = spec["Extreme tree"]
        row = {"row": "Delta (NN - extreme tree)"}
        for key in ["2y", "10y", "All"]:
            for tag, a, b in (("fwd", nn_f, et_f), ("macro", nn_m, et_m)):
                if a in alloc.forecasts and b in alloc.forecasts:
                    row[f"{key}_{tag}"], row[f"{key}_{tag}_p"] = alloc.cer(a, key, b)
        rows.append(row)
    return pd.DataFrame(rows).set_index("row")


def table5_latex(df, caption):
    cols = ["2y", "10y", "All"]
    lines = [
        r"\begin{tabular}{l" + "rrr" * 3 + "}",
        r"\toprule",
        " & "
        + " & ".join(
            rf"\multicolumn{{3}}{{c}}{{{c}{'' if c == 'All' else ' maturity'}}}"
            for c in cols
        )
        + r" \\",
        " & " + " & ".join([r"Fwd & Fwd+Macro & $\Delta$"] * 3) + r" \\",
        r"\midrule",
    ]
    for label, r in df.iterrows():
        vals, ps = [], []
        for c in cols:
            for k in ("fwd", "macro", "delta"):
                v = r.get(f"{c}_{k}", np.nan)
                p = r.get(f"{c}_{k}_p", np.nan)
                vals.append("" if pd.isna(v) else f"{v:.3f}")
                ps.append("" if pd.isna(p) else f"({p:.3f})")
        lines.append(f"{label} & " + " & ".join(vals) + r" \\")
        lines.append(" & " + " & ".join(ps) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", "", f"% {caption}"]
    return "\n".join(lines)


def sharpe(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std()) if len(x) > 2 else np.nan


def table6(alloc, usrec):
    rows = []
    for label, ((m_fwd, m_mac), mat, paper) in TABLE6.items():
        key = {"xr2": "2y", "xr10": "10y"}[mat]
        row = {"row": label}
        for tag, m in (("fwd", m_fwd), ("macro", m_mac)):
            if m not in alloc.forecasts:
                continue
            port = alloc.utilities(m, key)[1].loc[alloc.oos]
            rec = usrec.reindex(port.index).fillna(0).astype(bool)
            row[f"{tag}_exp"] = sharpe(port[~rec])
            row[f"{tag}_rec"] = sharpe(port[rec])
        for k, v in zip(["fwd_exp", "fwd_rec", "macro_exp", "macro_rec"], paper):
            row[f"{k}_paper"] = v
        rows.append(row)
    return pd.DataFrame(rows).set_index("row")


def table6_latex(df, caption):
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Forward rates} & \multicolumn{2}{c}{Fwd rates + Macro} \\",
        r" & Exp & Rec & Exp & Rec \\",
        r"\midrule",
    ]
    for label, r in df.iterrows():
        vals = [
            "" if pd.isna(r.get(k)) else f"{r[k]:.3f}"
            for k in ("fwd_exp", "fwd_rec", "macro_exp", "macro_rec")
        ]
        lines.append(f"{label} & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", "", f"% {caption}"]
    return "\n".join(lines)


def main():
    from build_bbt_dataset import load_dataset
    from evaluate_oos import add_combinations, load_forecasts
    from pull_fred_md import load_usrec

    realized = load_dataset()["excess_returns"]
    forecasts = add_combinations(load_forecasts())
    alloc = Allocation(forecasts, realized)
    timing = "no look-ahead (corrigendum)" if NO_LOOKAHEAD else "look-ahead (original)"
    caption = (
        f"Annualized CER (%) vs. the EH investor, gamma = 5, {timing} timing. "
        "One-sided DM/HLN p-values in parentheses."
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for layout, suffix in (("original", ""), ("corrigendum", "_corrigendum")):
        df = table5(alloc, layout)
        df.round(4).to_csv(OUTPUT_DIR / f"table5_cer{suffix}{RUN_SUFFIX}.csv")
        (OUTPUT_DIR / f"table5_cer{suffix}{RUN_SUFFIX}.tex").write_text(
            table5_latex(df, caption)
        )
        show = [c for c in df.columns if not c.endswith("_p")]
        with pd.option_context("display.width", 200, "display.precision", 3):
            print(f"\nTable 5 Panel A ({layout} layout)")
            print(df[show].to_string())

    t6 = table6(alloc, load_usrec())
    t6.round(4).to_csv(OUTPUT_DIR / f"table6_sharpe{RUN_SUFFIX}.csv")
    (OUTPUT_DIR / f"table6_sharpe{RUN_SUFFIX}.tex").write_text(
        table6_latex(t6, f"Annualized Sharpe ratios by NBER regime, {timing} timing.")
    )
    with pd.option_context("display.width", 200, "display.precision", 3):
        print("\nTable 6")
        print(t6.to_string())


if __name__ == "__main__":
    main()
