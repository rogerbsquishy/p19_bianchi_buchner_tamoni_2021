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

Outputs (``OUTPUT_DIR``, ``_lookahead`` suffix for the look-ahead timing,
``_ext`` for the extended sample, which leaves out the published values because
they end in 2017:12):
``table5_cer.csv/.tex`` (original layout), ``table5_cer_corrigendum.csv/.tex``
(R3 layout), ``table6_sharpe.csv/.tex``, and
``table5_all_diagnostics.csv/.tex`` (why the multivariate CERs differ from the
paper; see ``allocation_diagnostics()``).

Why the multivariate ("All") column is fragile
----------------------------------------------
Forecast errors at adjacent maturities are almost perfectly correlated, so the
six-maturity covariance estimate is close to singular. ``Sigma^{-1} xr_hat``
then turns small differences between the forecasts at neighbouring maturities
into large long-short positions, and almost every weight ends at -1 or 2, for
the EH investor as well as the models. The CER then depends on which bound
each weight hits, which ``R2OOS`` does not measure, and it moves by several
percentage points when the bounds or the covariances are changed.
"""

from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import t as tdist

from forecast_oos import NO_LOOKAHEAD, RUN_SUFFIX, SAMPLE_SUFFIX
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


def realized_utilities(
    forecast,
    realized,
    prefill_errors,
    assets,
    gap,
    bounds=(W_MIN, W_MAX),
    diagonal=False,
    details=False,
):
    """Utility series and portfolio excess returns for one model.

    ``forecast`` and ``realized`` are DataFrames (percent) on the full date
    index; ``forecast`` is NaN outside the out-of-sample period.

    ``bounds`` winsorizes each weight (``None`` leaves them unrestricted) and
    ``diagonal=True`` drops the covariances between maturities; both are only
    used by ``allocation_diagnostics()``. With ``details=True`` the weights
    before winsorizing and the condition number of the covariance estimate are
    returned as well.
    """
    f = forecast[assets].to_numpy() / 100
    y = realized[assets].to_numpy() / 100
    errors = prefill_errors[assets].to_numpy() / 100
    oos = ~np.isnan(f).any(axis=1)
    errors = np.where(oos[:, None], y - f, errors)
    util = np.full(len(f), np.nan)
    port = np.full(len(f), np.nan)
    raw = np.full(f.shape, np.nan)
    cond = np.full(len(f), np.nan)
    for t in np.flatnonzero(oos):
        S = ewma_cov(errors, t, gap)
        if S is None:
            continue
        if diagonal:
            S = np.diag(np.diag(S))
        w = np.linalg.solve(S, f[t]) / GAMMA
        raw[t], cond[t] = w, np.linalg.cond(S)
        if bounds is not None:
            w = np.clip(w, *bounds)
        port[t] = w @ y[t]
        util[t] = port[t] - GAMMA / 2 * w @ S @ w
    idx = forecast.index
    out = pd.Series(util, index=idx), pd.Series(port, index=idx)
    if details:
        out += (pd.DataFrame(raw, index=idx, columns=assets), pd.Series(cond, index=idx))
    return out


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

    def variant_cer(self, model, assets_key, **variant):
        """CER (percent) over the EH investor when both use ``variant``
        (keyword arguments of ``realized_utilities``)."""

        def u(m):
            return realized_utilities(
                self.forecasts[m],
                self.realized,
                self.prefill,
                self.ASSET_SETS[assets_key],
                self.gap,
                **variant,
            )[0].loc[self.oos]

        return 100 * (u(model) - u(BENCHMARK)).dropna().mean()

    def weight_stats(self, model, assets_key):
        """Share of weights the winsorizing changes (percent) and the median
        condition number of the covariance estimate."""
        _, _, raw, cond = realized_utilities(
            self.forecasts[model],
            self.realized,
            self.prefill,
            self.ASSET_SETS[assets_key],
            self.gap,
            details=True,
        )
        raw = raw.loc[self.oos].dropna().to_numpy()
        clipped = (raw < W_MIN) | (raw > W_MAX)
        return 100 * clipped.mean(), float(cond.loc[self.oos].median())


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


# Variants of the multivariate allocation in ``allocation_diagnostics()``
VARIANTS: dict = {
    "CER All, paper rule": {},
    "CER All, no bounds": {"bounds": None},
    "CER All, diagonal covariance": {"diagonal": True},
}


def adjacent_error_corr(forecast, realized, index):
    """Mean correlation of forecast errors between adjacent maturities."""
    e = (realized[MATS] - forecast[MATS]).loc[index].dropna()
    return float(np.mean([e[a].corr(e[b]) for a, b in zip(MATS, MATS[1:])]))


def allocation_diagnostics(alloc, spec=TABLE5_ORIGINAL):
    """Why the multivariate ("All") CERs are fragile, for the Table 5 models.

    One row per Table 5 model and one for the EH (historical-mean) benchmark:
    the share of weights that hit the ``[-1, 2]`` bounds in the 10-year and
    the multivariate allocation, the median condition number of the
    multivariate covariance estimate, the mean error correlation between
    adjacent maturities, and the multivariate CER under the paper's rule,
    without the bounds, and with the covariances between maturities set to
    zero (each variant applied to the model and the EH investor alike).
    """
    rows = []
    models = [(f"{label}, {tag}", m, paper[4 + j])
              for label, (pair, paper) in spec.items()
              for j, (tag, m) in enumerate(zip(("fwd rates", "fwd + macro"), pair))]
    models.append(("EH benchmark (historical mean)", BENCHMARK, np.nan))
    for label, m, paper in models:
        if m not in alloc.forecasts:
            continue
        ten, _ = alloc.weight_stats(m, "10y")
        share, cond = alloc.weight_stats(m, "All")
        row = {
            "row": label,
            "model": m,
            "weights at bounds, 10y (%)": ten,
            "weights at bounds, All (%)": share,
            "median condition number, All": cond,
            "adjacent error corr.": adjacent_error_corr(
                alloc.forecasts[m], alloc.realized, alloc.oos
            ),
            "CER All, paper": paper,
        }
        for name, variant in VARIANTS.items():
            row[name] = np.nan if m == BENCHMARK else alloc.variant_cer(m, "All", **variant)
        rows.append(row)
    return pd.DataFrame(rows).set_index("row")


def is_paper_column(name):
    """True for a column that holds a published value (Tables 5 and 6, diagnostics).

    >>> [is_paper_column(c) for c in ("10y_macro_paper", "CER All, paper", "CER All, paper rule", "10y_fwd")]
    [True, True, False, False]
    """
    return name.endswith("_paper") or name == "CER All, paper"


def without_paper(df):
    """Drop the published values. They cover 1989-2017 only, so next to results
    from a longer sample they would compare different periods."""
    return df[[c for c in df.columns if not is_paper_column(c)]]


def diagnostics_latex(df, caption):
    """LaTeX tabular for ``allocation_diagnostics()``.

    The ``Paper`` column is left out when the frame has no published values
    (the extended sample).
    """
    paper = "CER All, paper" in df.columns
    lines = [
        r"\begin{tabular}{l" + "r" * (8 if paper else 7) + "}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Weights at bounds (\%)} & Median & Adj. error"
        rf" & \multicolumn{{{4 if paper else 3}}}{{c}}{{CER All (\%)}} \\",
        r"\cmidrule(lr){2-3}" + rf"\cmidrule(lr){{6-{9 if paper else 8}}}",
        r" & 10y & All & cond. no. & corr. & " + ("Paper & " if paper else "")
        + r"Paper rule & No bounds & Diagonal $\Sigma$ \\",
        r"\midrule",
    ]

    def fmt(v, spec):
        return "" if pd.isna(v) else format(v, spec)

    for label, r in df.iterrows():
        vals = [
            fmt(r["weights at bounds, 10y (%)"], ".0f"),
            fmt(r["weights at bounds, All (%)"], ".0f"),
            fmt(r["median condition number, All"], ",.0f"),
            fmt(r["adjacent error corr."], ".3f"),
            *([fmt(r["CER All, paper"], ".2f")] if paper else []),
            *(fmt(r[k], ".2f") for k in VARIANTS),
        ]
        lines.append(f"{label} & " + " & ".join(vals) + r" \\")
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
        if SAMPLE_SUFFIX:  # published values end in 2017:12
            df = without_paper(df)
        df.round(4).to_csv(OUTPUT_DIR / f"table5_cer{suffix}{RUN_SUFFIX}.csv")
        (OUTPUT_DIR / f"table5_cer{suffix}{RUN_SUFFIX}.tex").write_text(
            table5_latex(df, caption)
        )
        show = [c for c in df.columns if not c.endswith("_p")]
        with pd.option_context("display.width", 200, "display.precision", 3):
            print(f"\nTable 5 Panel A ({layout} layout)")
            print(df[show].to_string())

    diag = allocation_diagnostics(alloc)
    if SAMPLE_SUFFIX:
        diag = without_paper(diag)
    diag.round(4).to_csv(OUTPUT_DIR / f"table5_all_diagnostics{RUN_SUFFIX}.csv")
    (OUTPUT_DIR / f"table5_all_diagnostics{RUN_SUFFIX}.tex").write_text(
        diagnostics_latex(diag, f"Multivariate allocation diagnostics, {timing} timing.")
    )
    with pd.option_context("display.width", 200, "display.precision", 3):
        print("\nMultivariate allocation diagnostics")
        print(diag.drop(columns="model").to_string())

    t6 = table6(alloc, load_usrec())
    if SAMPLE_SUFFIX:
        t6 = without_paper(t6)
    t6.round(4).to_csv(OUTPUT_DIR / f"table6_sharpe{RUN_SUFFIX}.csv")
    (OUTPUT_DIR / f"table6_sharpe{RUN_SUFFIX}.tex").write_text(
        table6_latex(t6, f"Annualized Sharpe ratios by NBER regime, {timing} timing.")
    )
    with pd.option_context("display.width", 200, "display.precision", 3):
        print("\nTable 6")
        print(t6.to_string())


if __name__ == "__main__":
    main()
