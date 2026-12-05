"""Data validation for the replication dataset.

Unit tests check our code; this module checks our *data*, mostly against
something we did not produce. It runs as a doit task between building the
dataset and estimating the models, so nothing downstream is built on data
that fails a check.

Checks (tolerances are fixed here, before looking at results, with headroom):

Reconciliation against an independent source
    The paper's yields come from Liu and Wu (2021). The Gurkaynak, Sack, and
    Wright (2007) curve from the Federal Reserve is fitted independently to
    the same Treasury market, so the two should agree closely at 1-10 years.

    - Mean absolute Liu-Wu minus GSW yield difference, per maturity.
      Stop above 40 bp; flag above 15 bp.
    - Correlation of the 12-month excess returns built from each curve, per
      maturity. Stop below 0.95; flag below 0.98.

Identities
    - Our stored forward rates average back to the raw Liu-Wu yields:
      ``y^(n)_t = (f^(1)_t + ... + f^(n)_t) / n``. Stop if off by > 1e-8.
    - Our stored excess returns equal
      ``n y^(n)_t - (n-1) y^(n-1)_{t+12} - y^(1)_t`` from the raw yields,
      which catches a misaligned holding period. Stop if off by > 1e-8.

Plausibility
    - Yields between -1% and 20%; excess returns within +/- 60 pp. Stop.

Coverage and filter counts
    - The sample is a complete monthly grid from ``BBT_SAMPLE_START`` to
      ``BBT_SAMPLE_END`` with no missing yields or returns. Stop.
    - Macro series kept after the balanced-panel filter, against the paper's
      128 in 8 groups. Flag if fewer. This flag is expected to warn on every
      run: the current-vintage FRED-MD file keeps 110 series in 7 groups in
      the paper window (issue #4), and the extension keeps 109 because MZMSL,
      discontinued in 2021-02, has gaps inside the longer window.

Extension only (``--BBT_SAMPLE=extended``, issue #3)
    - No Liu-Wu month is missing from the first origin through the last
      realized return (12 months after the last origin). Stop.
    - The dataset was built from Liu-Wu yields, not GSW. Stop. Together these
      mean the extension uses one source throughout.

Behavior through time
    - Months in which the 10-year yield moves by more than 150 bp. Flag
      (expected around 1980-82; anything else deserves a look).

A failed *stop* check exits with a non-zero status after writing the outputs.
A *flag* only warns.

Outputs (``OUTPUT_DIR``):

- ``validation_checks.csv`` / ``.tex``: one row per check with the statistic,
  the threshold, the action, and the result.
- ``validation_yield_reconciliation.png``: Liu-Wu minus GSW yields over time,
  and Liu-Wu against GSW excess returns.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from build_bbt_dataset import (
    HORIZON,
    MATURITIES,
    N_FORWARDS,
    SAMPLE_END,
    SAMPLE_START,
    SAMPLE_SUFFIX,
    YIELD_SOURCE,
    excess_returns,
    load_dataset,
    monthly_yields,
)
from settings import config

DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))

YIELD_GAP_STOP_BP = 40.0
YIELD_GAP_FLAG_BP = 15.0
XR_CORR_STOP = 0.95
XR_CORR_FLAG = 0.98
IDENTITY_TOL = 1e-8
YIELD_RANGE = (-1.0, 20.0)
XR_ABS_MAX = 60.0
PAPER_N_SERIES = 128
PAPER_N_GROUPS = 8
BIG_MOVE_BP = 150.0


def _check(name, kind, statistic, threshold, action, passed):
    return {
        "check": name,
        "kind": kind,
        "statistic": statistic,
        "threshold": threshold,
        "action": action,
        "passed": bool(passed),
    }


def sample_dates(sample_start=SAMPLE_START, sample_end=SAMPLE_END):
    """Month-end dates of the sample (forecast origins)."""
    start = pd.Period(sample_start, freq="M").to_timestamp(how="end").normalize()
    end = pd.Period(sample_end, freq="M").to_timestamp(how="end").normalize()
    return pd.date_range(start, end, freq="ME")


def run_checks(data, lw, gsw, dates, extended=False, source=YIELD_SOURCE):
    """Run every check and return one row per check.

    Parameters
    ----------
    data : dict
        The stored dataset (``load_dataset()``).
    lw, gsw : DataFrame
        Month-end yields ``y1, ..., y10`` in percent from Liu-Wu and GSW.
    dates : DatetimeIndex
        The sample's forecast origins.
    extended : bool
        True for the post-publication extension. Adds two *stop* checks that
        the extension uses Liu-Wu throughout, with no mid-sample change of
        source (issue #3).
    source : str
        The yield source the dataset was built from (``BBT_YIELD_SOURCE``).
    """
    rows = []
    fwd, xr = data["forwards"], data["excess_returns"]
    groups = data["macro_groups"]
    lw = lw.reindex(pd.date_range(lw.index.min(), lw.index.max(), freq="ME"))
    gsw = gsw.reindex(pd.date_range(gsw.index.min(), gsw.index.max(), freq="ME"))

    # Reconciliation: yields
    for n in range(1, N_FORWARDS + 1):
        diff = 100 * (lw[f"y{n}"] - gsw[f"y{n}"]).reindex(dates).dropna()
        gap = diff.abs().mean()
        rows.append(
            _check(
                f"Mean |Liu-Wu - GSW| {n}-year yield (bp)",
                "reconciliation",
                gap,
                YIELD_GAP_STOP_BP,
                "stop",
                gap <= YIELD_GAP_STOP_BP,
            )
        )
        if gap > YIELD_GAP_FLAG_BP:
            warnings.warn(f"{n}-year Liu-Wu vs GSW mean gap {gap:.1f} bp")

    # Reconciliation: excess returns
    gsw_xr = excess_returns(gsw).reindex(dates)
    for m in MATURITIES:
        c = f"xr{m}"
        corr = xr[c].corr(gsw_xr[c])
        rows.append(
            _check(
                f"Corr. of {m}-year excess return with GSW",
                "reconciliation",
                corr,
                XR_CORR_STOP,
                "stop",
                corr >= XR_CORR_STOP,
            )
        )
        if corr < XR_CORR_FLAG:
            warnings.warn(f"{m}-year excess return correlation with GSW {corr:.3f}")

    # Identities and plausibility use the curve the dataset was built from
    raw = lw if source == "liu_wu" else gsw
    raw_s = raw.reindex(dates)
    fwd_err = max(
        (fwd[[f"f{k}" for k in range(1, n + 1)]].mean(axis=1) - raw_s[f"y{n}"])
        .abs()
        .max()
        for n in range(1, N_FORWARDS + 1)
    )
    rows.append(
        _check(
            "Max |mean of forwards - source yield| (pp)",
            "identity",
            fwd_err,
            IDENTITY_TOL,
            "stop",
            fwd_err <= IDENTITY_TOL,
        )
    )
    xr_err = 0.0
    for m in MATURITIES:
        later = raw[f"y{m - 1}"].shift(-HORIZON).reindex(dates)
        implied = m * raw_s[f"y{m}"] - (m - 1) * later - raw_s["y1"]
        xr_err = max(xr_err, (implied - xr[f"xr{m}"]).abs().max())
    rows.append(
        _check(
            "Max |excess return - identity from source yields| (pp)",
            "identity",
            xr_err,
            IDENTITY_TOL,
            "stop",
            xr_err <= IDENTITY_TOL,
        )
    )

    # Plausibility
    lo, hi = raw_s.min().min(), raw_s.max().max()
    rows.append(
        _check(
            "Lowest yield in sample (%)",
            "plausibility",
            lo,
            YIELD_RANGE[0],
            "stop",
            lo >= YIELD_RANGE[0],
        )
    )
    rows.append(
        _check(
            "Highest yield in sample (%)",
            "plausibility",
            hi,
            YIELD_RANGE[1],
            "stop",
            hi <= YIELD_RANGE[1],
        )
    )
    xr_max = xr.abs().max().max()
    rows.append(
        _check(
            "Largest |excess return| (pp)",
            "plausibility",
            xr_max,
            XR_ABS_MAX,
            "stop",
            xr_max <= XR_ABS_MAX,
        )
    )

    # Coverage and filter counts
    n_missing = int(
        len(dates.difference(fwd.index))
        + fwd.reindex(dates).isna().any(axis=1).sum()
        + xr.reindex(dates).isna().any(axis=1).sum()
    )
    rows.append(
        _check(
            "Sample months missing yields or returns",
            "coverage",
            n_missing,
            0,
            "stop",
            n_missing == 0,
        )
    )
    n_series = len(groups)
    rows.append(
        _check(
            "Macro series after balanced-panel filter",
            "coverage",
            n_series,
            PAPER_N_SERIES,
            "flag",
            n_series >= PAPER_N_SERIES,
        )
    )
    n_groups = groups["group"].nunique()
    rows.append(
        _check(
            "McCracken-Ng groups represented",
            "coverage",
            n_groups,
            PAPER_N_GROUPS,
            "flag",
            n_groups >= PAPER_N_GROUPS,
        )
    )

    # Extension: one source (Liu-Wu) from the first origin to the last
    # realized return, so the longer sample has no mid-sample switch
    if extended:
        needed = pd.date_range(
            dates[0], dates[-1] + pd.offsets.MonthEnd(HORIZON), freq="ME"
        )
        lw_cols = [f"y{n}" for n in range(1, N_FORWARDS + 1)]
        lw_missing = int(lw[lw_cols].reindex(needed).isna().any(axis=1).sum())
        rows.append(
            _check(
                "Liu-Wu months missing through the last realized return",
                "coverage",
                lw_missing,
                0,
                "stop",
                lw_missing == 0,
            )
        )
        rows.append(
            _check(
                "Dataset built from Liu-Wu yields (1 = yes)",
                "coverage",
                int(source == "liu_wu"),
                1,
                "stop",
                source == "liu_wu",
            )
        )

    # Behavior through time
    moves =100 * raw["y10"].diff().reindex(dates).abs()
    big = moves[moves > BIG_MOVE_BP]
    rows.append(
        _check(
            f"Months with |change in 10-year yield| > {BIG_MOVE_BP:.0f} bp",
            "through time",
            len(big),
            0,
            "flag",
            len(big) == 0,
        )
    )

    out = pd.DataFrame(rows)
    for _, r in out[(out["action"] == "flag") & ~out["passed"]].iterrows():
        warnings.warn(f"Flag: {r['check']} = {r['statistic']:g}")
    if len(big):
        print("Large 10-year yield moves:", ", ".join(f"{d:%Y-%m}" for d in big.index))
    return out


def to_latex(checks):
    """LaTeX tabular of the checks (used in the report)."""

    def fmt(v):
        if isinstance(v, (int, np.integer)) or float(v).is_integer():
            return f"{int(v)}"
        if abs(v) < 1e-3:
            return f"{v:.0e}"
        return f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"

    lines = [
        r"\begin{tabular}{llrrll}",
        r"\toprule",
        r"Check & Kind & Statistic & Threshold & Action & Result \\",
        r"\midrule",
    ]
    for _, r in checks.iterrows():
        result = (
            "pass" if r["passed"] else ("FAIL" if r["action"] == "stop" else "flag")
        )
        name = r["check"].replace("|", r"$|$").replace("%", r"\%").replace(">", r"$>$")
        lines.append(
            rf"{name} & {r['kind']} & {fmt(r['statistic'])} & "
            rf"{fmt(r['threshold'])} & {r['action']} & {result} \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def plot_reconciliation(lw, gsw, xr, dates, path):
    """Liu-Wu minus GSW yields over time, and the two curves' excess returns."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 4.5))
    for n in (1, 2, 5, 10):
        diff = 100 * (lw[f"y{n}"] - gsw[f"y{n}"]).reindex(dates)
        ax0.plot(diff.index, diff, lw=0.8, label=f"{n}-year")
    ax0.axhline(0, color="black", lw=0.5)
    ax0.set_ylabel("Liu-Wu minus GSW yield (bp)")
    ax0.legend(frameon=False)

    gsw_xr = excess_returns(gsw).reindex(dates)
    for m in (2, 10):
        ax1.scatter(gsw_xr[f"xr{m}"], xr[f"xr{m}"], s=4, label=f"{m}-year")
    lim = [xr[["xr2", "xr10"]].min().min(), xr[["xr2", "xr10"]].max().max()]
    ax1.plot(lim, lim, color="black", lw=0.5)
    ax1.set_xlabel("Excess return from GSW curve (pp)")
    ax1.set_ylabel("Excess return from Liu-Wu curve (pp)")
    ax1.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    from pull_fed_yield_curve import load_fed_yield_curve
    from pull_liu_wu import load_liu_wu

    data = load_dataset()
    lw = load_liu_wu(DATA_DIR)[[f"y{n}" for n in range(1, N_FORWARDS + 1)]]
    gsw = monthly_yields(load_fed_yield_curve(DATA_DIR), N_FORWARDS)
    dates = sample_dates()

    checks = run_checks(data, lw, gsw, dates, extended=bool(SAMPLE_SUFFIX))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    checks.to_csv(OUTPUT_DIR / f"validation_checks{SAMPLE_SUFFIX}.csv", index=False)
    (OUTPUT_DIR / f"validation_checks{SAMPLE_SUFFIX}.tex").write_text(
        to_latex(checks)
    )
    plot_reconciliation(
        lw,
        gsw,
        data["excess_returns"],
        dates,
        OUTPUT_DIR / f"validation_yield_reconciliation{SAMPLE_SUFFIX}.png",
    )
    with pd.option_context(
        "display.width", 160, "display.float_format", "{:.4g}".format
    ):
        print(checks.to_string(index=False))

    failed = checks[(checks["action"] == "stop") & ~checks["passed"]]
    if len(failed):
        print(f"\n{len(failed)} validation check(s) failed:", file=sys.stderr)
        print(
            failed[["check", "statistic", "threshold"]].to_string(index=False),
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
