# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Deliverable 1: The bond return and predictor panel
#
# **Task.** Build the bond return and predictor panel: Treasury excess returns
# by maturity, the yield-curve factors, and the macro panel, with a summary
# table and a coverage figure.
#
# **Status: done.** `uv run doit` rebuilds the panel from the original
# sources (`src/pull_*.py`, `src/build_bbt_dataset.py`) and checks it before
# any model runs (`src/validate_data.py`). This page shows:
#
# 1. The panel: forward rates, excess returns, and the macro series
# 2. Summary statistics (report Table "Summary statistics")
# 3. The macro panel by group, against the paper's
# 4. The coverage figure
# 5. Data validation against an independent yield curve
# 6. Information timing: what a forecast could have known
#
# Every number in the text is read from the pipeline's outputs, the same
# values the LaTeX report (`reports/bbt_report.pdf`) prints.

# %%
import matplotlib.pyplot as plt

from build_bbt_dataset import load_dataset
from notebook_helpers import figure, md, read, report_numbers

N = report_numbers()
data = load_dataset()
fwd, xr, macro = data["forwards"], data["excess_returns"], data["macro"]

# %% [markdown]
# ## 1. The panel
#
# One row per forecast origin $t$ (month-end). The yield-curve predictors are
# the one-year forward rates $f^{(1)}_t, \dots, f^{(10)}_t$ from the Liu-Wu
# zero-coupon curve, as in the paper. The targets are the 12-month excess log
# returns $rx^{(n)}_{t+12}$ on 2-, 3-, 4-, 5-, 7-, and 10-year zero-coupon
# bonds (percent). The macroeconomic predictors are FRED-MD series after the
# McCracken-Ng stationarity transformations.

# %% tags=["remove-input"]
md(
    f"Origins run from **{N['SampleStart']}** to **{N['SampleEnd']}** "
    f"({len(fwd)} months); out-of-sample forecasts start at **{N['OOSStart']}** "
    f"({N['NOrigins']} origins). After the balanced-panel filter the macro panel "
    f"has **{N['NMacroOurs']} series in {N['NMacroGroupsOurs']} groups**, against "
    f"the paper's {N['NMacroPaper']} in eight."
)

# %%
fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
fwd[["f1", "f5", "f10"]].plot(ax=axes[0], lw=0.8)
axes[0].set_ylabel("Forward rate (%)")
xr[["xr2", "xr5", "xr10"]].plot(ax=axes[1], lw=0.8)
axes[1].axhline(0, color="black", lw=0.5)
axes[1].set_ylabel("12-month excess return (%)")
axes[0].set_title("Yield-curve factors (top) and Treasury excess returns (bottom)")
fig.tight_layout()

# %% [markdown]
# ## 2. Summary statistics
#
# Forward rates and excess returns (percent). The last column is the
# correlation with the same series built from the independently fitted GSW
# curve of the Federal Reserve.

# %%
read("data_summary_returns.csv", index_col=[0, 1]).round(3)

# %% [markdown]
# ## 3. The macro panel by group
#
# Series per McCracken-Ng group, ours against the paper's. The FRED-MD vintage
# files cannot be downloaded by script (the St. Louis Fed's file server
# rejects automated requests), so the panel is rebuilt series by series from
# FRED. The stock-market group and most orders and inventories series are
# not on FRED with full history. The project overview's *Data sources* page
# explains the rebuild. FRED serves only the latest revised observations, so
# the rebuilt panel uses them for the whole sample, including 1971-2017,
# rather than the 2019 vintage the paper uses; without that vintage we cannot
# separately quantify the effect of the revisions.

# %% tags=["remove-input"]
md(
    "The paper reports 128 series in total, but the group counts it lists, shown "
    f"here, sum to {N['NMacroPaper']}; the coverage check in the validation table "
    "below compares our count with the total of 128."
)

# %%
read("data_summary_macro.csv", index_col=0)

# %% [markdown]
# ## 4. Coverage
#
# Monthly availability of the yield curve and of every macro series before
# the balanced-panel filter: grey months are observed, dark red ones missing.
# Most consumption, orders, and inventories series start only in the early
# 1990s, so the filter drops them; the short gaps at the right edge are the
# latest months, not yet published.

# %%
figure("data_coverage.png")

# %% [markdown]
# ## 5. Data validation
#
# `validate_data.py` runs before any model, with tolerances fixed before
# looking at the results. A failed *stop* check halts the pipeline; a *flag*
# only warns.

# %% tags=["remove-input"]
md(
    f"All **{N['NValidationStopPassed']} of {N['NValidationStop']}** stop checks pass, "
    f"and there are {N['NValidationFlags']} flags, both about the size of the macro "
    f"panel. The Liu-Wu curve agrees with GSW within **{N['MaxYieldGapBp']} bp** on "
    f"average at every maturity, and excess returns from the two curves have a "
    f"correlation of at least **{N['MinXrCorrGSW']}**."
)

# %%
read("validation_checks.csv")

# %%
figure("validation_yield_reconciliation.png")

# %% [markdown]
# The same checks run on the extended sample (through 2024:12) before its
# models are estimated:

# %%
read("validation_checks_ext.csv")

# %% [markdown]
# ## 6. Information timing
#
# Three timing issues can give a forecast information that was not available
# at its origin:
#
# - **Target leakage** arises from training on annual returns that are not
#   yet realized at the origin. This is the error the corrigendum corrects,
#   and every result under the corrigendum timing is free of it
#   (Deliverable 5).
# - **Publication lag** arises because macroeconomic data for month $t$ enter
#   the forecast made at the end of month $t$, although FRED-MD publishes them
#   early in month $t+1$. Our macroeconomic predictors can therefore be up to
#   one month ahead of what a forecaster would have had.
# - **Revision bias** arises because the rebuilt panel holds revised values
#   rather than those first published.
#
# Although the corrected estimation procedure eliminates leakage from
# unrealized holding-period returns, the reconstructed macroeconomic panel is
# not a strictly real-time information set, because of publication lags and
# later revisions. A publication-lag-adjusted specification is not evaluated,
# because it would require re-estimating every neural network, so the size of
# these two effects is unknown. Both concern the macroeconomic predictors only.
