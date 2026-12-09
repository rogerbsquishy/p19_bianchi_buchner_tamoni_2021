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
# # Bond Risk Premiums with Machine Learning: a tour of the data and results
#
# This notebook walks through the cleaned dataset and the main results of our
# replication of Bianchi, Büchner, and Tamoni (2021). It only *loads* what the
# pipeline produced (`doit` builds everything it reads); the computation lives
# in the modules in `src/`.
#
# 1. The dataset: forward rates, excess returns, and the macro panel
# 2. Data validation against the GSW curve
# 3. Out-of-sample $R^2$ against the paper and the corrigendum
# 4. Economic value
# 5. Which macro variables matter, and why our ranking differs from the paper

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Image, display

from build_bbt_dataset import load_dataset
from settings import config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
data = load_dataset()

# %% [markdown]
# ## 1. The dataset
#
# One row per forecast origin $t$ (month-end). Forward rates $f^{(n)}_t$ are
# built from the Liu-Wu zero-coupon curve; the target $rx^{(n)}_{t+12}$ is the
# excess log return from $t$ to $t+12$ (percent).

# %%
fwd, xr, macro = data["forwards"], data["excess_returns"], data["macro"]
print(f"{len(fwd)} months, {fwd.index[0]:%Y-%m} to {fwd.index[-1]:%Y-%m}")
print(f"{macro.shape[1]} macro series after the balanced-panel filter")
display(xr.describe().round(2))

# %%
fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
fwd[["f1", "f5", "f10"]].plot(ax=axes[0], lw=0.8)
axes[0].set_ylabel("Forward rate (%)")
xr[["xr2", "xr10"]].plot(ax=axes[1], lw=0.8)
axes[1].axhline(0, color="black", lw=0.5)
axes[1].set_ylabel("12-month excess return (%)")
fig.tight_layout()

# %%
display(pd.read_csv(OUTPUT_DIR / "data_summary_macro.csv", index_col=0))

# %% [markdown]
# Monthly availability of the yield curve and of every macro series before
# the balanced-panel filter: grey months are observed, dark red ones missing.
# Most consumption, orders, and inventories series start only in the early
# 1990s, so the filter drops them; the short gaps at the right edge are the
# latest months, not yet published.

# %%
display(Image(OUTPUT_DIR / "data_coverage.png", width=900))

# %% [markdown]
# ## 2. Data validation
#
# `validate_data.py` runs before any model. A failed *stop* check halts the
# pipeline; a *flag* only warns. The Liu-Wu curve agrees with the
# independently fitted GSW curve to within a few basis points.

# %%
checks = pd.read_csv(OUTPUT_DIR / "validation_checks.csv")
display(checks)

# %%
display(Image(OUTPUT_DIR / "validation_yield_reconciliation.png", width=900))

# %% [markdown]
# ## 3. Out-of-sample $R^2$
#
# Our pipeline runs both training windows: the corrigendum's (default) and
# the original paper's look-ahead window. Each row below is one row of
# Tables 1/R1 and 2/R2, with the equal-weighted portfolio's $R^2_{OOS}$ and
# the mean absolute gap (MAG) to the published values across maturities.

# %%
rec = pd.read_csv(OUTPUT_DIR / "reconciliation_r2oos.csv")
cols = [
    "table", "label", "orig_paper_EW", "orig_ours_EW", "orig_mean_abs_gap",
    "corr_paper_EW", "corr_ours_EW", "corr_mean_abs_gap",
]  # fmt: skip
display(rec[cols].round(1))

# %%
rec["family"] = (
    rec["model"]
    .str.match(r"^(NN|Ensem)")
    .map({True: "neural networks", False: "linear and trees"})
)
display(
    rec.groupby("family")[["orig_mean_abs_gap", "corr_mean_abs_gap"]].median().round(1)
)

# %%
display(Image(OUTPUT_DIR / "reconciliation_scatter.png", width=900))

# %%
display(Image(OUTPUT_DIR / "figure_r1_sse.png", width=900))

# %% [markdown]
# ### Why the networks fall short under the corrigendum timing
#
# The networks are the rows that miss Tables R1/R2. The table below is our
# $R^2_{OOS}$ minus the corrigendum's, by maturity, for the single yields-only
# networks (Table 1; the combinations average the same networks). Every
# network is short at 2 years and the gap shrinks to about zero at 10 years.
# Seed noise at our ensemble size would move rows in both directions, and
# these networks use no macro data, so neither noise nor the rebuilt macro
# panel explains it. Under the original timing the same networks match the
# original paper, so the gap appears when the not-yet-realized returns leave
# the training window. The leading candidate is the units of the targets
# with the fixed L1/L2 penalty grid (`BBT_NN_TARGET_SCALE`); see the report
# and known gap 1 in the README.

# %%
gaps = pd.read_csv(OUTPUT_DIR / "r2oos_vs_paper.csv")
single_nets = (
    (gaps["table"] == "Table 1")
    & gaps["model"].str.startswith("NN")
    & ~gaps["model"].str.startswith("NNavg")
)
nn_gaps = gaps[single_nets].pivot_table(index="label", columns="column", values="gap")
nn_gaps = nn_gaps[["xr2", "xr3", "xr4", "xr5", "xr7", "xr10", "EW"]]
display(nn_gaps.round(1))

# %% [markdown]
# ## 4. Economic value
#
# Certainty-equivalent return gains (annualized %) for a mean-variance
# investor with $\gamma = 5$, original timing, next to the published values.

# %%
cer = pd.read_csv(OUTPUT_DIR / "table5_cer_lookahead.csv", index_col=0)
display(cer[[c for c in cer.columns if not c.endswith("_p")]].round(2))

# %% [markdown]
# ### Why the multivariate ("All") column differs from the paper
#
# The 10-year CERs are close to the paper, but the multivariate ones are well
# below it. The diagnostics below (corrigendum timing) show why that column
# is fragile. Forecast errors at adjacent maturities are almost perfectly
# correlated, so the six-maturity covariance estimate is nearly singular
# (median condition numbers in the tens of thousands). The optimal weights
# then turn small differences between neighbouring forecasts into large
# long-short positions, and almost every weight ends at -1 or 2, for the
# historical-mean (EH) investor as well. The CER then depends on details the
# paper does not fully specify: removing the bounds or the covariances between
# maturities moves it by several percentage points and reorders the models.
# We treat the 10-year column as the replicated result.

# %%
diag = pd.read_csv(OUTPUT_DIR / "table5_all_diagnostics.csv", index_col=0)
display(diag.drop(columns="model").round(2))

# %%
display(pd.read_csv(OUTPUT_DIR / "table6_sharpe.csv", index_col=0).round(2))

# %% [markdown]
# ## 5. Which macro variables matter
#
# Figure 5 measures each macro series' importance as the absolute gradient of
# the group-ensemble network's forecast with respect to that input, at the
# in-sample mean, averaged over the out-of-sample period. Bars are labelled
# with short FRED-MD descriptions and the series code.

# %%
display(Image(OUTPUT_DIR / "figure5_variable_importance.png", width=900))

# %% [markdown]
# ### Comparison with the paper
#
# Unlike the tables, the paper describes its Figure 5 only in words:
#
# - prices and money and credit are important at every maturity;
# - the stock market and the labor market matter more for short bonds;
# - output and income and orders and inventories matter more for long bonds.
#
# `variable_importance.py` checks our group ranking against each statement
# with fixed rules. A group is "important at every maturity" if it is in our
# top three groups for both the 2- and the 10-year bond. A group "matters
# more" for one end of the curve if its share of importance is larger for
# that bond. A group the paper names but our panel lacks is reported as
# missing, not as a disagreement.

# %%
comparison = pd.read_csv(OUTPUT_DIR / "figure5_paper_comparison.csv", index_col=0)
display(comparison.fillna(""))

# %%
for suffix, timing in (("", "corrigendum"), ("_lookahead", "original")):
    comp = pd.read_csv(
        OUTPUT_DIR / f"figure5_paper_comparison{suffix}.csv", index_col=0
    )
    agree = (comp["agrees"] == "yes").sum()
    checked = comp["agrees"].isin(["yes", "no"]).sum()
    print(
        f"{timing} timing: our ranking agrees with {agree} of {checked} checkable findings"
    )
n_groups = int(comparison["rank 2y"].max())
for group in ("Prices", "Money and credit"):
    r2, r10 = comparison.loc[group, ["rank 2y", "rank 10y"]].astype(int)
    print(f"{group}: rank {r2} (2-year) and {r10} (10-year) of {n_groups} groups")

# %% [markdown]
# ### Why our ranking differs
#
# Figure 5 is where our results differ most clearly from the paper's
# conclusions. Elsewhere the remaining gaps are mostly in size rather than
# direction (section 3 and the README's known gaps): for example, the
# networks are below the corrigendum's $R^2_{OOS}$ under the corrected timing.
# Four differences between our setup and the paper's can contribute here:
#
# 1. **Macro data.** The FRED-MD vintage files cannot be obtained by script
#    (the St. Louis Fed's file server rejects automated downloads), so our
#    panel is rebuilt series by series from FRED. It has no stock-market
#    group, which the paper finds important for short bonds, and only a few of
#    the paper's orders and inventories series, so that group's average rests
#    on very few inputs. The networks also see seven groups instead of eight,
#    which changes what the remaining groups have to capture.
# 2. **Not the timing correction.** The paper's Figure 5 comes from the
#    original training window. The counts above show that our ranking
#    disagrees just as much under that timing, so the corrected window is not
#    the cause.
# 3. **Ensemble size.** Our gradients average the best networks of a smaller
#    ensemble than the paper's 10 of 100 (see `src/settings.py`). Gradient
#    rankings of small ensembles can be noisy, especially for groups with
#    similar shares.
# 4. **Scaling of the gradients.** We take gradients with respect to the
#    inputs after scaling them to $[-1, 1]$, so a series with a few extreme
#    months (for example, many price series in 1974 and 2008) has its typical
#    variation squeezed into a narrow range. The paper does not say how it
#    scales the inputs for this exercise, and a different choice can reorder
#    the groups.
#
# The report (`reports/bbt_report.pdf`, "Which macro variables matter") gives
# the same comparison and explanation.
