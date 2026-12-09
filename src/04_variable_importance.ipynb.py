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
# # Deliverable 4: Which macro variables the models use
#
# **Task.** Replicate the variable-importance evidence: which macro groups the
# models actually use.
#
# **Status: done; our ranking differs from the paper's, and we give the
# reasons.** This page shows:
#
# 1. Figure 5: importance of every macro series and group
# 2. Our ranking against the paper's findings, with fixed rules
# 3. Why the rankings differ

# %%
from notebook_helpers import figure, md, read, report_numbers

N = report_numbers()

# %% [markdown]
# ## 1. Figure 5
#
# Importance is the absolute gradient of the 1-layer group-ensemble network's
# forecast with respect to each input, at the in-sample mean, averaged over
# the out-of-sample period (corrigendum timing). Bars are labelled with short
# FRED-MD descriptions and the series code.

# %% tags=["remove-input"]
md(
    f"The most important group is **{N['TopGroupTwo']}** for the 2-year bond and "
    f"**{N['TopGroupTen']}** for the 10-year bond, out of {N['FigFiveNGroups']} "
    "groups in our panel."
)

# %%
figure("figure5_variable_importance.png")

# %% [markdown]
# Group shares of total importance, by bond (percent):

# %%
imp = read("figure5_variable_importance.csv", index_col=[0, 1])
groups = imp.loc["group", ["xr2", "xr10"]]
(100 * groups / groups.sum()).round(1).sort_values("xr2", ascending=False)

# %% [markdown]
# ## 2. Our ranking against the paper's findings
#
# The paper describes its Figure 5 only in words:
#
# - prices and money and credit are important at every maturity;
# - the stock market and the labor market matter more for short bonds;
# - output and income and orders and inventories matter more for long bonds.
#
# `variable_importance.py` checks each statement with fixed rules. A group is
# "important at every maturity" if it is in our top three groups for both the
# 2- and the 10-year bond. A group "matters more" for one end of the curve if
# its share of importance is larger for that bond. A group the paper names but
# our panel lacks is reported as missing, not as a disagreement.

# %% tags=["remove-input"]
md(
    f"Our ranking agrees with **{N['FigFiveNAgreeCorr']} of "
    f"{N['FigFiveNCheckedCorr']}** checkable findings under the corrigendum timing "
    f"and {N['FigFiveNAgreeOrig']} of {N['FigFiveNCheckedOrig']} under the original "
    f"timing. Prices rank {N['RankPricesTwo']} and {N['RankPricesTen']} for the 2- "
    f"and 10-year bonds, and money and credit rank {N['RankMoneyTwo']} and "
    f"{N['RankMoneyTen']}."
)

# %%
read("figure5_paper_comparison.csv", index_col=0).astype(object).fillna("")

# %% [markdown]
# ## 3. Why the rankings differ
#
# 1. **Macro data.** The FRED-MD vintage cannot be obtained by script, so our
#    panel is rebuilt from FRED. It has no stock-market group, the group the
#    paper finds important for short bonds, and only a few of the paper's
#    orders and inventories series, so that group's average rests on very few
#    inputs. The networks also see seven groups instead of eight, which changes
#    what the remaining groups have to capture.
# 2. **Not the timing correction.** The paper's Figure 5 comes from the
#    original training window, and our ranking disagrees just as much under
#    that timing (the counts above).
# 3. **Ensemble size.** Our gradients average the best networks of a smaller
#    ensemble than the paper's 10 of 100. Gradient rankings of small
#    ensembles can be noisy, especially for groups with similar shares.
# 4. **Scaling of the gradients.** We take gradients with respect to the
#    inputs after scaling them to $[-1, 1]$, so a series with a few extreme
#    months (for example, many price series in 1974 and 2008) has its typical
#    variation squeezed into a narrow range. The paper does not say how it
#    scales the inputs for this exercise.
#
# Under the original timing the figure is:

# %%
figure("figure5_variable_importance_lookahead.png")
