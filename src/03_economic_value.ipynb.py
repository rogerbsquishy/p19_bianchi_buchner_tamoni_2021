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
# # Deliverable 3: Economic value for a mean-variance bond investor
#
# **Task.** Replicate the economic-value results: the utility gains and
# portfolio performance for a mean-variance bond investor.
#
# **Status: done for the single-bond allocations; the multivariate column is
# not replicated, and we show why.** Power utility (Panel B) is not computed:
# its solution is in the paper's Internet Appendix D.1, which we do not have.
# This page shows:
#
# 1. The investor
# 2. Certainty-equivalent gains, corrigendum timing (Table R3, Panel A)
# 3. Certainty-equivalent gains, original timing (Table 5, Panel A)
# 4. Why the multivariate ("All") column differs from the paper
# 5. Sharpe ratios in expansions and recessions (Table 6)

# %%
from notebook_helpers import cer_table, md, read, report_numbers

N = report_numbers()

# %% [markdown]
# ## 1. The investor
#
# A mean-variance investor with risk aversion $\gamma = 5$ allocates between
# one bond (2- or 10-year) or all six bonds ("All") and the one-year rate,
# using each model's forecast. The covariance is the Thornton-Valente
# exponentially weighted estimate of past forecast errors, and weights are
# winsorized to $[-1, 2]$. The certainty-equivalent return (CER) gain is
# measured against an investor who uses the historical mean (the
# expectations-hypothesis, or EH, investor), annualized, in percent. The rows
# are the paper's: the best network, the group-ensemble network, and the two
# network combinations.

# %% [markdown]
# ## 2. CER gains, corrigendum timing (compare Table R3, Panel A)
#
# "ours" next to "paper" for every allocation and predictor set.

# %%
cer_table("table5_cer_corrigendum.csv")

# %% [markdown]
# ## 3. CER gains, original timing (compare Table 5, Panel A)

# %% tags=["remove-input"]
md(
    f"Under the original timing our group-ensemble network gives a 10-year CER "
    f"gain of **{N['EnsemCERTenOursOrig']}%** against the published "
    f"**{N['EnsemCERTenPaperOrig']}%**; under the corrigendum timing the same "
    f"network gives **{N['EnsemCERTenOursCorr']}%**. Estimation timing therefore "
    "affects investor welfare as well as forecast accuracy. These are theoretical "
    "certainty-equivalent gains: they ignore transaction costs and rebalancing "
    "frictions and use the information set described in Deliverable 1, so they "
    "are not the performance of an implementable trading strategy."
)

# %%
cer_table("table5_cer_lookahead.csv")

# %% [markdown]
# ## 4. Why the multivariate ("All") column differs from the paper

# %% tags=["remove-input"]
md(
    f"Our 10-year CERs are close to the paper, but our multivariate CERs are "
    f"between **{N['AllCEROursLowCorr']}** and **{N['AllCEROursHighCorr']}%** under "
    f"the corrigendum timing and between {N['AllCEROursLowOrig']} and "
    f"{N['AllCEROursHighOrig']}% under the original timing, against "
    f"{N['AllCERPaperLow']} to {N['AllCERPaperHigh']}% in the paper. "
    "The diagnostics below show why that column is fragile.\n\n"
    f"- **The covariance estimate is nearly singular.** Forecast errors at "
    f"adjacent maturities have an average correlation of at least "
    f"{N['AllErrCorrCorr']}, so the median condition number of the six-maturity "
    f"covariance is between {N['AllCondLowCorr']} and {N['AllCondHighCorr']}.\n"
    f"- **Almost every weight sits at a bound.** {N['AllBoundsLowCorr']} to "
    f"{N['AllBoundsHighCorr']}% of the multivariate weights hit $[-1, 2]$, for the "
    f"historical-mean investor as well as the models; for the 10-year bond alone "
    f"the share is {N['TenBoundsNNMacroCorr']}% for the group-ensemble network.\n"
    f"- **The CER then depends on details the paper does not fully specify.** "
    f"Removing the bounds, or setting the covariances between maturities to zero, "
    f"moves our multivariate CERs by up to {N['AllVariantMoveCorr']} pp "
    f"({N['AllVariantMoveOrig']} pp under the original timing) and reorders the "
    f"models.\n\n"
    "We therefore treat the 10-year column as the replicated result and the "
    "multivariate column as not replicated. We do not compute Panel B (power "
    "utility): its solution is in the paper's Internet Appendix D.1, which we do "
    "not have, and with the weights at their bounds it would have the same problem."
)

# %%
read("table5_all_diagnostics.csv", index_col=0).drop(columns="model").round(2)

# %% [markdown]
# ## 5. Sharpe ratios in expansions and recessions (compare Table 6)
#
# Annualized Sharpe ratios of the forecast-based allocations, split by NBER
# regime, corrigendum timing, with the published values.

# %% tags=["remove-input"]
md(
    f"Sharpe ratios are higher in recessions in **{N['NSharpeRecHigherCorr']} of "
    f"{N['NSharpeCellsCorr']}** cases: the forecasts pay off when a bond investor "
    "most wants them, as in the paper."
)

# %%
read("table6_sharpe.csv", index_col=0).round(2)
