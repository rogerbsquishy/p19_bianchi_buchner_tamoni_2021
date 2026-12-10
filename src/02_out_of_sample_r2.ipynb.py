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
# # Deliverable 2: Out-of-sample $R^2$ by maturity and method
#
# **Task.** Replicate the main out-of-sample $R^2$ results by maturity and
# method, against the Cochrane-Piazzesi and forward-rate-only benchmarks.
#
# **Status: done.** Linear and tree models are close to the corrigendum's
# Tables R1 and R2; the neural networks fall short of R1/R2 under the corrected timing
# (diagnosed in Deliverable 5). This page shows:
#
# 1. How $R^2_{OOS}$ is measured
# 2. Table R1: forward rates only (the forward-rate-only models)
# 3. Table R2: forward rates and macroeconomic predictors
# 4. The benchmarks side by side: Cochrane-Piazzesi, forward-rate-only, and
#    macroeconomic
# 5. Our rows against the published ones
# 6. Figure R1: where the networks' gains come from
#
# All results use the corrigendum's training window (the default). The
# original paper's timing is on the Deliverable 5 page.

# %%
import pandas as pd

from notebook_helpers import figure, md, r2_table, read, report_numbers

N = report_numbers()

# %% [markdown]
# ## 1. Measurement
#
# $R^2_{OOS} = 1 - \sum_t (rx_{t+12} - \widehat{rx}_{t+12})^2 / \sum_t
# (rx_{t+12} - \overline{rx}_t)^2$ compares each model's squared forecast
# errors with those of the historical mean $\overline{rx}_t$, so a positive
# value beats the expectations-hypothesis investor and a negative value means
# the model's squared errors exceed the benchmark's. Forecasts are recursive:
# at each origin the model is re-estimated on data available then, and under
# the corrigendum's timing the training window ends 12 months before the
# origin, because the last 11 annual returns are not yet realized. `EW` is the
# equal-weighted portfolio of the six maturities. Stars mark the one-sided
# Clark-West test of equal predictive accuracy against the historical mean,
# with Newey-West standard errors (12 lags) for the overlap of the 12-month
# returns: * 10%, ** 5%, *** 1%, shown only when $R^2_{OOS} > 0$.

# %% tags=["remove-input"]
md(
    f"Each neural network is an ensemble: we train **{N['NNMC']}** networks from "
    f"different seeds and average the **{N['NNAvg']}** with the lowest validation "
    f"loss at every one of the {N['NOrigins']} origins (the original ensemble size "
    f"is 100 networks, of which 10 are averaged). A row *matches* the paper if its mean absolute gap to the "
    f"published row is at most **{N['ReplicationTolerance']} pp**."
)

# %% [markdown]
# ## 2. Table R1: forward rates only
#
# The forward-rate-only models: PCA and PLS on the ten forward rates,
# penalized regressions, trees, and neural networks. PCA with all ten
# components is the Cochrane-Piazzesi (2005) regression on every forward rate.
#
# Many models have a negative $R^2_{OOS}$ under the corrected timing, most
# strikingly PCA(10). Forward rates are highly persistent and nearly
# collinear, so an unrestricted regression on all of them fits noise in the
# estimation window, whereas shrinkage, fewer components, and averaging
# across networks trade some bias for lower variance; predictive
# relationships may also be unstable over time. These are plausible
# mechanisms, not independently established explanations.

# %%
r2_table("table1_r2oos.csv")

# %% [markdown]
# ## 3. Table R2: forward rates and macroeconomic predictors
#
# "Using CP factor" rows add the macroeconomic panel to the Cochrane-Piazzesi factor;
# "using fwd rates directly" rows add it to the ten forward rates. The hybrid
# networks feed forward rates and macroeconomic data through separate layers; the
# group ensembles fit one network per McCracken-Ng group.

# %%
r2_table("table2_r2oos.csv")

# %% [markdown]
# ## 4. The benchmarks side by side
#
# EW $R^2_{OOS}$ (percent) of the benchmark models and the main machine
# learning models, ours next to the corrigendum's.

# %%
gaps = read("r2oos_vs_paper.csv")
ew = gaps[gaps["column"] == "EW"].set_index("model")
rows = {
    "Cochrane-Piazzesi: all 10 forward rates (PCA 10 of 10)": "PCA10_fwd",
    "Level, slope, curvature (PCA 3 of 10)": "PCA3_fwd",
    "Forward rates only: elastic net": "ElasticNet_fwd",
    "Forward rates only: extreme trees": "ET_fwd",
    "Forward rates only: network combination (EW)": "NNavgEW_fwd",
    "CP factor + macro: elastic net": "ElasticNet_macro_cp",
    "Ludvigson-Ng factors + CP factor": "PCALN_macro_cp",
    "Fwd rates + macro: extreme trees": "ET_macro_fwd",
    "Fwd rates + macro: network combination (EW)": "NNavgEW_macro",
}
pd.DataFrame(
    {
        "ours": [ew.loc[m, "ours"] for m in rows.values()],
        "corrigendum": [ew.loc[m, "corrigendum"] for m in rows.values()],
    },
    index=list(rows),
).round(1)

# %% [markdown]
# ## 5. Our rows against the published ones
#
# Every row and maturity of Tables R1 and R2, our value against the
# corrigendum's. The interactive version, with both timings, is the chart
# *Out-of-sample R2: ours vs. published*.

# %% tags=["remove-input"]
md(
    f"Under the corrigendum's timing, our linear and tree models match Tables "
    f"R1 and R2 within a median **{N['MedianGapLinCorr']} pp**, while our networks "
    f"exhibit a larger median absolute discrepancy of **{N['MedianGapNNCorr']} pp** "
    f"and lie below the published values in {N['NNBelowPaperCorr']} of "
    f"{N['NNRowsCorr']} rows. "
    f"**{N['NRowsWithinTolCorr']} of {N['NRowsCorr']}** rows are within "
    f"{N['ReplicationTolerance']} pp of the corrigendum."
)

# %%
rec = read("reconciliation_r2oos.csv")
rec["matches"] = rec["corr_mean_abs_gap"] <= float(N["ReplicationTolerance"])
rec.set_index(["table", "label"])[
    ["corr_paper_EW", "corr_ours_EW", "corr_mean_abs_gap", "matches"]
].rename(
    columns={
        "corr_paper_EW": "corrigendum EW",
        "corr_ours_EW": "ours EW",
        "corr_mean_abs_gap": "mean abs. gap (pp)",
    }
).round(1)

# %% [markdown]
# ## 6. Figure R1: where the gains come from
#
# Cumulative difference in squared errors between the historical mean and the
# network combinations, 10-year bond. A rising line means the network is
# beating the historical mean. Both end ahead of it, but their gains come in a
# few episodes rather than steadily, which motivates the credit-stress
# extension (Deliverable 7).

# %%
figure("figure_r1_sse.png")
