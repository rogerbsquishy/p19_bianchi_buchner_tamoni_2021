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
# # Deliverable 5: Reconciliation with the corrigendum
#
# **Task.** Reconcile against the corrigendum: state which set of published
# numbers the pipeline matches, and diagnose the difference.
#
# **Status: done.** This page shows:
#
# 1. The answer in one paragraph
# 2. The original paper's timing: Tables 1 and 2
# 3. Every row against both papers
# 4. Why the networks fall short under the corrigendum's timing
# 5. Economic value against both papers

# %%
import pandas as pd

from notebook_helpers import figure, md, r2_table, read, report_numbers

N = report_numbers()

# %% [markdown]
# ## 1. The answer
#
# The corrigendum revises the timing of the estimation window: at origin $t$
# the window must end 12 months earlier, because the last 11 annual returns in
# the original window are not yet realized at $t$. Our pipeline implements both
# procedures on the same data and code (`BBT_NO_LOOKAHEAD`; files with a
# `_lookahead` suffix use the original window), which isolates the effect of
# this adjustment.

# %% tags=["remove-input"]
md(
    f"**Which numbers do we match?** Under the corrigendum's timing, our linear "
    f"and tree models are within a median **{N['MedianGapLinCorr']} pp** of Tables "
    f"R1 and R2, while our networks exhibit a larger median absolute discrepancy "
    f"of **{N['MedianGapNNCorr']} pp** and lie below the published values in "
    f"{N['NNBelowPaperCorr']} of {N['NNRowsCorr']} rows. Under the original timing, "
    f"the corresponding discrepancies to the original Tables 1 and 2 are "
    f"**{N['MedianGapLinOrig']}** and **{N['MedianGapNNOrig']} pp**. Switching only "
    f"the training window moves our results from the original tables toward the "
    f"corrected ones. The result is a **qualitative reconciliation rather than a "
    f"complete numerical replication**: {N['NRowsWithinTolCorr']} of "
    f"{N['NRowsCorr']} rows match the corrigendum within "
    f"{N['ReplicationTolerance']} pp under its timing, and "
    f"{N['NRowsWithinTolOrig']} of {N['NRowsOrig']} match the original paper "
    f"under the original timing."
)

# %% [markdown]
# ## 2. The original paper's timing
#
# ### Table 1: forward rates only, original (look-ahead) timing

# %%
r2_table("table1_r2oos_lookahead.csv")

# %% [markdown]
# ### Table 2: forward rates and macroeconomic predictors, original timing

# %% tags=["remove-input"]
md(
    f"With the original window our 32-16-8 hybrid network reaches an EW "
    f"$R^2_{{OOS}}$ of **{N['HybridEWOursOrig']}%** against the published "
    f"**{N['HybridEWPaperOrig']}%**."
)

# %%
r2_table("table2_r2oos_lookahead.csv")

# %% [markdown]
# ## 3. Every row against both papers
#
# EW $R^2_{OOS}$ and the mean absolute gap (MAG, pp) over the six maturities:
# the original timing against the original paper, and the corrigendum timing
# against the corrigendum. A row matches the published table when its MAG is
# within the replication tolerance (bold in the report's table).

# %%
rec = read("reconciliation_r2oos.csv")
table = rec.set_index(["table", "label"])[
    ["orig_paper_EW", "orig_ours_EW", "orig_mean_abs_gap",
     "corr_paper_EW", "corr_ours_EW", "corr_mean_abs_gap"]
]  # fmt: skip
table.columns = pd.MultiIndex.from_product(
    [["original timing vs. original paper", "corrigendum timing vs. corrigendum"],
     ["paper EW", "ours EW", "MAG"]]
)  # fmt: skip
table.round(1)

# %%
rec["family"] = rec["model"].str.match(r"^(NN|Ensem)").map(
    {True: "neural networks", False: "linear and trees"}
)
rec.groupby("family")[["orig_mean_abs_gap", "corr_mean_abs_gap"]].median().round(1).rename(
    columns={"orig_mean_abs_gap": "median MAG, original", "corr_mean_abs_gap": "median MAG, corrigendum"}
)

# %%
figure("reconciliation_scatter.png")

# %% [markdown]
# ## 4. Why the networks fall short under the corrigendum's timing

# %% tags=["remove-input"]
md(
    f"The networks are the rows that miss under the corrigendum timing: the "
    f"{N['NNFwdNModels']} forward-rate-only networks are on average "
    f"{N['NNFwdMAG']} pp from Table R1 over the six maturities, and the networks "
    f"with macroeconomic predictors {N['NNMacroMAG']} pp from Table R2. We "
    f"document this gap rather than close it, because we train {N['NNMC']} "
    "networks per model instead of the original ensemble size of 100 and did not "
    "retrain at that size. Four empirical patterns emerge from the forecast "
    "comparisons.\n\n"
    f"- **The shortfall is systematic.** All {N['NNFwdNShortTwo']} of the "
    f"{N['NNFwdNModels']} forward-rate-only networks fall below R1 at the 2-year "
    f"maturity, by {N['NNFwdShortTwoLow']} to {N['NNFwdShortTwoHigh']} pp, and the "
    f"gap shrinks with maturity to an average of {N['NNFwdGapTenMean']} pp at 10 "
    "years. Seed noise at our ensemble size moves a row by a few pp in either "
    "direction, so the systematic nature of the shortfall suggests that random "
    "initialization alone is unlikely to explain it. Without repeated-seed "
    "evidence at the original ensemble size, this remains suggestive.\n"
    "- **The macroeconomic panel is not the main cause.** The forward-rate-only "
    "networks use no macroeconomic data and still fall short. The rebuilt panel "
    "may add to the larger gaps of the networks with macroeconomic predictors.\n"
    f"- **The timing correction is where the gap appears.** With the original "
    f"window, the same code and data match the original paper (median network "
    f"gap {N['MedianGapNNOrig']} pp). The shortfall appears only when the 11 most "
    "recent, not-yet-realized returns leave the training window, which suggests "
    "that those returns kept the short-maturity forecasts from overfitting. We "
    "have not tested this directly.\n"
    "- **One candidate explanation is the units of the targets.** With a fixed L1/L2 "
    "penalty grid, the units of the returns set how strongly the penalty bites, "
    "and the authors' code does not show which units they used. Training on "
    "decimal rather than percent returns (`BBT_NN_TARGET_SCALE`) brought the "
    "forward-rate-only networks close to R1 but made the hybrid networks much "
    "worse, so percent remains the default.\n\n"
    "Target scaling, ensemble construction, and regularization are therefore "
    "candidate explanations for the remaining gap, not demonstrated causes."
)

# %% [markdown]
# Our $R^2_{OOS}$ minus the corrigendum's, by maturity, for the single
# forward-rate-only networks:

# %%
gaps = read("r2oos_vs_paper.csv")
single = (gaps["table"] == "Table 1") & gaps["model"].str.match(r"^NN\d")
nn_gaps = gaps[single].pivot_table(index="label", columns="column", values="gap", sort=False)
nn_gaps[["xr2", "xr3", "xr4", "xr5", "xr7", "xr10", "EW"]].round(1)

# %% [markdown]
# ## 5. Economic value against both papers
#
# CER gains (percent) of every Table 5/R3 cell: ours under each timing next to
# the paper it should match.

# %%
cer = read("reconciliation_cer.csv")
cer.pivot_table(
    index=["row", "assets", "predictors"], columns="target", values=["paper", "ours"], sort=False
).round(2)
