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
# # Deliverable 6: Update through the latest data and the 2022 bond drawdown
#
# **Task.** Extend the sample through the latest data, which now includes the
# 2022 bond drawdown, by a wide margin the hardest out-of-sample period in
# the modern data.
#
# **Status: done.** Every model is re-estimated on the extended sample under
# the corrigendum's timing (`--BBT_SAMPLE=extended`; files with an `_ext`
# suffix). This page shows:
#
# 1. Why the extended sample ends in 2024:12
# 2. Five windows of forecast origins
# 3. Forward rates only (Table R1, extended)
# 4. Forward rates and macroeconomic predictors (Table R2, extended): the year
#    2020
# 5. **The 2022 bond drawdown**
# 6. Economic value on the extended sample

# %%
from pathlib import Path

from notebook_helpers import figure, md, r2_table, read, report_numbers
from pull_liu_wu import load_liu_wu
from settings import config

N = report_numbers()
liu_wu_end = load_liu_wu(Path(config("DATA_DIR"))).index[-1]
D_WINDOW = f"{N['ExtPostStart']}\u2013{N['ExtLastOrigin']}"  # window D

# %% [markdown]
# ## 1. Why the extended sample ends in 2024:12

# %% tags=["remove-input"]
md(
    f"The last forecast origin is **{N['ExtLastOrigin']}**, which gives "
    f"{N['NOriginsExt']} out-of-sample origins from {N['OOSStart']} (the "
    f"replication has {N['NOrigins']}). Two constraints set it. Each target is "
    "the excess return over the *next* 12 months, so an origin is usable only "
    "once its return is realized a year later. And the Liu-Wu zero-coupon curve "
    f"used for the returns, as in the paper, currently ends in {liu_wu_end:%Y:%m}, "
    f"so the last origin whose 12-month return is observed is {N['ExtLastOrigin']}. "
    "The extended "
    "sample therefore covers the whole 2022 drawdown and its recovery.\n\n"
    "**Macroeconomic data.** The extension uses the same panel rebuilt from FRED "
    "as the replication, which holds the latest available revised observations "
    "for the whole sample, including 1971-2017. The paper uses the 2019 FRED-MD "
    "vintage, which ends in early 2019 and could not cover the extension, so the "
    "effect of the revisions cannot be quantified separately. One series that FRED "
    "discontinued in 2021 (`MZMSL`) is dropped, so the extended panel has one "
    "series fewer. Parallelized estimation on the University of Chicago RCC "
    "Midway cluster, submitted as SLURM batch jobs, reduced the time to "
    "re-estimate every model on the extended sample from over 24 hours on local "
    "hardware to approximately 30 minutes; the forecasts are committed in "
    "`data_manual/forecasts/oos_forecasts_ext/`."
)

# %% [markdown]
# ## 2. Five windows of forecast origins
#
# The published tables end in 2017:12, so the extended tables carry no
# published values. Instead we compare windows of origins, all from the saved
# forecasts:
#
# | Window | Origins | Purpose |
# |---|---|---|
# | A | Replication, 1989:01-2017:12 | the forecasts behind Deliverable 2 |
# | B | Extended, 1989:01-2024:12 | the full extended sample |
# | C | Extended forecasts, cut to A's months | like-for-like with A (one series fewer, new network seeds) |
# | D | Post-publication, 2018:01-2024:12 | months the paper never saw |
# | E | B without the 2020 origins | a diagnostic chosen after seeing B, not a pre-specified test |
# | F | 2022 drawdown: origins whose 12-month return includes 2022 | section 5 below |
#
# For each table and window: how many models beat the historical mean, how
# many significantly (Clark-West $p < 0.10$), the rank correlation with
# window A, and the best model.

# %%
read("sample_comparison_summary.csv", index_col=[0, 1]).round(2)

# %% [markdown]
# The interactive chart *Out-of-sample R2 by sample window* plots every model
# in every window.

# %% [markdown]
# ## 3. Forward rates only (Table R1, extended sample)

# %% tags=["remove-input"]
md(
    f"The ranking of the models hardly moves: its Spearman correlation with window "
    f"A is **{N['ExtOneRhoB']}** for the full extended sample. The longer sample "
    f"does not rescue the networks, though. Of the {N['ExtOneModels']} rows, "
    f"{N['ExtOnePositiveA']} beat the historical mean in A and "
    f"{N['ExtOnePositiveB']} in B, and {N['ExtOneSignifB']} do so significantly in "
    f"B. The equal-weighted network combination has an $R^2_{{OOS}}$ of "
    f"{N['ExtNNFwdEWA']}% in A, {N['ExtNNFwdEWB']}% in B, and {N['ExtNNFwdEWD']}% "
    f"in the post-publication months, where the best model is "
    f"{N['ExtOneBestD']} ({N['ExtOneBestEWD']}%)."
)

# %%
r2_table("table1_r2oos_ext.csv")

# %% [markdown]
# ## 4. Forward rates and macroeconomic predictors (Table R2, extended): the year 2020

# %% tags=["remove-input"]
md(
    f"Here the extension changes the result, and the reason is the year 2020. In "
    f"window A, {N['ExtTwoPositiveA']} of the {N['ExtTwoModels']} rows beat the "
    f"historical mean, {N['ExtTwoSignifA']} of them significantly. Over the full "
    f"extended sample only {N['ExtTwoPositiveB']} do, and the network combination "
    f"falls from {N['ExtNNMacroEWA']}% to {N['ExtNNMacroEWB']}%, and to "
    f"{N['ExtNNMacroEWD']}% after 2017. After the 2020 macroeconomic shock the "
    f"models with macroeconomic predictors extrapolate: **{N['ExtNPeakOverHundred']} models forecast a 10-year "
    f"excess return above 100%** at least once in 2020, and the Ludvigson-Ng "
    f"factor model (`{N['ExtPeakModel']}`) forecasts {N['ExtPeakValue']}% in a "
    f"single month. Without the 2020 origins (window E), {N['ExtTwoPositiveE']} "
    f"rows beat the historical mean, {N['ExtTwoSignifE']} significantly, the "
    f"network combination has an $R^2_{{OOS}}$ of {N['ExtNNMacroEWE']}%, and the "
    f"rank correlation with A rises from {N['ExtTwoRhoB']} to {N['ExtTwoRhoE']}. "
    f"Window C, which keeps A's months, shows that the new panel and seeds do not "
    f"cause the fall: its network combination has an $R^2_{{OOS}}$ of "
    f"{N['ExtNNMacroEWC']}%.\n\n"
    "Leaving out 2020 is a check, not a result: the 2020 forecasts are real "
    "out-of-sample forecasts, and in them the networks with macroeconomic "
    "predictors fail. The corrected result for those networks holds in the "
    "replication's months and outside 2020, but not through the 2020 macroeconomic "
    "shock. More broadly, the deterioration in predictive performance during the "
    "extended sample raises questions about the stability of historically "
    "estimated relationships between forward rates, macroeconomic conditions, and "
    "subsequent bond excess returns."
)

# %%
r2_table("table2_r2oos_ext.csv")

# %% [markdown]
# The largest 10-year forecast (absolute, percent) of each model at the 2020
# origins:

# %%
read("sample_comparison_peaks.csv", index_col=0).head(10)

# %% [markdown]
# Cumulative squared-error difference against the historical mean, 10-year
# bond, extended sample (compare Figure R1):

# %%
figure("figure_r1_sse_ext.png")

# %% [markdown]
# EW $R^2_{OOS}$ and rank of every row in every window (stars: Clark-West):

# %%
ranked = read("sample_comparison_r2oos.csv").set_index(["table", "label"])
ranked[[f"{c}_{w}" for c in ("EW", "rank") for w in "ABCDE"]].round(1)

# %% [markdown]
# ## 5. The 2022 bond drawdown
#
# %% tags=["remove-input"]
md(
    f"Window F holds the {N['DDOrigins']} origins from {N['DDStart']} to "
    f"{N['DDEnd']}: exactly the origins whose 12-month holding period includes a "
    "month of 2022. It is defined by the calendar alone, before looking at any "
    "forecast (`src/drawdown_2022.py`).\n\n"
    f"**These are the worst months of the sample for a bond investor.** The "
    f"10-year excess return averages **{N['DDRealTen']}%** over window F, against "
    f"{N['DDRealTenAll']}% over all {N['NOriginsExt']} extended-sample origins, "
    f"and reaches {N['DDMinTen']}% at the {N['DDMinTenOrigin']} origin; the 2- and "
    f"5-year excess returns average {N['DDRealTwo']}% and {N['DDRealFive']}%. The "
    f"worst run of {N['DDOrigins']} consecutive origins in the extended sample "
    f"starts at {N['DDWorstStart']} (mean {N['DDWorstMean']}%) and largely "
    f"overlaps window F. The window holds {N['DDOriginSharePct']}% of the origins "
    f"but **{N['DDSSEShareTenPct']}% of the historical mean's squared 10-year "
    f"forecast errors** ({N['DDSSEShareEWPct']}% for the equal-weighted "
    "portfolio).\n\n"
    f"**Almost no model foresaw the drawdown.** The historical mean forecasts a "
    f"10-year excess return of {N['DDBenchTen']}% on average in window F, and only "
    f"{N['DDOneNegMean']} of the {N['DDOneModels']} forward-rate models "
    f"({N['DDOneNegMeanModels']}) and "
    f"{N['DDTwoNegMean']} of the {N['DDTwoModels']} models with macroeconomic "
    "predictors forecast a "
    f"negative average. The network combinations forecast {N['DDNNFwdMeanTen']}% "
    f"(forward rates) and {N['DDNNMacroMeanTen']}% (with macroeconomic predictors), the "
    f"Cochrane-Piazzesi regression {N['DDCPMeanTen']}%.\n\n"
    f"**But relative to the historical mean, the models do better in the "
    f"drawdown, not worse.** Most forecast a lower return than the historical "
    f"mean ({N['DDOneBelowBench']} of {N['DDOneModels']} in Table R1 and "
    f"{N['DDTwoBelowBench']} of {N['DDTwoModels']} in Table R2). "
    f"**{N['DDOnePositiveF']} of the {N['DDOneModels']}** rows of Table R1 and "
    f"**{N['DDTwoPositiveF']} of the {N['DDTwoModels']}** rows of Table R2 have a "
    f"positive EW $R^2_{{OOS}}$ in window F, against {N['DDOnePositiveD']} and "
    f"{N['DDTwoPositiveD']} over {D_WINDOW}. The best are "
    f"{N['DDOneBest']} in Table R1 ({N['DDOneBestEW']}%) and {N['DDTwoBest']} in "
    f"Table R2 ({N['DDTwoBestEW']}%). The network combination with macro "
    f"variables has an EW $R^2_{{OOS}}$ of {N['DDNNMacroEW']}% in window F against "
    f"{N['DDNNMacroEWD']}% over {D_WINDOW}, and its 10-year CER gain is "
    f"{N['DDCERNNMacroF']}% against {N['DDCERNNMacroD']}%, because an investor who "
    "expects a lower return holds less of the bond as it falls. With "
    f"{N['DDOrigins']} overlapping annual returns these are descriptive "
    "statistics, not tests. The drawdown is hard in absolute terms, but it is "
    "not where the models lose to the historical mean; that happens in 2020."
)

# %%
figure("drawdown_2022.png")

# %% [markdown]
# Every row of Tables R1 and R2 in the drawdown window (percent; the
# interactive chart *Forecasts through the 2022 bond drawdown* shows the
# series):

# %%
dd = read("drawdown_2022_r2oos.csv").set_index(["table", "label"])
dd[["EW_D", "EW_F", "xr10_F", "mean_forecast_xr10_F"]].rename(
    columns={
        "EW_D": f"EW R2OOS {D_WINDOW}",
        "EW_F": "EW R2OOS drawdown",
        "xr10_F": "10-year R2OOS drawdown",
        "mean_forecast_xr10_F": "mean 10-year forecast drawdown",
    }
).round(1)

# %% [markdown]
# 10-year CER gains (percent) in the post-publication window (D) and in the
# drawdown (F):

# %%
cer = read("drawdown_2022_cer.csv")
cer[(cer["assets"] == "10y") & (cer["forecasts"] != "delta")].pivot_table(
    index="row", columns=["forecasts", "window"], values="cer", sort=False
).round(2)

# %% [markdown]
# ## 6. Economic value on the extended sample

# %% tags=["remove-input"]
md(
    f"The 10-year CER gain of the network combination with macroeconomic predictors is "
    f"{N['ExtCERNNMacroA']}% in A, {N['ExtCERNNMacroB']}% in B, "
    f"{N['ExtCERNNMacroD']}% in D and {N['ExtCERNNMacroE']}% in E; from forward "
    f"rates only it is {N['ExtCERNNFwdA']}% in A, {N['ExtCERNNFwdB']}% in B and "
    f"{N['ExtCERNNFwdD']}% in D. The CER falls much less than the $R^2_{{OOS}}$ in "
    "window B because the weights are winsorized to $[-1, 2]$, which caps the "
    f"loss from an extreme forecast. {N['ExtNSharpeRecHigher']} of "
    f"{N['ExtNSharpeCells']} Sharpe ratios are higher in recessions; the only "
    "recession after 2017 is the one in 2020, so those estimates rest on two "
    "months."
)

# %% [markdown]
# CER gains, extended sample (Table R3 layout, ours only):

# %%
cer_ext = read("table5_cer_corrigendum_ext.csv", index_col=0)
cer_ext[[c for c in cer_ext.columns if not c.endswith(("_p", "_paper"))]].round(2)

# %% [markdown]
# 10-year and six-bond CER gains in windows A-E:

# %%
comp = read("sample_comparison_cer.csv")
comp[(comp["assets"].isin(["10y", "All"])) & (comp["forecasts"] != "delta")].pivot_table(
    index=["assets", "row"], columns=["forecasts", "window"], values="cer", sort=False
).round(2)

# %% [markdown]
# Sharpe ratios in NBER expansions and recessions, extended sample:

# %%
read("table6_sharpe_ext.csv", index_col=0).round(2)
