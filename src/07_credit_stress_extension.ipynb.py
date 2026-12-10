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
# # Deliverable 7: Extension: credit stress and bond return predictability
#
# **Question.** Bianchi, Büchner, and Tamoni find that the networks' gains
# come in a few episodes (Figure R1) and that the economic value of the
# forecasts is largest in recessions (Table 6). Do these findings extend to
# periods of *credit-market stress*, which can reflect shifts in risk
# appetite, liquidity, and the demand for safe assets outside recessions?
#
# **Status: done, on both samples (1989:01-2017:12 and 1989:01-2024:12).**
# Both tests were specified before they were run, in the pre-registration
# `docs_src/CRISIS_PREREG.md`. This page is the write-up:
#
# 1. Measuring credit-market stress
# 2. Test 1: do the networks do relatively better during stress? (with a
#    matched-information robustness check, not pre-registered)
# 3. Test 2: does stress carry information beyond forward rates?
# 4. Discussion and limitations
# 5. Appendix: rule comparison, sensitivity grid, drop-one checks, and the
#    matched-information table

# %%
import pandas as pd

from notebook_helpers import figure, md, read, report_numbers

N = report_numbers()

# %% [markdown]
# ## 1. Measuring credit-market stress
#
# We use the spread between Moody's Baa corporate bond yield and the 10-year
# Treasury yield (FRED `BAA10YM`). Rather than its level, we use its
# *change*, to separate abrupt deteriorations from persistently high credit
# risk. Month $t$ is a stress month when the three-month change in the spread
# exceeds its expanding 90th percentile, computed with data through month $t$
# only and at least 120 past changes. The threshold therefore uses no future
# data (tested in `src/test_crisis_measure.py`). The interactive chart
# *Credit-stress indicator* shows the spread and the threshold.

# %% tags=["remove-input"]
md(
    f"The indicator classifies **{N['CrisisFlagSharePct']}%** of months between "
    f"1971 and 2025 as stress months. It is on during **{N['CrisisNEpisodesOn']} of "
    f"the {N['CrisisNEpisodes']}** historical stress episodes listed before the "
    f"tests (all but the {N['CrisisEpisodesOff']}); "
    f"{N['CrisisNEpisodesOnNotRec']} of those occur outside NBER recessions, "
    "including the 1987 crash, the 1998 LTCM crisis, and the 2022 interest-rate "
    f"shock. Only {N['CrisisFlagsInRecPct']}% of stress months fall in NBER "
    f"recessions, and the VIX averages {N['CrisisVIXFlagged']} in stress months "
    f"against {N['CrisisVIXOther']} in normal months (1990 onward): the indicator "
    "captures financial disruptions beyond contractions in activity. It uses a "
    "three-month change, so it identifies stress that is under way rather than "
    "predicting its onset.\n\n"
    f"We compared {N['CrisisNRules']} candidate rules against the episode list "
    "(appendix). The chosen rule identifies as many episodes as the "
    "80th-percentile spread-level rule while classifying approximately "
    "one-quarter as many months as periods of stress, and it identifies all "
    "three episodes before the out-of-sample period. No forecast result "
    "entered the choice, but the episode coverage is not an independent "
    "validation of the chosen rule. The baseline is thus an economically "
    "motivated, empirically calibrated indicator rather than an objectively "
    "optimal rule, so Test 2 also reports a sensitivity grid."
)

# %%
figure("crisis_measure.png")

# %% [markdown]
# Historical stress episodes and whether the indicator was on:

# %%
read("crisis_episodes.csv", index_col=0)

# %%
read("crisis_validation.csv", index_col=0).round(2)

# %% [markdown]
# ## 2. Test 1: bond return predictability across financial regimes
#
# We split the out-of-sample forecasts of the equal-weighted network
# combination of Table R2 and of PCA(10), the linear forward-rate benchmark,
# by the indicator at each forecast origin, and compute $R^2_{OOS}$ against
# the historical mean separately for stress and normal months, on identical
# dates for both models and without re-estimation. Robustness splits: VIX
# above 30, and a Treasury safe-haven regime (a negative 36-month rolling
# correlation between changes in the VIX and in the 10-year yield).

# %% tags=["remove-input"]
md(
    "**Before Test 1**, as pre-registered, we examined the replication gap under "
    f"the corrected timing: our network combination has an EW $R^2_{{OOS}}$ of "
    f"{N['NNCombEWOursCorr']}% against the published {N['NNCombEWPaperCorr']}% "
    "(Deliverable 5 explains the gap). Test 1 uses the replicated forecasts, "
    "subject to this limitation."
)

# %%
rows = [
    (f"{N['OOSStart']}-{N['SampleEnd']}", "Stress", f"{N['RegimeNStress']} ({N['RegimeNRuns']} episodes)",
     N["RegimeNNStress"], N["RegimeLinStress"], N["RegimeGapStress"]),
    ("", "Normal", N["RegimeNNormal"], N["RegimeNNNormal"], N["RegimeLinNormal"], N["RegimeGapNormal"]),
    (f"{N['OOSStart']}-{N['ExtLastOrigin']}", "Stress",
     f"{N['RegimeExtNStress']} ({N['RegimeExtNRuns']} episodes)",
     N["RegimeExtNNStress"], N["RegimeExtLinStress"], N["RegimeExtGapStress"]),
    ("", "Normal", N["RegimeExtNNormal"], N["RegimeExtNNNormal"], N["RegimeExtLinNormal"],
     N["RegimeExtGapNormal"]),
]  # fmt: skip
pd.DataFrame(
    rows,
    columns=["sample", "months", "count", "network combination R2OOS (%)",
             "PCA(10) R2OOS (%)", "difference (pp)"],
).set_index(["sample", "months"])  # fmt: skip

# %% tags=["remove-input"]
md(
    "**Result.** The network combination outperforms PCA(10) by a larger margin "
    f"during stress months in both samples: the difference rises from "
    f"{N['RegimeGapNormal']} pp in normal months to {N['RegimeGapStress']} pp in "
    f"stress months in the original sample, and from {N['RegimeExtGapNormal']} to "
    f"{N['RegimeExtGapStress']} pp in the extended sample. **But both models do "
    "worse during credit stress**, so for the pre-registered pair the larger gap "
    "reflects a greater decline of PCA(10), not better network forecasts.\n\n"
    "**Is it one episode?** Dropping one stress episode at a time, the networks "
    f"still beat PCA(10), by {N['RegimeDropGapMin']} to {N['RegimeDropGapMax']} pp "
    f"in the original sample and {N['RegimeExtDropGapMin']} to "
    f"{N['RegimeExtDropGapMax']} pp in the extended sample. The ranking is robust; "
    "the size of the advantage is not. Absolute performance is most sensitive to "
    f"COVID-19: dropping {N['RegimeExtDropNNMaxRun']} raises the networks' stress-"
    f"month $R^2_{{OOS}}$ in the extended sample from {N['RegimeExtNNStress']}% to "
    f"{N['RegimeExtDropNNMax']}%.\n\n"
    "**Other definitions of stress give mixed results.** Under VIX above 30 the "
    f"networks' advantage is {N['RegimeVixGapStress']} pp in stress months against "
    f"{N['RegimeVixGapNormal']} pp in normal months in the original sample, and "
    f"{N['RegimeExtVixGapStress']} against {N['RegimeExtVixGapNormal']} pp in the "
    "extended sample; the safe-haven split differs across the two samples. The "
    "networks are relatively more resilient when credit spreads widen, but this "
    "does not generalize to every definition of financial stress. The regime "
    "comparisons are descriptive: we do not test formally whether the stress and "
    "normal differences are equal."
)

# %%
figure("crisis_regime_r2oos.png")

# %% [markdown]
# $R^2_{OOS}$ (%) by regime and maturity, original sample:

# %%
read("crisis_regime_r2oos.csv").set_index(["split", "regime", "model"]).round(1)

# %% [markdown]
# Extended sample:

# %%
read("crisis_regime_r2oos_ext.csv").set_index(["split", "regime", "model"]).round(1)

# %% [markdown]
# ### Robustness: matched information sets (not pre-registered)
#
# The network combination above uses forward rates *and* macroeconomic
# predictors, whereas PCA(10) uses forward rates only, so their relative
# performance mixes functional form with information set. As a robustness
# check added after the pre-registered tests, we repeat the split with the
# equal-weighted combination of the forward-rate-only networks (Table R1), so
# that both models use the same predictors.

# %%
rows = [
    (f"{N['OOSStart']}-{N['SampleEnd']}", "Stress", N["RegimeFwdNStress"],
     N["RegimeFwdNNStress"], N["RegimeFwdLinStress"], N["RegimeFwdGapStress"]),
    ("", "Normal", N["RegimeFwdNNormal"], N["RegimeFwdNNNormal"], N["RegimeFwdLinNormal"],
     N["RegimeFwdGapNormal"]),
    (f"{N['OOSStart']}-{N['ExtLastOrigin']}", "Stress", N["RegimeExtFwdNStress"],
     N["RegimeExtFwdNNStress"], N["RegimeExtFwdLinStress"], N["RegimeExtFwdGapStress"]),
    ("", "Normal", N["RegimeExtFwdNNormal"], N["RegimeExtFwdNNNormal"], N["RegimeExtFwdLinNormal"],
     N["RegimeExtFwdGapNormal"]),
]  # fmt: skip
pd.DataFrame(
    rows,
    columns=["sample", "regime", "months", "forward-rate network combination R2OOS (%)",
             "PCA(10) R2OOS (%)", "difference (pp)"],
).set_index(["sample", "regime"])  # fmt: skip

# %% tags=["remove-input"]
md(
    "**The networks' relative advantage remains concentrated in stress months:** "
    f"the difference in $R^2_{{OOS}}$ is {N['RegimeFwdGapStress']} pp in stress "
    f"months against {N['RegimeFwdGapNormal']} pp in normal months in the original "
    f"sample, and {N['RegimeExtFwdGapStress']} against {N['RegimeExtFwdGapNormal']} pp "
    "in the extended sample. Unlike the pre-registered combination, the "
    "forward-rate-only networks also do modestly *better* during stress, with an "
    f"$R^2_{{OOS}}$ of {N['RegimeFwdNNStress']}% in stress months against "
    f"{N['RegimeFwdNNNormal']}% in normal months in the original sample, and "
    f"{N['RegimeExtFwdNNStress']}% against {N['RegimeExtFwdNNNormal']}% in the "
    "extended sample. Their stress-month $R^2_{OOS}$ stays between "
    f"{N['RegimeFwdDropNNMin']}% and {N['RegimeFwdDropNNMax']}% when any single "
    "episode is excluded from the original sample. The deterioration of the "
    "pre-registered combination during stress therefore appears to come from its "
    "macroeconomic inputs rather than from the networks themselves, though the two "
    "combinations also differ in architecture (the macroeconomic side includes the "
    "hybrid networks). The improvement is small, and their $R^2_{OOS}$ in normal "
    "months is close to zero.\n\n"
    "With matched information sets, the VIX-based classification agrees with the "
    f"credit-stress result (a difference of {N['RegimeFwdVixGapStress']} pp in "
    f"stress months against {N['RegimeFwdVixGapNormal']} pp in normal months in the "
    "original sample), whereas the safe-haven classification still shows the "
    "larger difference in normal months. The appendix table has every split for "
    "both samples."
)

# %% [markdown]
# ## 3. Test 2: incremental predictive content of credit stress
#
# Test 1 shows PCA(10) deteriorates during stress. Does adding the indicator
# to the linear benchmark help?
#
# $$rx_{t+12} = \alpha + \beta' F_t + \gamma \cdot Stress_t + \varepsilon_{t+12}$$
#
# $F_t$ holds the principal components of the ten forward rates: all ten (the
# Cochrane-Piazzesi regression) in the main specification, three as a
# robustness check. Each model is estimated recursively with the corrigendum's
# 12-month training gap and compared with its restricted version
# ($\gamma = 0$) by the one-sided Clark-West test (Newey-West, 12 lags). We
# also add an NBER recession dummy to both models, which gives the recession
# dummy an informational advantage because NBER dates are announced later.

# %% tags=["remove-input"]
md(
    "**Result: no statistically significant evidence that the indicator helps.** "
    "Over the "
    f"{N['StressNMonths']} out-of-sample months, adding the indicator to PCA(10) "
    f"changes $R^2_{{OOS}}$ by **{N['StressRtwoVsNullMain']} pp** "
    f"($p = {N['StressCWpMain']}$), and adding it to PCA(3) by "
    f"**{N['StressRtwoVsNullMainThree']} pp** ($p = {N['StressCWpMainThree']}$). "
    f"None of the {N['StressNComparisons']} pre-registered comparisons is "
    f"significant; the smallest Clark-West $p$-value is {N['StressMinCWp']}.\n\n"
    f"Credit stress is associated with *lower* subsequent excess returns given "
    f"forward rates: the average coefficient in the main specification is "
    f"$\\gamma = {N['StressGammaMain']}$ pp of annual excess return, and across the "
    f"sensitivity grid it is negative in {N['StressNGridNegative']} of "
    f"{N['StressNGrid']} specifications, from {N['StressGammaGridMin']} to "
    f"{N['StressGammaGridMax']} pp. This does not translate into better "
    "out-of-sample forecasts, and neither does letting the forward-rate "
    "coefficients change in stress (interactions with the PCA(3) factors).\n\n"
    "**Why?** The Baa-Treasury spread contains the 10-year Treasury yield, which "
    "forward rates already reflect; but the Baa-Aaa spread also gives no "
    f"significant improvement ($p = {N['StressCWpBaaAaa']}$). The "
    f"{N['CrisisNFlaggedOOS']} out-of-sample stress months fall in only "
    f"{N['CrisisNRunsOOS']} episodes, too few to estimate stress-dependent "
    "coefficients precisely. And PCA(10) itself forecasts poorly under the "
    f"corrected timing ($R^2_{{OOS}} = {N['StressNullRtwoHMMain']}$%), as in "
    "Table R1.\n\n"
    f"**Extended sample.** Through {N['ExtLastOrigin']} ({N['StressExtNMonths']} "
    f"months; {N['RegimeExtNStressAdded']} more stress months: late 2018, "
    "COVID-19, and mid-2022) the result is unchanged: adding the indicator "
    f"changes $R^2_{{OOS}}$ by {N['StressExtRtwoVsNullMain']} pp "
    f"($p = {N['StressExtCWpMain']}$) for PCA(10) and "
    f"{N['StressExtRtwoVsNullMainThree']} pp ($p = {N['StressExtCWpMainThree']}$) "
    f"for PCA(3); the smallest $p$-value of the {N['StressExtNComparisons']} "
    f"comparisons is {N['StressExtMinCWp']}, and the average coefficient stays "
    f"negative ($\\gamma = {N['StressExtGammaMain']}$ pp)."
)

# %%
figure("stress_regression.png")

# %% [markdown]
# Both samples, equal-weighted portfolio: change in $R^2_{OOS}$ against the
# restricted model, Clark-West $p$-value, and average stress coefficient:

# %%
read("stress_regression_both.csv", header=[0, 1], index_col=[0, 1]).round(2)

# %% [markdown]
# By maturity, original sample:

# %%
read("stress_regression_by_maturity.csv").set_index(["group", "comparison", "column"]).round(2)

# %% [markdown]
# Extended sample, Test 2 figure:

# %%
figure("stress_regression_ext.png")

# %% [markdown]
# ## 4. Discussion and limitations
#
# Taken together, credit-market conditions matter for the *relative*
# performance of bond-return models, but there is little evidence of
# predictive content beyond forward rates. For the pre-registered pair, the
# networks' larger advantage in stress reflects a greater deterioration of
# PCA(10), not better network forecasts; with matched information sets, the
# forward-rate-only networks improve modestly during stress. Neither adding a
# stress indicator nor letting forward-rate coefficients vary across regimes
# significantly improves the linear benchmark, and Test 1 is sensitive to the
# definition of stress.

# %% tags=["remove-input"]
# One cell for the whole list, so the power caveat (it needs the numbers) stays in it
md(
    "Limitations:\n\n"
    "- Even in the extended sample, the stress months fall in few distinct "
    "episodes, and overlapping annual returns further reduce the effective "
    "number of independent observations.\n"
    "- Test 1 is descriptive: no significance test for the difference across "
    "regimes was pre-registered.\n"
    "- The results are conditional on the weaker performance of our replicated "
    "networks under the corrected timing (Deliverable 5).\n"
    "- The matched-information comparison removes the difference in predictors, "
    "but the networks and PCA(10) still differ in regularization and ensembling "
    "as well as functional form, so their relative performance cannot be "
    "attributed to nonlinearity alone. That comparison was also added after the "
    "pre-registered tests and is a robustness check.\n"
    "- The stress rule was selected with the same historical episodes it is "
    "evaluated against; the sensitivity grid limits but does not remove this.\n"
    "- The null result of Test 2 should not be read as evidence of no effect: "
    f"with {N['CrisisNFlaggedOOS']} out-of-sample stress months in "
    f"{N['CrisisNRunsOOS']} episodes in the original sample "
    f"({N['RegimeExtNStress']} in {N['RegimeExtNRuns']} through {N['ExtEnd']}), "
    "the test has limited power to detect a modest improvement."
)

# %% [markdown]
# ## 5. Appendix
#
# ### Comparison of candidate stress rules
#
# The first row is the baseline. Recession overlap is the share of stress
# months in NBER recessions; OOS stress months counts stress months in the
# original out-of-sample period (contiguous episodes in parentheses);
# pre-1989 episodes repeats the episode check before 1989. The Chicago Fed
# NFCI is revised every week, so it is a robustness check only.

# %%
read("crisis_rule_summary.csv", index_col=0).round(1)

# %% [markdown]
# ### Sensitivity grid (Test 2): change window × percentile

# %%
read("crisis_sensitivity_grid.csv").round(3)

# %% [markdown]
# ### Test 1 without one stress episode at a time

# %%
read("crisis_regime_drop_one_both.csv").set_index(["sample", "episode excluded"]).round(1)

# %% [markdown]
# ### Test 1 with matched information sets (not pre-registered)
#
# The forward-rate-only network combination against PCA(10), equal-weighted
# portfolio, on identical evaluation dates and without re-estimation; every
# split, both samples.

# %%
read("crisis_regime_matched_both.csv").set_index(["sample", "split", "regime"]).round(1)
