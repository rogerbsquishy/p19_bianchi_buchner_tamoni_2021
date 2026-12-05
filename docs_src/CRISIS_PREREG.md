# Pre-registration: Credit-Stress Extension

**Status: approved by the group. Commit this version before running #14 or #15.**
Once committed, changes go in a new commit that says what changed and why, and results
are reported under the committed version.

## 1. The measure (#13)

- **Series:** Moody's Baa corporate yield minus the 10-year Treasury yield, FRED `BAA10YM`
  (monthly average of daily yields, known at the end of month t).
- **Rule:** month t is flagged when the 3-month change in the spread is above the 90th
  percentile of all 3-month changes up to and including month t, once at least 120 changes
  exist (first flag available 1963-06; covers the whole training and evaluation sample). The
  check tables cover 1971-01 to 2025-12, from the start of the regression sample, so they
  report 1971-01 as the first month.
- **Settings:** `CRISIS_CHANGE_MONTHS = 3`, `CRISIS_THRESHOLD_QUANTILE = 0.90`,
  `CRISIS_MIN_HISTORY_MONTHS = 120` in
  `src/settings.py`.
- **Timing:** the flag at origin t is used for the forecast made at t. No flag uses data
  after t (tested in `src/test_crisis_measure.py`).
- **Code and data:** `src/calc_crisis_measure.py`, `_data/crisis_measure.parquet`. #14 and #15
  read this file and never recompute the flag.

**Disclosed before the tests:** the rule was chosen after comparing 14 rules against the
same list of episodes (`_output/crisis_rule_comparison.csv`). To limit what that choice
can do, the main results are reported next to the sensitivity grid (1, 3, 6-month windows ×
85th, 90th, 95th percentiles; `_output/crisis_sensitivity_grid.csv`) and the pre-1989
comparison (`_output/crisis_pre1989_choice.csv`).

**Validation, before the tests** (`_output/crisis_validation.csv`, no forecast results used):
average VIX in flagged and other months and the correlation of the spread with VIX (1990
onward, a sanity check only); the share of flagged months in NBER recessions; and the listed
episodes outside recessions (1987, 1998, 2002, 2011, 2016, 2022) with whether the flag was on.
The episode table (`_output/crisis_episodes.csv`) gives the first flagged month in each
episode. The flag uses a 3-month change, so it turns on after stress has begun: it is
described as "on while stress was underway", not as catching or predicting an episode.

## 2. Robustness Versions

- **Baa–Aaa spread**, same rule (`baa_aaa_stress_flag`): no Treasury yield in it.
- **VIX > 30** (`vix_stress_flag`), FRED `VIXCLS`, from 1990.
- **Safe-haven score** (`safe_haven_score`): 36-month rolling correlation between monthly
  changes in VIX and in the 10-year yield, from 1993. Safe-haven regime: score below 0
  (`SAFE_HAVEN_CUTOFF`).

## 3. Test 1 (#14): Forecast Performance During Credit Stress

- **Models:** R2 equal-weight NN combination and the linear forward-rate benchmark, from the
  cached forecasts. No retraining or retuning after seeing any split.
- **Run only after** the neural-net replication gap is closed or explained (#7).
- **Split:** the flag at the forecast origin t (same convention as Table 6).
- **Statistic:** R²OOS against the historical mean, separately for stress and normal months,
  for each maturity and the equal-weighted portfolio, on identical realized dates for both
  models.
- **Reported with every number:** month counts and number of separate stress runs.
- **Fragility check:** drop one stress run at a time and recompute.
- **Robustness splits (from 1990):** VIX > 30; safe-haven regime.

## 4. Test 2 (#15): Stress-Adjusted Linear Regression

- **Main specification:** `rx(t+12) = α + β'F(t) + γ·Stress(t) + ε`, with F(t) the forward-rate
  factors of the linear benchmark: PCA(10)/CP main, PCA(3) robustness.
- **Estimation:** inside `src/forecast_oos.py`, with the corrigendum's 12-month training gap.
- **Null model:** the same regression without the flag (γ = 0).
- **Beyond recessions:** F(t) + NBER dummy against F(t) + NBER dummy + Stress(t). NBER dates
  are announced later, which favours the recession dummy.
- **Secondary only:** Stress(t) × F(t) interactions with PCA(3).
- **Robustness:** every cell of the sensitivity grid, and the Baa–Aaa flag.

## 5. Inference

- Clark–West test of the adjusted model against the null model, Newey–West standard errors
  with 12 lags for the overlapping 12-month returns.
- Gains against the historical mean are reported separately from gains against the null
  model.
- With about 15 stress runs from 1989 to 2024, results are described as robustness evidence,
  not proof of regime dependence, unless the grid and the drop-one-run check both hold up.
