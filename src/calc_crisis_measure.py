"""
Build the credit-stress flag, our crisis measure for the extension (issue #13).

How the flag works:

1. Take the Baa-Treasury spread (FRED ``BAA10YM``), in percentage points.
2. Compute its change over the last ``CHANGE_MONTHS`` months (3 by default).
3. Compare that change with every earlier change up to and including this
   month, and find the ``THRESHOLD_QUANTILE`` quantile (90% by default).
4. Flag the month when its change is above that quantile.

The threshold only uses data up to month t, so the flag never looks ahead.
``BAA10YM`` is a monthly average of daily yields, known at the end of month t
(the forecast origin), so the flag at t can be used for a forecast made at t.
No flag is given until ``MIN_HISTORY_MONTHS`` changes exist.

Robustness versions saved with it:

- Baa-Aaa flag: the same rule on the Baa-Aaa spread, which has no Treasury
  yield in it. The Baa-Treasury spread contains the 10-year yield, which is
  part of what the models forecast.
- VIX flag: months with VIX above ``VIX_STRESS_LEVEL`` (from 1990).
- Safe-haven score: the pitch's rolling correlation between monthly changes in
  VIX and in the 10-year yield (from 1993). Months with a score below
  ``SAFE_HAVEN_CUTOFF`` are in the safe-haven regime: Treasury yields fall
  when stock-market volatility rises.

None of the checks below use forecast results.

Dataset: ``DATA_DIR/crisis_measure.parquet``, one row per month. #14 and #15
must read this file rather than recompute the flag.

Outputs (``OUTPUT_DIR``):

- ``crisis_episodes.csv/.tex``: the stress episodes listed in advance and the
  first flagged month in each. The flag uses a change over several months, so
  it turns on after stress has begun: "flagged" means the flag was on while
  stress was underway, not that it predicted the event.
- ``crisis_rule_comparison.csv/.tex``: the proposed rule next to the other
  rules we considered. We chose the proposed rule after comparing these on the
  same episodes, so this table flatters it.
- ``crisis_sensitivity_grid.csv/.tex``: the proposed rule with 1, 3 and
  6-month changes and the 85%, 90% and 95% quantiles.
- ``crisis_validation.csv/.tex``: VIX and recession checks for the proposed
  flag: average VIX in flagged and other months, the correlation of the spread
  with VIX, the share of flagged months in NBER recessions, and the listed
  episodes the flag catches outside recessions.
- ``crisis_rule_summary.csv/.tex``: the report's appendix table, the rule
  comparison's main columns with the pre-1989 check next to each rule.
- ``crisis_pre1989_choice.csv/.tex``: every rule scored only on the years
  before the out-of-sample period, so the choice of rule does not rest on the
  period the tests use.
- ``crisis_measure.png``: the spread with flagged months and NBER recessions
  shaded, the change against its threshold, and the VIX splits.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from settings import config

DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))

# Rule settings (see src/settings.py)
CHANGE_MONTHS = config("CRISIS_CHANGE_MONTHS", cast=int)
THRESHOLD_QUANTILE = config("CRISIS_THRESHOLD_QUANTILE", cast=float)
MIN_HISTORY_MONTHS = config("CRISIS_MIN_HISTORY_MONTHS", cast=int)
VIX_STRESS_LEVEL = config("CRISIS_VIX_LEVEL", cast=float)
SAFE_HAVEN_WINDOW_MONTHS = config("SAFE_HAVEN_WINDOW_MONTHS", cast=int)
SAFE_HAVEN_CUTOFF = config("SAFE_HAVEN_CUTOFF", cast=float)

# Sample dates
OOS_START = config("BBT_OOS_START")  # first out-of-sample forecast origin
PAPER_SAMPLE_END = config("BBT_SAMPLE_END")  # last origin in the paper
EXTENDED_SAMPLE_END = "2024-12"  # last origin with realized returns (#12)
COMPARISON_START, COMPARISON_END = "1971-01", "2025-12"  # period for the tables

# Stress episodes listed in the pitch before any rule was run:
# name -> (first month, last month) of the window in which the flag should be on.
# Recession windows follow NBER dates; market events cover the event month and the months right after it.
STRESS_EPISODES = {"1974-75 oil-shock recession": ("1973-11", "1975-03"),
                   "1980 and 1981-82 Volcker recessions": ("1980-01", "1982-11"),
                   "October 1987 crash": ("1987-10", "1987-12"),
                   "1990-91 recession": ("1990-07", "1991-03"),
                   "1998 LTCM / Russia": ("1998-08", "1998-12"),
                   "2001 recession and 9/11": ("2001-03", "2001-11"),
                   "2002 corporate scandals": ("2002-06", "2002-10"),
                   "2007-09 financial crisis": ("2007-08", "2009-06"),
                   "2011 euro-area crisis": ("2011-07", "2011-12"),
                   "Early 2016 energy selloff": ("2015-12", "2016-02"),
                   "March 2020 COVID": ("2020-02", "2020-04"),
                   "2022 rate shock": ("2022-01", "2022-10")}

EPISODES_BEFORE_OOS = {name: window for name, window in STRESS_EPISODES.items() if window[0] < OOS_START}

# Notes printed under each LaTeX table, so the caveats travel with the numbers
SELECTION_NOTE = ("The proposed rule was chosen after comparing these rules on the same list of episodes, "
                  "so this table flatters it.")
# crisis_episodes and crisis_validation appear in the report, which writes their notes in its own style
TABLE_NOTES = {"crisis_rule_comparison": (SELECTION_NOTE + " The Chicago Fed NFCI is re-estimated every week, "
                                          "so its past values change; it is kept as a robustness check only. "
                                          f"Months from {COMPARISON_START} to {COMPARISON_END}."),
               "crisis_sensitivity_grid": (SELECTION_NOTE + " The main results are reported next to every cell "
                                           "of this grid."),
               "crisis_pre1989_choice": (f"Every rule scored only on the years before {OOS_START[:4]}, so the "
                                         "choice of rule does not rest on the period the tests use.")}


########################################################
## Helpers
########################################################
def month_end(year_month):
    """
    Turn a "YYYY-MM" string into the last day of that month.

    Args:
        year_month (str): A month, e.g. "1989-01".

    Returns:
        pd.Timestamp: The month's last day, e.g. 1989-01-31.
    """
    return pd.Period(year_month, "M").to_timestamp(how="end").normalize()


def months_between(start, end):
    """
    Count whole months from ``start`` to ``end``.

    Args:
        start (pd.Timestamp): Earlier date.
        end (pd.Timestamp): Later date.

    Returns:
        int: Number of months, e.g. 2 from January to March.
    """
    return (end.year - start.year) * 12 + end.month - start.month


def make_flag(condition, has_data):
    """
    Turn a True/False condition into a flag that is missing where data is missing.

    A plain comparison returns False when an input is NaN, which would read as
    "no stress". The flag is set to missing (NA) instead.

    Args:
        condition (pd.Series): True where the month meets the rule.
        has_data (pd.Series): True where all inputs to the rule exist.

    Returns:
        pd.Series: Nullable boolean flag: True, False, or NA.
    """
    return condition.astype("boolean").where(has_data.astype(bool), pd.NA)


def find_flagged_runs(flag):
    """
    Find each stretch of consecutive flagged months.

    Args:
        flag (pd.Series): Monthly flag (True, False or NA). NA counts as False.

    Returns:
        list of (pd.Timestamp, pd.Timestamp): First and last month of each run.

    >>> months = pd.date_range("2000", periods=6, freq="ME")
    >>> flag = pd.Series([True, True, False, True, False, False], index=months)
    >>> [(first.month, last.month) for first, last in find_flagged_runs(flag)]
    [(1, 2), (4, 4)]
    """
    is_flagged = flag.fillna(False).astype(bool)
    run_starts = is_flagged & ~is_flagged.shift(fill_value=False)
    run_ends = is_flagged & ~is_flagged.shift(-1, fill_value=False)
    return list(zip(is_flagged.index[run_starts.to_numpy()], is_flagged.index[run_ends.to_numpy()]))


def months_in_window(series, first_month, last_month):
    """
    Select the months of a series between two "YYYY-MM" months, inclusive.

    Args:
        series (pd.Series): Monthly series dated at month-end.
        first_month (str): First month, "YYYY-MM".
        last_month (str): Last month, "YYYY-MM".

    Returns:
        pd.Series: The selected months.
    """
    return series.loc[month_end(first_month) : month_end(last_month)]


########################################################
## Flag rules
########################################################
def flag_large_increases(series, change_months=CHANGE_MONTHS, threshold_quantile=THRESHOLD_QUANTILE,
                         min_history_months=MIN_HISTORY_MONTHS):
    """
    Flag months when a series rose more than usual: the main crisis rule.

    The threshold in month t is a quantile of every change up to and including
    month t, so it never uses future data.

    Args:
        series (pd.Series): Monthly series, e.g. the Baa-Treasury spread.
        change_months (int): Number of months the change is measured over.
        threshold_quantile (float): Quantile of past changes a change must beat.
        min_history_months (int): Changes needed before the first flag.

    Returns:
        pd.DataFrame: Columns ``change``, ``threshold`` and ``flag`` (True,
            False, or NA before enough history exists).

    >>> spread = pd.Series([0.0, 0, 0, 0, 0, 5], index=pd.date_range("2000", periods=6, freq="ME"))
    >>> rule = flag_large_increases(spread, change_months=1, threshold_quantile=0.5, min_history_months=3)
    >>> rule["flag"].tolist()
    [<NA>, <NA>, <NA>, False, False, True]
    """
    change = series.diff(change_months)
    threshold = change.expanding(min_periods=min_history_months).quantile(threshold_quantile)
    flag = make_flag(change > threshold, threshold.notna() & change.notna())
    return pd.DataFrame({"change": change, "threshold": threshold, "flag": flag})


def flag_high_levels(series, threshold_quantile, min_history_months=MIN_HISTORY_MONTHS):
    """
    Flag months when a series' level is above a quantile of its past levels.

    Args:
        series (pd.Series): Monthly series.
        threshold_quantile (float): Quantile of past levels to beat.
        min_history_months (int): Months needed before the first flag.

    Returns:
        pd.Series: Nullable boolean flag.
    """
    threshold = series.expanding(min_periods=min_history_months).quantile(threshold_quantile)
    return make_flag(series > threshold, threshold.notna() & series.notna())


def flag_high_zscores(series, zscore_cutoff, window_months=60):
    """
    Flag months when a series is far above its recent average.

    Args:
        series (pd.Series): Monthly series.
        zscore_cutoff (float): Standard deviations above the trailing mean.
        window_months (int): Length of the trailing window.

    Returns:
        pd.Series: Nullable boolean flag.
    """
    trailing = series.rolling(window_months)
    zscore = (series - trailing.mean()) / trailing.std()
    return make_flag(zscore > zscore_cutoff, zscore.notna())


def flag_above_level(series, level):
    """
    Flag months when a series is above a fixed level, e.g. VIX above 30.

    Args:
        series (pd.Series): Monthly series.
        level (float): Fixed level to beat.

    Returns:
        pd.Series: Nullable boolean flag, NA where the series is missing.
    """
    return make_flag(series > level, series.notna())


def compute_safe_haven_score(vix, yield_10y, window_months=SAFE_HAVEN_WINDOW_MONTHS):
    """
    Rolling correlation between monthly changes in VIX and the 10-year yield.

    A negative score means Treasury yields fall (bond prices rise) when
    stock-market volatility rises: Treasuries act as a safe haven.

    Args:
        vix (pd.Series): Monthly VIX.
        yield_10y (pd.Series): Monthly 10-year Treasury yield.
        window_months (int): Number of monthly changes in each correlation.

    Returns:
        pd.Series: Score between -1 and 1, NA until a full window exists.
    """
    vix_change, yield_change = vix.diff(), yield_10y.diff()
    return vix_change.rolling(window_months, min_periods=window_months).corr(yield_change)


########################################################
## Dataset
########################################################
def build_crisis_dataset(crisis_series):
    """
    Build the monthly crisis dataset used by #14 and #15.

    Args:
        crisis_series (pd.DataFrame): Output of ``pull_crisis_series.load_crisis_series``.

    Returns:
        pd.DataFrame: One row per month from the spread's first month, with:

            - ``baa_treasury_spread``, ``baa_treasury_change``,
              ``baa_treasury_threshold``: the spread, its change and the
              threshold the change must beat.
            - ``credit_stress_flag``: the main crisis measure.
            - ``baa_aaa_spread``, ``baa_aaa_change``, ``baa_aaa_threshold``,
              ``baa_aaa_stress_flag``: the same for the Baa-Aaa spread.
            - ``vix``, ``vix_stress_flag``: VIX and VIX above the stress level.
            - ``safe_haven_score``, ``safe_haven_regime``: the rolling
              correlation and whether it is below the cutoff.
            - ``nber_recession``: 1 in NBER recession months.
            - ``credit_stress_flag_<m>m_q<qq>``: the main rule for every cell
              of the sensitivity grid (``grid_column_name``), for the
              robustness runs of #15.
            - ``available_at``: when the row is known (end of the month).
    """
    baa_treasury = crisis_series["BAA10YM"]
    baa_aaa = crisis_series["BAA"] - crisis_series["AAA"]
    vix = crisis_series["VIXCLS"]

    main_rule = flag_large_increases(baa_treasury)
    baa_aaa_rule = flag_large_increases(baa_aaa)
    safe_haven_score = compute_safe_haven_score(vix, crisis_series["GS10"])

    dataset = pd.DataFrame({"baa_treasury_spread": baa_treasury,
                            "baa_treasury_change": main_rule["change"],
                            "baa_treasury_threshold": main_rule["threshold"],
                            "credit_stress_flag": main_rule["flag"],
                            "baa_aaa_spread": baa_aaa,
                            "baa_aaa_change": baa_aaa_rule["change"],
                            "baa_aaa_threshold": baa_aaa_rule["threshold"],
                            "baa_aaa_stress_flag": baa_aaa_rule["flag"],
                            "vix": vix,
                            "vix_stress_flag": flag_above_level(vix, VIX_STRESS_LEVEL),
                            "safe_haven_score": safe_haven_score,
                            "safe_haven_regime": make_flag(safe_haven_score < SAFE_HAVEN_CUTOFF,
                                                           safe_haven_score.notna()),
                            "nber_recession": crisis_series["USREC"]})
    for (change_months, quantile), flag in sensitivity_grid_rules(crisis_series).items():
        dataset[grid_column_name(change_months, quantile)] = flag
    dataset["available_at"] = dataset.index
    first_month = dataset["baa_treasury_spread"].first_valid_index()
    return dataset.loc[first_month:]


########################################################
## Rules to compare
########################################################
def candidate_rules(crisis_series):
    """
    Every rule we considered when choosing the measure. All use only past data.

    Args:
        crisis_series (pd.DataFrame): Output of ``load_crisis_series``.

    Returns:
        dict of str -> pd.Series: Rule name -> monthly flag. The proposed
            rule comes first.
    """
    spread = crisis_series["BAA10YM"]
    baa_aaa = crisis_series["BAA"] - crisis_series["AAA"]
    vix = crisis_series["VIXCLS"]
    nfci = crisis_series["NFCI"]
    proposed = flag_large_increases(spread)["flag"]
    change_label = f"{CHANGE_MONTHS}-month change > {THRESHOLD_QUANTILE:.0%} quantile"
    return {f"Spread {change_label} (proposed)": proposed,
            "Spread level > 80% quantile": flag_high_levels(spread, 0.80),
            "Spread level > 90% quantile": flag_high_levels(spread, 0.90),
            "Spread level > 95% quantile": flag_high_levels(spread, 0.95),
            "Spread 6-month change > 90% quantile": flag_large_increases(spread, change_months=6,
                                                                         threshold_quantile=0.90)["flag"],
            "Spread z-score vs. trailing 5 years > 1.5": flag_high_zscores(spread, 1.5),
            "Spread z-score vs. trailing 5 years > 1.0": flag_high_zscores(spread, 1.0),
            "Proposed rule or spread level > 95% quantile": proposed | flag_high_levels(spread, 0.95),
            "Chicago Fed NFCI > 0 (revised index)": flag_above_level(nfci, 0.0),
            "Chicago Fed NFCI > 90% quantile (revised index)": flag_high_levels(nfci, 0.90),
            f"Baa-Aaa {change_label}": flag_large_increases(baa_aaa)["flag"],
            f"VIX > {VIX_STRESS_LEVEL:g} (from 1990)": flag_above_level(vix, VIX_STRESS_LEVEL),
            "VIX > 25 (from 1990)": flag_above_level(vix, 25.0),
            "VIX level > 90% quantile (from 1990)": flag_high_levels(vix, 0.90)}


def grid_column_name(change_months, quantile):
    """
    Name of the crisis-dataset column holding one cell of the sensitivity grid.

    Args:
        change_months (int): Months in the spread change.
        quantile (float): Threshold quantile.

    Returns:
        str: Column name.

    >>> grid_column_name(3, 0.90)
    'credit_stress_flag_3m_q90'
    """
    return f"credit_stress_flag_{change_months}m_q{round(quantile * 100)}"


def sensitivity_grid_rules(crisis_series, change_months_options=(1, 3, 6), quantile_options=(0.85, 0.90, 0.95)):
    """
    The proposed rule for every combination of change length and quantile.

    Args:
        crisis_series (pd.DataFrame): Output of ``load_crisis_series``.
        change_months_options (tuple of int): Change lengths to try.
        quantile_options (tuple of float): Quantiles to try.

    Returns:
        dict of (int, float) -> pd.Series: (change months, quantile) -> flag.
    """
    spread = crisis_series["BAA10YM"]
    return {(change_months, quantile): flag_large_increases(spread, change_months=change_months,
                                                            threshold_quantile=quantile)["flag"]
            for change_months in change_months_options for quantile in quantile_options}


########################################################
## Checks (no forecast results used)
########################################################
def summarize_episodes(flag, recession=None, episodes=STRESS_EPISODES):
    """
    For each listed episode, say whether and when the flag turned on.

    Args:
        flag (pd.Series): Monthly flag.
        recession (pd.Series or None): Monthly NBER indicator (1 in recession).
            If given, a column says whether the episode overlaps a recession.
        episodes (dict): Episode name -> (first month, last month).

    Returns:
        pd.DataFrame: One row per episode: its window, whether it overlaps an
            NBER recession (if ``recession`` is given), whether the flag was on
            ("Yes", "No", or "no data"), the first flagged month, and how many
            months after the window's start it came.
    """
    rows = []
    for name, (first_month, last_month) in episodes.items():
        window = months_in_window(flag, first_month, last_month)
        flagged_months = window.index[window.fillna(False).astype(bool).to_numpy()]
        if window.isna().all():
            flag_on, first_flag, lag_months = "no data", None, None
        elif len(flagged_months) == 0:
            flag_on, first_flag, lag_months = "No", None, None
        else:
            first_flag = flagged_months[0]
            flag_on = "Yes"
            lag_months = months_between(month_end(first_month), first_flag)
        row = {"episode": name, "window": f"{first_month} to {last_month}"}
        if recession is not None:
            in_recession = months_in_window(recession, first_month, last_month).fillna(0).astype(bool)
            row["NBER recession"] = "Yes" if in_recession.any() else "No"
        rows.append({**row,
                     "flag on during the episode": flag_on,
                     "first flagged month": f"{first_flag:%Y-%m}" if first_flag is not None else "",
                     "months after window start": lag_months})
    return pd.DataFrame(rows).set_index("episode")


def count_oos_flags(flag, last_origin):
    """
    Count flagged months and separate runs in the out-of-sample period.

    Args:
        flag (pd.Series): Monthly flag.
        last_origin (str): Last forecast origin, "YYYY-MM".

    Returns:
        tuple of (int, int): Flagged months and number of runs.
    """
    oos_flag = months_in_window(flag, OOS_START, last_origin).fillna(False).astype(bool)
    return int(oos_flag.sum()), len(find_flagged_runs(oos_flag))


def summarize_rule(flag, crisis_series, episodes=STRESS_EPISODES):
    """
    Summarize one rule: how often it flags, overlap with recessions and VIX,
    and which listed episodes it misses.

    Args:
        flag (pd.Series): Monthly flag from one rule.
        crisis_series (pd.DataFrame): Output of ``load_crisis_series``.
        episodes (dict): Episode name -> (first month, last month).

    Returns:
        dict: One row of the comparison table. An episode before the rule's
            data starts is counted as "without data", not as missed.
    """
    in_period = months_in_window(flag, COMPARISON_START, COMPARISON_END)
    is_flagged = in_period.dropna().astype(bool)  # months where the rule has data
    in_recession = crisis_series["USREC"].reindex(is_flagged.index)
    vix = crisis_series["VIXCLS"].reindex(is_flagged.index)
    has_vix = vix.notna()

    paper_months, paper_runs = count_oos_flags(flag, PAPER_SAMPLE_END)
    extended_months, extended_runs = count_oos_flags(flag, EXTENDED_SAMPLE_END)

    episode_windows = {name: months_in_window(flag, first, last) for name, (first, last) in episodes.items()}
    episodes_with_data = [name for name, w in episode_windows.items() if w.notna().any()]
    missed = [name for name in episodes_with_data if not episode_windows[name].fillna(False).astype(bool).any()]

    paper_years = f"{OOS_START[:4]}-{PAPER_SAMPLE_END[:4]}"
    extended_years = f"{OOS_START[:4]}-{EXTENDED_SAMPLE_END[:4]}"
    return {"first month": f"{is_flagged.index[0]:%Y-%m}" if len(is_flagged) else "",
            "share of months flagged": is_flagged.mean(),
            f"OOS months flagged {paper_years}": paper_months,
            f"OOS runs {paper_years}": paper_runs,
            f"OOS months flagged {extended_years}": extended_months,
            f"OOS runs {extended_years}": extended_runs,
            "share of NBER months flagged": is_flagged[in_recession == 1].mean(),
            "share of flags in recessions": in_recession[is_flagged].mean(),
            "VIX in flagged months": vix[is_flagged & has_vix].mean(),
            "VIX in other months": vix[~is_flagged & has_vix].mean(),
            "episodes with data": len(episodes_with_data),
            "episodes missed": len(missed),
            "missed": "; ".join(missed)}


def summarize_rule_before_oos(flag, episodes=EPISODES_BEFORE_OOS):
    """
    Score a rule only on the years before the out-of-sample period.

    Choosing a rule on these years means the choice does not rest on the
    period the tests use.

    Args:
        flag (pd.Series): Monthly flag from one rule.
        episodes (dict): Episodes before the out-of-sample period.

    Returns:
        dict: Episodes flagged, share of months flagged, and share of flagged
            months that fall outside every listed episode.
    """
    last_pre_oos_month = month_end(OOS_START) - pd.offsets.MonthEnd(1)
    pre_oos = flag.loc[month_end(COMPARISON_START) : last_pre_oos_month]
    is_flagged = pre_oos.dropna().astype(bool)

    inside_an_episode = pd.Series(False, index=is_flagged.index)
    for first_month, last_month in episodes.values():
        inside_an_episode.loc[month_end(first_month) : month_end(last_month)] = True
    episodes_flagged = sum(months_in_window(is_flagged, first, last).any() for first, last in episodes.values())

    share_flagged = is_flagged.mean() if len(is_flagged) else np.nan
    share_outside = (~inside_an_episode[is_flagged]).mean() if is_flagged.any() else np.nan

    oos_year = OOS_START[:4]
    return {f"pre-{oos_year} episodes flagged (of {len(episodes)})": int(episodes_flagged),
            f"share of pre-{oos_year} months flagged": share_flagged,
            "share of flags outside listed episodes": share_outside}


def validate_flag(dataset, episode_table):
    """
    Check the proposed flag against VIX and NBER recessions.

    This is a sanity check, not proof that the flag measures stress: the flag
    and VIX both rise in market selloffs. No forecast results are used.

    Args:
        dataset (pd.DataFrame): Output of ``build_crisis_dataset``.
        episode_table (pd.DataFrame): Output of ``summarize_episodes`` with
            the ``NBER recession`` column.

    Returns:
        pd.Series: One value per check, indexed by the check's name.
    """
    in_period = dataset.loc[month_end(COMPARISON_START) : month_end(COMPARISON_END)]
    is_flagged = in_period["credit_stress_flag"].dropna().astype(bool)
    with_vix = in_period.loc[is_flagged.index].dropna(subset=["vix"])
    flagged_with_vix = is_flagged.loc[with_vix.index]
    in_recession = in_period["nber_recession"].loc[is_flagged.index] == 1

    vix_years = f"{with_vix.index[0]:%Y}-{with_vix.index[-1]:%Y}"
    outside_recession = episode_table["NBER recession"] == "No"
    flag_on = episode_table["flag on during the episode"]
    caught_outside = episode_table.index[outside_recession & (flag_on == "Yes")]
    missed_outside = episode_table.index[outside_recession & (flag_on == "No")]
    checks = {f"Average VIX, flagged months ({vix_years})": with_vix["vix"][flagged_with_vix].mean(),
              f"Average VIX, other months ({vix_years})": with_vix["vix"][~flagged_with_vix].mean(),
              f"Correlation of spread and VIX levels ({vix_years})":
                  with_vix["baa_treasury_spread"].corr(with_vix["vix"]),
              f"Correlation of monthly changes in spread and VIX ({vix_years})":
                  with_vix["baa_treasury_spread"].diff().corr(with_vix["vix"].diff()),
              "Share of flagged months in NBER recessions": in_recession[is_flagged].mean(),
              "Share of NBER recession months flagged": is_flagged[in_recession].mean(),
              "Listed episodes outside recessions, flag on": "; ".join(caught_outside),
              "Listed episodes outside recessions, flag off": "; ".join(missed_outside)}
    return pd.Series(checks, name="value", dtype=object).rename_axis("check")


########################################################
## Figure and output
########################################################
def plot_crisis_measure(dataset, path):
    """
    Plot the spread and the flag, the change against its threshold, and the VIX splits.

    Each panel's title sits above its legend, and both sit above the plot area, so no legend covers the data.
    The figure has no overall title: like the replication figures, it is titled by its caption in the report.

    Args:
        dataset (pd.DataFrame): Output of ``build_crisis_dataset``.
        path (Path): Where to save the PNG.

    Returns:
        None
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dataset = dataset.loc[month_end(COMPARISON_START) :]
    stress = dataset["credit_stress_flag"].fillna(False).astype(bool)
    recession = dataset["nber_recession"].fillna(0).astype(bool)
    oos_start = month_end(OOS_START)
    BPS_PER_PP = 100  # spreads are stored in percentage points; the figure shows basis points
    percentile = f"{THRESHOLD_QUANTILE * 100:.0f}th"  # e.g. "90th"

    def shade_runs(ax, flag, color, label):
        """
        Shade each run of flagged months; label only the first so the legend has one entry.
        """
        for i, (first, last) in enumerate(find_flagged_runs(flag)):
            ax.axvspan(first - pd.offsets.MonthEnd(1), last, color=color, alpha=0.25, lw=0,
                       label=label if i == 0 else None)

    def label_panel(ax, title, handles=None, labels=None):
        """
        Put the panel title above the plot on the left, with the legend in its own row just below the title.
        """
        ax.set_title(title, loc="left", fontsize=11, pad=24)
        handles, labels = (handles, labels) if handles else ax.get_legend_handles_labels()
        legend = ax.legend(handles, labels, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(handles),
                           frameon=False, fontsize=9.5, handlelength=2, columnspacing=1.5, borderaxespad=0.3)
        for handle in legend.legend_handles:  # thicker lines so legend entries are easy to tell apart
            if hasattr(handle, "set_linewidth"):
                handle.set_linewidth(2)

    fig, (ax_spread, ax_change, ax_vix) = plt.subplots(3, 1, figsize=(11, 10.5), sharex=True,
                                                       gridspec_kw={"height_ratios": [3, 2, 2]})
    fig.subplots_adjust(left=0.08, right=0.89, top=0.93, bottom=0.05, hspace=0.36)

    # Panel A: the spread, with recessions and flagged months shaded
    shade_runs(ax_spread, recession, "grey", "NBER recession")
    shade_runs(ax_spread, stress, "tab:red", "Stress months")
    ax_spread.plot(dataset.index, dataset["baa_treasury_spread"] * BPS_PER_PP, color="black", lw=1,
                   label="Baa–Treasury spread")
    ax_spread.set_ylabel("Credit spread (bp)")
    handles, labels = ax_spread.get_legend_handles_labels()
    order = [labels.index(name) for name in ("Baa–Treasury spread", "Stress months", "NBER recession")]
    label_panel(ax_spread, "(a)",
                [handles[i] for i in order], [labels[i] for i in order])

    # Panel B: the change and the threshold it must beat
    ax_change.plot(dataset.index, dataset["baa_treasury_change"] * BPS_PER_PP, color="black", lw=0.8,
                   label=f"{CHANGE_MONTHS}-month spread change")
    ax_change.plot(dataset.index, dataset["baa_treasury_threshold"] * BPS_PER_PP, color="tab:red", lw=1.2,
                   label=f"Historical {percentile} percentile")
    ax_change.axhline(0, color="grey", lw=0.5)
    ax_change.set_ylabel("Spread change (bp)")
    label_panel(ax_change, "(b)")

    # Panel C: VIX and the safe-haven score (robustness splits for Test 1)
    vix = dataset["vix"].dropna()
    ax_vix.plot(vix.index, vix, color="black", lw=0.8, label="VIX")
    ax_vix.axhline(VIX_STRESS_LEVEL, color="tab:red", lw=1, ls="--",
                   label=f"High-volatility threshold (VIX = {VIX_STRESS_LEVEL:g})")
    ax_vix.set_ylabel("Implied equity volatility (VIX)")
    ax_score = ax_vix.twinx()
    ax_score.plot(dataset.index, dataset["safe_haven_score"], color="tab:blue", lw=1,
                  label="Safe-haven score (right axis)")
    ax_score.axhline(SAFE_HAVEN_CUTOFF, color="tab:blue", lw=0.5, ls=":")
    ax_score.set_ylim(-1, 1)
    ax_score.set_ylabel(f"Safe-haven score\n(VIX-10Y yield {SAFE_HAVEN_WINDOW_MONTHS}-month correlation)",
                        color="tab:blue")
    ax_score.tick_params(axis="y", colors="tab:blue")
    vix_handles, vix_labels = ax_vix.get_legend_handles_labels()
    score_handles, score_labels = ax_score.get_legend_handles_labels()
    label_panel(ax_vix, "(c)",
                vix_handles + score_handles, vix_labels + score_labels)

    # Out-of-sample start: a line through every panel, labelled once at the top of panel A
    for ax in (ax_spread, ax_change, ax_vix):
        ax.axvline(oos_start, color="tab:blue", lw=1)
    ax_spread.annotate(f"Out-of-sample\nstarts {OOS_START[:4]}", xy=(oos_start, 1), xycoords=("data", "axes fraction"),
                       xytext=(6, -6), textcoords="offset points", va="top", fontsize=9.5, color="tab:blue",
                       bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "none", "alpha": 0.9})
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.05)  # no white band between figure and caption
    plt.close(fig)


# The report's conventions, applied to table text in LaTeX only (the CSV files keep their labels):
# en dashes in year ranges and between spread legs, and "stress months" / "indicator" for the flag.
LATEX_REPLACEMENTS = [(r"(?<!\d)(\d{4})-(\d{4}|1[3-9]|[2-9]\d)(?!\d)", r"\1--\2"),  # 1990-2025, 1974-75; not 1973-11
                      (r"\bBaa-(Aaa|Treasury)\b", r"Baa--\1"),
                      ("–", "--"),
                      (r"\bflag on during the episode\b", "indicator on during the episode"),
                      (r"\bfirst flagged month\b", "first stress month"),
                      (r"\bflagged months\b", "stress months"),
                      (r"\bother months\b", "normal months"),
                      (r"\brecession months flagged\b", "recession months classified as stress"),
                      (r"\bflag (on|off)\b", r"indicator \1"),
                      (r"\bBaa--Aaa flag\b", "Baa--Aaa indicator"),
                      (r"\(proposed\)", "(baseline)"),
                      (r"^Proposed rule\b", "Baseline rule")]


def latex_text(text):
    """
    Apply the report's conventions to one table label or cell (dashes and terminology); other values pass through.

    Args:
        text (object): Label or cell value.

    Returns:
        object: The text with ``LATEX_REPLACEMENTS`` applied, or the value unchanged if it is not a string.

    >>> latex_text("1974-75 oil-shock recession"), latex_text("1973-11 to 1975-03")
    ('1974--75 oil-shock recession', '1973-11 to 1975-03')
    >>> latex_text("Average VIX, flagged months (1990-2025)"), latex_text("PCA(10) + Baa-Aaa flag vs. PCA(10)")
    ('Average VIX, stress months (1990--2025)', 'PCA(10) + Baa--Aaa indicator vs. PCA(10)')
    """
    if not isinstance(text, str):
        return text
    for pattern, replacement in LATEX_REPLACEMENTS:
        text = re.sub(pattern, replacement, text)
    return text


def latex_frame(table):
    """
    Lay a table out as the report's other tables are: one header row, capitalized headers.

    Named index levels become ordinary columns, and a repeated label in the first of several levels is
    shown once per group.

    Args:
        table (pd.DataFrame or pd.Series): Table as saved to CSV.

    Returns:
        tuple of (pd.DataFrame, bool): The table to write, and whether its index should still be written.

    >>> table = pd.DataFrame({"p": [0.8, 0.5, 0.3]},
    ...                      index=pd.MultiIndex.from_tuples([("Main", "a"), ("Main", "b"), ("Grid", "c")],
    ...                                                      names=["group", "comparison"]))
    >>> frame, keep_index = latex_frame(table)
    >>> list(frame.columns), list(frame["Group"]), keep_index
    (['Group', 'Comparison', 'P'], ['Main', '', 'Grid'], False)
    """
    frame = table.to_frame() if isinstance(table, pd.Series) else table
    named = [level for level in frame.index.names if level]
    if named:
        frame = frame.reset_index()
        if len(named) > 1:
            first = frame[named[0]]
            frame[named[0]] = first.where(first.ne(first.shift()), "")
    frame = frame.rename(columns=latex_text, index=latex_text)  # before capitalizing, so the patterns match
    frame = frame.apply(lambda column: column.map(latex_text))  # numbers pass through unchanged
    frame = frame.rename(columns=lambda c: c[:1].upper() + c[1:] if isinstance(c, str) else c)
    return frame, not named


# Short labels for the report's rule table (LaTeX only; the CSV keeps the full names). The spread rules use the
# Baa-Treasury spread, and the report's note says so, along with the "(revised index)" and "(from 1990)" caveats.
RULE_SUMMARY_LATEX_LABELS = {
    "Spread 3-month change > 90% quantile (proposed)": "3-month change > 90th pct. (baseline)",
    "Spread level > 80% quantile": "Level > 80th pct.",
    "Spread level > 90% quantile": "Level > 90th pct.",
    "Spread level > 95% quantile": "Level > 95th pct.",
    "Spread 6-month change > 90% quantile": "6-month change > 90th pct.",
    "Spread z-score vs. trailing 5 years > 1.5": "5-year z-score > 1.5",
    "Spread z-score vs. trailing 5 years > 1.0": "5-year z-score > 1.0",
    "Proposed rule or spread level > 95% quantile": "Baseline or level > 95th pct.",
    "Chicago Fed NFCI > 0 (revised index)": "NFCI > 0",
    "Chicago Fed NFCI > 90% quantile (revised index)": "NFCI > 90th pct.",
    "Baa-Aaa 3-month change > 90% quantile": "Baa-Aaa 3-month change > 90th pct.",
    "VIX > 30 (from 1990)": "VIX > 30",
    "VIX > 25 (from 1990)": "VIX > 25",
    "VIX level > 90% quantile (from 1990)": "VIX > 90th pct.",
    # columns
    "stress months (%)": "stress (%)",
    "recession overlap (%)": "recession (%)",
    "OOS stress months": "OOS months",
    "historical episodes": "episodes",
    "pre-1989 episodes": "pre-1989",
}


def rule_summary(comparison_table, pre_oos_table):
    """
    Shorten the rule comparison to the columns the report shows, with the pre-1989 check next to each rule.

    Args:
        comparison_table (pd.DataFrame): One row per candidate rule, as ``main`` builds it from ``summarize_rule``.
        pre_oos_table (pd.DataFrame): One row per rule, as ``main`` builds it from ``summarize_rule_before_oos``.

    Returns:
        pd.DataFrame: One row per candidate rule, in the order of ``comparison_table``.
    """
    rules = comparison_table
    oos_months = rules.filter(like="OOS months flagged").iloc[:, 0]  # the paper sample's out-of-sample period
    oos_runs = rules.filter(like="OOS runs").iloc[:, 0]
    pre_caught, pre_share = pre_oos_table.iloc[:, 0], pre_oos_table.iloc[:, 1]
    n_pre = pre_oos_table.columns[0].split("of ")[-1].rstrip(")")  # "pre-1989 episodes flagged (of 3)" -> "3"
    summary = pd.DataFrame(
        {"stress months (%)": 100 * rules["share of months flagged"].astype(float),
         "recession overlap (%)": 100 * rules["share of flags in recessions"].astype(float),
         "VIX": rules["VIX in flagged months"].astype(float),
         "OOS stress months": [f"{int(m)} ({int(r)})" for m, r in zip(oos_months, oos_runs)],
         "historical episodes": [f"{int(n) - int(missed)} of {int(n)}"
                                 for n, missed in zip(rules["episodes with data"], rules["episodes missed"])],
         "pre-1989 episodes": ["n/a" if pd.isna(pre_share[rule]) else f"{int(pre_caught[rule])} of {n_pre}"
                               for rule in rules.index]},
        index=rules.index)
    return summary


def save_table(table, name, float_format="%.2f", column_format=None, latex_labels=None):
    """
    Save a table as CSV and LaTeX in ``OUTPUT_DIR``, with its note (if any) under the LaTeX table.

    The LaTeX is a ``threeparttable``, so the note wraps at the table's width and
    the report can scale table and note together. Labels are escaped for LaTeX.

    Args:
        table (pd.DataFrame or pd.Series): Table to save.
        name (str): File name without extension; also the key in ``TABLE_NOTES``.
        float_format (str): Number format for the LaTeX file.
        column_format (str or None): LaTeX column spec, e.g. to wrap a long text column.
        latex_labels (dict or None): Shorter row and column labels for the LaTeX file only.

    Returns:
        None
    """
    table.to_csv(OUTPUT_DIR / f"{name}.csv")
    if latex_labels:
        table = table.rename(index=latex_labels, columns=latex_labels)
    frame, keep_index = latex_frame(table)
    latex = frame.to_latex(index=keep_index, float_format=float_format, na_rep="", escape=True,
                           column_format=column_format)
    if name in TABLE_NOTES:
        note = TABLE_NOTES[name]
        notes = f"\\begin{{tablenotes}}\\footnotesize\n\\item \\textit{{Note:}} {note}\n\\end{{tablenotes}}\n"
        latex = f"\\begin{{threeparttable}}\n{latex}{notes}\\end{{threeparttable}}\n"
    (OUTPUT_DIR / f"{name}.tex").write_text(latex)


def main():
    """
    Build the crisis dataset, the five check tables and the figure, and print the tables.

    Args:
        None

    Returns:
        None
    """
    from pull_crisis_series import load_crisis_series

    crisis_series = load_crisis_series()
    dataset = build_crisis_dataset(crisis_series)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(DATA_DIR / "crisis_measure.parquet")

    # 1. Does the flag turn on during the listed episodes?
    episode_table = summarize_episodes(dataset["credit_stress_flag"], dataset["nber_recession"])
    save_table(episode_table, "crisis_episodes", float_format="%.0f")

    # 2. Does it line up with VIX, and does it catch stress outside recessions?
    validation = validate_flag(dataset, episode_table)
    save_table(validation, "crisis_validation", column_format="p{0.5\\textwidth}p{0.4\\textwidth}")

    # 3. How does it compare with the other rules we considered?
    rules = candidate_rules(crisis_series)
    comparison_table = pd.DataFrame({name: summarize_rule(flag, crisis_series) for name, flag in rules.items()}).T
    comparison_table.index.name = "rule"
    save_table(comparison_table, "crisis_rule_comparison")

    # 4. How much do the results move with the change length and quantile?
    grid = sensitivity_grid_rules(crisis_series)
    grid_table = pd.DataFrame({key: summarize_rule(flag, crisis_series) for key, flag in grid.items()}).T
    grid_table.index.names = ["change months", "quantile"]
    save_table(grid_table, "crisis_sensitivity_grid")

    # 5. Which rule wins using only the years before the out-of-sample period?
    pre_oos_scores = {name: summarize_rule_before_oos(flag) for name, flag in rules.items()}
    for (change_months, quantile), flag in grid.items():
        name = f"Spread {change_months}-month change > {quantile:.0%} quantile"
        pre_oos_scores.setdefault(name, summarize_rule_before_oos(flag))
    pre_oos_table = pd.DataFrame(pre_oos_scores).T
    episodes_flagged_col, _, outside_col = pre_oos_table.columns
    pre_oos_table = pre_oos_table.sort_values([episodes_flagged_col, outside_col], ascending=[False, True])
    pre_oos_table.index.name = "rule"
    save_table(pre_oos_table, "crisis_pre1989_choice")

    # 6. The report's summary of the candidate rules: steps 3 and 5 side by side
    save_table(rule_summary(comparison_table, pre_oos_table), "crisis_rule_summary", float_format="%.1f",
               latex_labels=RULE_SUMMARY_LATEX_LABELS)

    plot_crisis_measure(dataset, OUTPUT_DIR / "crisis_measure.png")

    with pd.option_context("display.width", 200, "display.max_colwidth", 60, "display.precision", 2):
        print(episode_table.to_string())
        print(validation.to_string())
        print(comparison_table.drop(columns="missed").to_string())
        print(grid_table.drop(columns="missed").to_string())
        print(pre_oos_table.to_string())


if __name__ == "__main__":
    main()
