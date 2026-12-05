"""
Tests for the credit-stress flag (issue #13).

The first group uses made-up series to check the rule itself: it never looks
ahead, the threshold is the quantile of past changes, and the flag stays
missing until enough history exists.

The second group runs on the real FRED series in ``DATA_DIR/crisis_series.parquet``.
Those tests are skipped until the pipeline has pulled the data (``doit pull:crisis_series``).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from calc_crisis_measure import (MIN_HISTORY_MONTHS,
                                 STRESS_EPISODES,
                                 build_crisis_dataset,
                                 compute_safe_haven_score,
                                 find_flagged_runs,
                                 flag_large_increases,
                                 grid_column_name,
                                 summarize_episodes,
                                 validate_flag)
from settings import config

DATA_DIR = Path(config("DATA_DIR"))


def make_random_walk(n_months=400, seed=0):
    """
    Make a made-up monthly series that wanders like a spread.

    Args:
        n_months (int): Number of months.
        seed (int): Random seed, so the series is the same every run.

    Returns:
        pd.Series: Monthly values dated at month-end from January 1960.
    """
    rng = np.random.default_rng(seed)
    months = pd.date_range("1960-01-31", periods=n_months, freq="ME")
    return pd.Series(2 + np.cumsum(rng.normal(0, 0.2, n_months)), index=months)


########################################################
## The rule itself (made-up data)
########################################################
def test_future_shock_does_not_change_past_flags():
    spread = make_random_walk()
    shock_month = 300
    spread_with_shock = spread.copy()
    spread_with_shock.iloc[shock_month:] += 50.0  # a huge jump from month 300 on

    original = flag_large_increases(spread)
    with_shock = flag_large_increases(spread_with_shock)

    months_before_shock = spread.index[:shock_month]
    pd.testing.assert_series_equal(original["flag"].loc[months_before_shock],
                                   with_shock["flag"].loc[months_before_shock])
    pd.testing.assert_series_equal(original["threshold"].loc[months_before_shock],
                                   with_shock["threshold"].loc[months_before_shock])
    assert bool(with_shock["flag"].iloc[shock_month])  # the jump itself is flagged


def test_threshold_is_quantile_of_changes_up_to_this_month():
    spread = make_random_walk()
    rule = flag_large_increases(spread, change_months=3, threshold_quantile=0.9, min_history_months=120)
    month = 250
    changes_so_far = spread.diff(3).iloc[: month + 1].dropna()
    assert rule["threshold"].iloc[month] == pytest.approx(np.quantile(changes_so_far, 0.9))


def test_flag_is_missing_until_enough_history():
    spread = make_random_walk()
    rule = flag_large_increases(spread, change_months=3, min_history_months=120)
    first_flag_month = rule["flag"].first_valid_index()
    # The first 3 months have no change yet; then 120 changes are needed
    assert spread.index.get_loc(first_flag_month) == 3 + 120 - 1
    assert rule["flag"].loc[first_flag_month:].notna().all()


def test_find_flagged_runs():
    months = pd.date_range("2000-01-31", periods=8, freq="ME")
    flag = pd.Series([False, True, True, False, True, False, True, True], index=months)
    runs = find_flagged_runs(flag)
    assert [(first.month, last.month) for first, last in runs] == [(2, 3), (5, 5), (7, 8)]


def test_safe_haven_score_is_a_backward_looking_correlation():
    vix, yield_10y = make_random_walk(seed=1) * 10, make_random_walk(seed=2)
    score = compute_safe_haven_score(vix, yield_10y, window_months=36)
    assert score.dropna().between(-1, 1).all()
    assert score.first_valid_index() == vix.index[36]  # 36 changes need 37 months

    vix_with_shock = vix.copy()
    vix_with_shock.iloc[300:] *= 3
    score_with_shock = compute_safe_haven_score(vix_with_shock, yield_10y, window_months=36)
    pd.testing.assert_series_equal(score.iloc[:300], score_with_shock.iloc[:300])


########################################################
## The real FRED data
########################################################
@pytest.fixture(scope="module")
def crisis_dataset():
    """
    Build the crisis dataset from the pulled FRED series, or skip if they are not pulled yet.

    Args:
        None

    Returns:
        pd.DataFrame: Output of ``build_crisis_dataset``.
    """
    path = DATA_DIR / "crisis_series.parquet"
    if not path.exists():
        pytest.skip("crisis_series.parquet not pulled yet (doit pull:crisis_series)")
    return build_crisis_dataset(pd.read_parquet(path))


def test_no_gaps_after_the_flag_starts(crisis_dataset):
    flag = crisis_dataset["credit_stress_flag"]
    last_month = crisis_dataset["baa_treasury_spread"].last_valid_index()
    assert flag.loc[flag.first_valid_index() : last_month].notna().all()
    assert flag.first_valid_index() <= pd.Timestamp("1971-01-31")


def test_listed_episodes_are_flagged(crisis_dataset):
    episode_table = summarize_episodes(crisis_dataset["credit_stress_flag"])
    missed = set(episode_table.index[episode_table["flag on during the episode"] == "No"])
    # Known miss, reported in the pitch: the flag stays off in early 2016
    assert missed == {"Early 2016 energy selloff"}
    assert len(episode_table) == len(STRESS_EPISODES)


def test_validation_against_vix_and_recessions(crisis_dataset):
    episode_table = summarize_episodes(crisis_dataset["credit_stress_flag"], crisis_dataset["nber_recession"])
    outside_recessions = set(episode_table.index[episode_table["NBER recession"] == "No"])
    assert {"1998 LTCM / Russia", "2002 corporate scandals", "2011 euro-area crisis",
            "2022 rate shock"} <= outside_recessions

    checks = validate_flag(crisis_dataset, episode_table)
    flagged_vix = next(value for name, value in checks.items() if name.startswith("Average VIX, flagged"))
    other_vix = next(value for name, value in checks.items() if name.startswith("Average VIX, other"))
    assert flagged_vix > other_vix
    assert 0 <= checks["Share of flagged months in NBER recessions"] <= 1
    assert "2022 rate shock" in checks["Listed episodes outside recessions, flag on"]


def test_grid_columns_include_the_main_rule(crisis_dataset):
    for change_months in (1, 3, 6):
        for quantile in (0.85, 0.90, 0.95):
            assert grid_column_name(change_months, quantile) in crisis_dataset.columns
    pd.testing.assert_series_equal(crisis_dataset[grid_column_name(3, 0.90)], crisis_dataset["credit_stress_flag"],
                                   check_names=False)


def test_robustness_series_start_where_expected(crisis_dataset):
    assert crisis_dataset["vix_stress_flag"].first_valid_index() == pd.Timestamp("1990-01-31")
    assert crisis_dataset["safe_haven_score"].dropna().between(-1, 1).all()
    assert crisis_dataset["safe_haven_score"].first_valid_index().year == 1993
    assert crisis_dataset["baa_aaa_stress_flag"].first_valid_index() <= pd.Timestamp("1971-01-31")
    assert MIN_HISTORY_MONTHS >= 120
