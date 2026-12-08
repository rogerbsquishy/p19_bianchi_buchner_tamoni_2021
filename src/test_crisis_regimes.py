"""
Tests for Crisis Test 1 (issue #14).

The first group uses made-up forecasts to check the alignment and the
arithmetic: each forecast takes the flag at its origin, both models are scored
on the same dates, and the regime R2OOS matches a direct calculation.

The last test runs on the real cached forecasts and the crisis dataset, but
only checks dates and month counts, never R2OOS, so it reveals no results
before the pre-registered run (#7 must be closed first).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from calc_crisis_regimes import (BENCHMARK,
                                 MAIN_SPLIT,
                                 MODELS,
                                 label_origins,
                                 plot_regime_r2,
                                 r2_by_regime,
                                 r2_dropping_each_run)
from evaluate_oos import build_common_sample, r2_oos
from settings import config

DATA_DIR = Path(config("DATA_DIR"))
MATURITIES = ["xr2", "xr3", "xr4", "xr5", "xr7", "xr10"]
NN_LABEL, LINEAR_LABEL = MODELS


def make_forecasts(n_months=60, seed=0):
    """
    Make made-up realized returns and forecasts for the two models and the benchmark.

    Args:
        n_months (int): Number of forecast origins.
        seed (int): Random seed, so the data is the same every run.

    Returns:
        tuple of (dict of pd.DataFrame, pd.DataFrame): Forecasts by cached
            model name, and realized returns, all dated at month-end from 2000.
    """
    rng = np.random.default_rng(seed)
    origins = pd.date_range("2000-01-31", periods=n_months, freq="ME")

    def frame(scale):
        return pd.DataFrame(rng.normal(0, scale, (n_months, len(MATURITIES))), index=origins, columns=MATURITIES)

    realized = frame(1.0)
    forecasts = {BENCHMARK: frame(0.1),
                 MODELS[NN_LABEL]: realized * 0.5 + frame(0.5),
                 MODELS[LINEAR_LABEL]: realized * 0.2 + frame(0.5)}
    return forecasts, realized


def make_flag(origins, flagged_positions):
    """
    Make a flag that is True at the given positions and False elsewhere.

    Args:
        origins (pd.DatetimeIndex): Months of the flag.
        flagged_positions (list of int): Positions to flag.

    Returns:
        pd.Series: Nullable boolean flag.
    """
    flag = pd.Series(False, index=origins, dtype="boolean")
    flag.iloc[flagged_positions] = True
    return flag


########################################################
## Alignment and arithmetic (made-up data)
########################################################
def test_forecast_takes_the_flag_at_its_origin():
    forecasts, realized = make_forecasts()
    origins = realized.index
    flag = make_flag(origins, [10])
    labels = label_origins(origins, flag)
    # Only the forecast made in the flagged month is labeled stress, not the one whose return ends then
    assert labels[labels].index.tolist() == [origins[10]]


def test_label_origins_matches_dates_across_time_units():
    origins = pd.date_range("2000-01-31", periods=5, freq="ME")
    flag = pd.Series([True, False, True, False, True], index=origins.as_unit("us"), dtype="boolean")
    assert label_origins(origins, flag).tolist() == [True, False, True, False, True]


def test_both_models_use_identical_dates():
    forecasts, realized = make_forecasts()
    forecasts[MODELS[NN_LABEL]].iloc[5, 2] = np.nan  # one missing maturity
    realized.iloc[-3:] = np.nan  # returns not yet realized at the end
    sample = build_common_sample(forecasts, realized, MODELS)
    indexes = [frame.index for frame in sample.values()]
    assert all(index.equals(indexes[0]) for index in indexes)
    assert realized.index[5] not in indexes[0]
    assert len(indexes[0]) == len(realized) - 1 - 3
    assert list(sample["realized"].columns) == MATURITIES + ["EW"]


def test_regime_r2_matches_direct_calculation():
    forecasts, realized = make_forecasts()
    sample = build_common_sample(forecasts, realized, MODELS)
    origins = sample["realized"].index
    flagged_positions = [3, 4, 5, 20, 40, 41]
    labels = label_origins(origins, make_flag(origins, flagged_positions))
    table = r2_by_regime(sample, labels)

    stress_months = origins[flagged_positions]
    expected = 100 * r2_oos(sample["realized"].loc[stress_months, "EW"],
                            sample[NN_LABEL].loc[stress_months, "EW"],
                            sample["benchmark"].loc[stress_months, "EW"])
    assert table.loc[("Stress", NN_LABEL), "EW"] == pytest.approx(expected)
    assert table.loc[("Stress", NN_LABEL), "months"] == 6
    assert table.loc[("Stress", NN_LABEL), "stress runs"] == 3
    assert table.loc[("Normal", LINEAR_LABEL), "months"] == len(origins) - 6


def test_months_without_flag_data_are_left_out():
    forecasts, realized = make_forecasts()
    sample = build_common_sample(forecasts, realized, MODELS)
    origins = sample["realized"].index
    flag = make_flag(origins, [30, 31])
    flag.iloc[:12] = pd.NA  # e.g. VIX before 1990
    table = r2_by_regime(sample, label_origins(origins, flag))
    months = table.xs(NN_LABEL, level="model")["months"]
    assert months["Stress"] + months["Normal"] == months["All labeled months"] == len(origins) - 12


def test_dropping_each_run_removes_only_that_run():
    forecasts, realized = make_forecasts()
    sample = build_common_sample(forecasts, realized, MODELS)
    origins = sample["realized"].index
    labels = label_origins(origins, make_flag(origins, [3, 4, 5, 20, 40, 41]))
    table = r2_dropping_each_run(sample, labels)
    assert len(table) == 1 + 3
    assert table["stress months left"].tolist() == [6, 3, 5, 4]
    gap = table[NN_LABEL] - table[LINEAR_LABEL]
    np.testing.assert_allclose(table[f"{NN_LABEL} minus {LINEAR_LABEL}"], gap)


def test_figure_draws_on_made_up_results(tmp_path):
    forecasts, realized = make_forecasts()
    sample = build_common_sample(forecasts, realized, MODELS)
    origins = sample["realized"].index
    tables = {split: r2_by_regime(sample, label_origins(origins, make_flag(origins, positions)))
              for split, positions in {"Split A": [3, 4, 20], "Split B": [10, 11]}.items()}
    path = tmp_path / "regimes.png"
    table = pd.concat(tables, names=["split"])
    plot_regime_r2({"Sample one": table, "Sample two": table}, path)
    assert path.stat().st_size > 0


########################################################
## The real cached forecasts (dates and counts only)
########################################################
def test_real_sample_lines_up_with_the_flag():
    crisis_path = DATA_DIR / "crisis_measure.parquet"
    forecast_dir = DATA_DIR / "oos_forecasts"
    if not crisis_path.exists() or not (forecast_dir / f"{BENCHMARK}.parquet").exists():
        pytest.skip("crisis_measure.parquet or the restored forecasts are missing (run doit first)")
    from build_bbt_dataset import load_dataset
    from evaluate_oos import add_combinations, load_forecasts

    sample = build_common_sample(add_combinations(load_forecasts()), load_dataset()["excess_returns"], MODELS)
    origins = sample["realized"].index
    assert (origins[0], origins[-1]) == (pd.Timestamp("1989-01-31"), pd.Timestamp("2017-12-31"))
    assert len(origins) == 348

    labels = label_origins(origins, pd.read_parquet(crisis_path)[MAIN_SPLIT])
    assert labels.notna().all()
    # The same counts as the #13 comparison table for 1989-2017
    assert int(labels.sum()) == 32


def test_real_extended_sample_lines_up_with_the_flag():
    crisis_path = DATA_DIR / "crisis_measure.parquet"
    forecast_dir = DATA_DIR / "oos_forecasts_ext"
    returns_path = DATA_DIR / "bbt_excess_returns_ext.parquet"
    if not crisis_path.exists() or not returns_path.exists() or not (forecast_dir / f"{BENCHMARK}.parquet").exists():
        pytest.skip("the extended dataset or its restored forecasts are missing (run doit first)")
    from evaluate_oos import add_combinations, load_forecasts

    forecasts = add_combinations(load_forecasts(forecast_dir), forecast_dir)
    if not all(name in forecasts for name in MODELS.values()):
        pytest.skip("not every network of the extended sample is restored (run doit first)")
    sample = build_common_sample(forecasts, pd.read_parquet(returns_path), MODELS)
    origins = sample["realized"].index
    assert (origins[0], origins[-1]) == (pd.Timestamp("1989-01-31"), pd.Timestamp("2024-12-31"))
    assert len(origins) == 432

    labels = label_origins(origins, pd.read_parquet(crisis_path)[MAIN_SPLIT])
    assert labels.notna().all()
    # The same flagged months as Test 2 on the extended sample (#15)
    assert int(labels.sum()) == 38
