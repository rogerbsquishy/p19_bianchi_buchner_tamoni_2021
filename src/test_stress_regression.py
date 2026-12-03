"""
Tests for Crisis Test 2 (issue #15).

The first group uses made-up data to check the model and its timing: a flag
value after the origin never changes a forecast, the flag's coefficient is
estimated, and the model without a flag matches the existing PCA benchmark.

The last test checks that the saved forecasts from the real run line up with
the null models; it is skipped until ``doit stress_forecasts`` has run.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bbt_models import PCAFwd, PCAFwdWithDummies, stress_models
from calc_stress_regression import COMPARISONS, compare_models, flag_coefficients, score_comparisons
from evaluate_oos import build_common_sample, clark_west_pvalue, r2_oos
from forecast_oos import forecast_schedule, regime_dummies, run_sklearn_model
from settings import config

DATA_DIR = Path(config("DATA_DIR"))


def make_data(n_months=240, n_forwards=10, seed=0):
    """
    Make made-up forward rates, a stress dummy and returns that rise with the dummy.

    Args:
        n_months (int): Number of months.
        n_forwards (int): Number of forward rates.
        seed (int): Random seed, so the data is the same every run.

    Returns:
        tuple: Month-end dates, forward rates (T x n_forwards), dummy (T x 1),
            and returns (T x 2) equal to the first forward rate plus 2 x dummy plus noise.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("1990-01-31", periods=n_months, freq="ME")
    forwards = rng.normal(size=(n_months, n_forwards))
    dummy = (rng.random((n_months, 1)) < 0.15).astype(float)
    noise = rng.normal(0, 0.1, (n_months, 2))
    returns = forwards[:, [0, 0]] + 2.0 * dummy + noise
    return dates, forwards, dummy, returns


########################################################
## The model and its timing (made-up data)
########################################################
def test_future_flag_values_never_change_a_forecast():
    dates, forwards, dummy, returns = make_data()
    origins, train_ends, refit = forecast_schedule(dates, "1999-01", horizon=12, no_lookahead=True)
    model = PCAFwdWithDummies(10, ["stress"], "test")

    cutoff = 30  # origins up to this position are made before the change below
    dummy_changed = dummy.copy()
    dummy_changed[origins[cutoff] + 1:] = 1 - dummy_changed[origins[cutoff] + 1:]

    original = run_sklearn_model(model, dummy, forwards, returns, origins, train_ends, refit, n_jobs=1)
    changed = run_sklearn_model(model, dummy_changed, forwards, returns, origins, train_ends, refit, n_jobs=1)
    np.testing.assert_allclose(original[: cutoff + 1], changed[: cutoff + 1])
    assert not np.allclose(original[cutoff + 1:], changed[cutoff + 1:])


def test_flag_coefficient_is_estimated():
    dates, forwards, dummy, returns = make_data()
    model = PCAFwdWithDummies(10, ["stress"], "test")
    flagged = model.fit_predict(dummy[:200], forwards[:200], returns[:200], np.array([1.0]), forwards[200])
    not_flagged = model.fit_predict(dummy[:200], forwards[:200], returns[:200], np.array([0.0]), forwards[200])
    np.testing.assert_allclose(flagged - not_flagged, [2.0, 2.0], atol=0.05)


def test_dummy_coefficient_recovers_the_effect():
    dates, forwards, dummy, returns = make_data()
    model = PCAFwdWithDummies(10, ["stress"], "test")
    coef = model.dummy_coefficients(dummy[:200], forwards[:200], returns[:200])
    assert coef.shape == (1, 2)  # one dummy, two maturities
    np.testing.assert_allclose(coef, [[2.0, 2.0]], atol=0.05)


def test_flag_coefficients_use_only_the_training_window():
    dates, forwards, dummy, returns = make_data()
    origins, train_ends, _ = forecast_schedule(dates, "1999-01", horizon=12, no_lookahead=True)
    nber_and_stress = np.c_[np.zeros_like(dummy), dummy]  # the flag is the last column, as in the NBER models
    model = PCAFwdWithDummies(10, ["nber_recession", "stress"], "test")

    cutoff = 30
    changed = nber_and_stress.copy()
    changed[origins[cutoff] + 1:, 1] = 1 - changed[origins[cutoff] + 1:, 1]
    original = flag_coefficients(model, nber_and_stress, forwards, returns, train_ends)
    after_change = flag_coefficients(model, changed, forwards, returns, train_ends)
    assert original.shape == (len(origins), 2)
    np.testing.assert_allclose(original[: cutoff + 1], after_change[: cutoff + 1])
    np.testing.assert_allclose(original, 2.0, atol=0.1)  # the flag's column, not the NBER one


def test_zero_dummy_matches_the_pca_benchmark():
    dates, forwards, dummy, returns = make_data()
    zeros = np.zeros_like(dummy)
    with_dummy = PCAFwdWithDummies(3, ["stress"], "test").fit_predict(zeros[:200], forwards[:200], returns[:200],
                                                                      zeros[200], forwards[200])
    benchmark = PCAFwd(3).fit_predict(None, forwards[:200], returns[:200], None, forwards[200])
    np.testing.assert_allclose(with_dummy, benchmark)


def test_interaction_model_needs_one_dummy():
    with pytest.raises(ValueError):
        PCAFwdWithDummies(3, ["nber_recession", "credit_stress_flag"], "test", interact=True)
    dates, forwards, dummy, returns = make_data()
    forecast = PCAFwdWithDummies(3, ["stress"], "test", interact=True).fit_predict(
        dummy[:200], forwards[:200], returns[:200], dummy[200], forwards[200])
    assert forecast.shape == (2,)


def test_regime_dummies_align_and_refuse_missing_months(tmp_path):
    dates = pd.date_range("2000-01-31", periods=4, freq="ME")
    crisis = pd.DataFrame({"credit_stress_flag": pd.array([True, False, True, False], dtype="boolean"),
                           "nber_recession": [0.0, 0.0, 1.0, 1.0]}, index=dates.as_unit("us"))
    crisis.to_parquet(tmp_path / "crisis_measure.parquet")
    dummies = regime_dummies(["nber_recession", "credit_stress_flag"], dates, data_dir=tmp_path)
    np.testing.assert_array_equal(dummies, [[0, 1], [0, 0], [1, 1], [1, 0]])

    crisis.iloc[1, 0] = pd.NA
    crisis.to_parquet(tmp_path / "crisis_measure.parquet")
    with pytest.raises(ValueError, match="missing"):
        regime_dummies(["credit_stress_flag"], dates, data_dir=tmp_path)


def test_every_comparison_uses_registered_models():
    registered = set(stress_models()) | {"PCA10_fwd", "PCA3_fwd"}
    for adjusted, null in COMPARISONS.values():
        assert {adjusted, null} <= registered


########################################################
## Scoring (made-up forecasts)
########################################################
def test_scores_match_direct_calculation():
    rng = np.random.default_rng(1)
    origins = pd.date_range("1989-01-31", periods=120, freq="ME")
    columns = ["xr2", "xr10"]
    realized = pd.DataFrame(rng.normal(size=(120, 2)), index=origins, columns=columns)
    forecasts = {"HistoricalMean": realized * 0 + 0.1,
                 "null": realized * 0.3 + rng.normal(0, 0.5, (120, 2)),
                 "adjusted": realized * 0.5 + rng.normal(0, 0.5, (120, 2))}
    sample = build_common_sample(forecasts, realized, models={"null": "null", "adjusted": "adjusted"})
    scores = compare_models(sample, "adjusted", "null", "EW")
    y, f, b = sample["realized"]["EW"], sample["adjusted"]["EW"], sample["null"]["EW"]
    assert scores["R2 vs. null"] == pytest.approx(100 * r2_oos(y, f, b))
    assert scores["Clark-West p"] == pytest.approx(clark_west_pvalue(y, f, b))

    table = score_comparisons(sample, comparisons={("Main", "test"): ("adjusted", "null")})
    assert list(table.index.get_level_values("column")) == ["xr2", "xr10", "EW"]
    assert (table["months"] == 120).all()


########################################################
## The real forecasts (alignment only)
########################################################
def test_saved_forecasts_share_the_null_models_origins():
    forecast_dir = DATA_DIR / "oos_forecasts"
    names = list(stress_models()) + ["PCA10_fwd", "PCA3_fwd"]
    if not all((forecast_dir / f"{name}.parquet").exists() for name in names):
        pytest.skip("stress forecasts not built yet (doit stress_forecasts)")
    origins = {name: pd.read_parquet(forecast_dir / f"{name}.parquet").dropna(how="all").index for name in names}
    reference = origins["PCA10_fwd"]
    assert all(index.equals(reference) for index in origins.values())
