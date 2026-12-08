"""The corrigendum timing rule holds everywhere it is used (issue #5).

``forecast_schedule()`` in ``forecast_oos.py`` is the one place the rule is
written down: the training window at origin ``t`` ends 12 months earlier, so
every training and validation target is realized by ``t``. These tests check
that each user of the schedule respects it:

- every model family (benchmark, linear, trees, and the stress-adjusted
  regressions of the extension) gives the same forecast at ``t`` whatever the
  returns that are not yet realized at ``t``;
- the portfolio's covariance estimate at ``t`` uses only realized errors;
- every committed forecast set, including the extended sample's, was made on
  the schedule's origins with the timing its manifest records.

The network path takes its windows from the same ``train_ends`` (see
``forecast_oos.main()``); ``test_neural_networks_run`` in
``test_bbt_replication.py`` covers it on made-up data.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bbt_models import (
    ElasticNetModel,
    HistoricalMean,
    PCAFwd,
    PCAFwdWithDummies,
    TreeEnsemble,
)
from forecast_oos import forecast_schedule, run_sklearn_model
from portfolio import ewma_cov
from settings import config

CACHE_ROOT = Path(config("MANUAL_DATA_DIR")) / "forecasts"
HORIZON = 12


def _data(T=200, seed=0):
    rng = np.random.default_rng(seed)
    Xf = rng.normal(size=(T, 10))
    Xm = rng.normal(size=(T, 6))
    dummy = (rng.random((T, 1)) < 0.2).astype(float)
    Y = Xf[:, [0, 1]] + 0.5 * Xm[:, [0]] + dummy + 0.3 * rng.normal(size=(T, 2))
    dates = pd.date_range("1980-01-31", periods=T, freq="ME")
    return dates, Xm, Xf, dummy, Y


MODELS = {
    "historical mean": (HistoricalMean(), "macro"),
    "PCA(10)": (PCAFwd(10), "macro"),
    "elastic net": (ElasticNetModel("macro_fwd"), "macro"),
    "extreme trees": (TreeEnsemble("ET", "macro_fwd", n_estimators=10), "macro"),
    "PCA(10) + stress flag": (PCAFwdWithDummies(10, ["stress"], "test"), "dummy"),
}


@pytest.mark.parametrize("name", MODELS)
def test_unrealized_returns_never_change_a_forecast(name):
    model, first_input = MODELS[name]
    dates, Xm, Xf, dummy, Y = _data()
    origins, ends, refit = forecast_schedule(
        dates, "1990-01", horizon=HORIZON, no_lookahead=True
    )
    origins, ends, refit = origins[:40], ends[:40], refit[:40]
    X1 = dummy if first_input == "dummy" else Xm

    cut = 20  # rows from origins[cut] - 11 on are not yet realized at origins[cut]
    changed = Y.copy()
    changed[origins[cut] - (HORIZON - 1) :] += 5.0

    before = run_sklearn_model(model, X1, Xf, Y, origins, ends, refit, n_jobs=1)
    after = run_sklearn_model(model, X1, Xf, changed, origins, ends, refit, n_jobs=1)
    np.testing.assert_allclose(before[: cut + 1], after[: cut + 1])
    # ... and the change does reach the later forecasts once it is realized
    assert not np.allclose(before[cut + HORIZON :], after[cut + HORIZON :])


def test_portfolio_covariance_uses_only_realized_errors():
    rng = np.random.default_rng(1)
    errors = rng.normal(size=(100, 3))
    t = 60
    changed = errors.copy()
    changed[t - HORIZON + 1 :] *= 10  # errors whose returns are realized after t
    np.testing.assert_allclose(
        ewma_cov(errors, t, gap=HORIZON), ewma_cov(changed, t, gap=HORIZON)
    )
    assert not np.allclose(
        ewma_cov(errors, t + HORIZON, gap=HORIZON),
        ewma_cov(changed, t + HORIZON, gap=HORIZON),
    )


FORECAST_SETS = sorted(p.name for p in CACHE_ROOT.iterdir() if (p / "manifest.json").exists())


def test_every_sample_has_a_corrected_timing_forecast_set():
    runs = {
        name: json.loads((CACHE_ROOT / name / "manifest.json").read_text())
        for name in FORECAST_SETS
    }
    corrected = {
        r["settings"]["BBT_SAMPLE_END"] for r in runs.values() if r["run"]["BBT_NO_LOOKAHEAD"]
    }
    ends = {r["settings"]["BBT_SAMPLE_END"] for r in runs.values()}
    assert corrected == ends  # the paper sample and the extension both


@pytest.mark.parametrize("name", FORECAST_SETS)
def test_committed_forecasts_are_on_the_schedule(name):
    manifest = json.loads((CACHE_ROOT / name / "manifest.json").read_text())
    settings = manifest["settings"]
    for path in sorted((CACHE_ROOT / name).glob("*.parquet")):
        forecasts = pd.read_parquet(path)
        dates = pd.DatetimeIndex(forecasts.index)
        assert f"{dates[-1]:%Y-%m}" == settings["BBT_SAMPLE_END"], path.name
        origins, _, _ = forecast_schedule(
            dates,
            settings["BBT_OOS_START"],
            no_lookahead=manifest["run"]["BBT_NO_LOOKAHEAD"],
        )
        made = dates[forecasts.notna().all(axis=1).to_numpy()]
        assert made.equals(dates[origins]), path.name
