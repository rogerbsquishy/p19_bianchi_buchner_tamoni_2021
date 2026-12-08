"""Tests for the Bianchi, Buchner, and Tamoni (2021) replication pipeline.

All tests use synthetic data, so they run without network access.
"""

import numpy as np
import pandas as pd
import pytest

from bbt_models import (
    ElasticNetModel,
    GradientBoosting,
    HistoricalMean,
    PCAFwd,
    PCAMacro,
    PLSModel,
    RidgeModel,
    TreeEnsemble,
    cp_factor,
    sklearn_models,
)
from build_bbt_dataset import (
    build_dataset,
    excess_returns,
    forward_rates,
    monthly_yields,
    transform_series,
)
from evaluate_oos import clark_west_pvalue, r2_oos
from forecast_oos import forecast_schedule, run_sklearn_model


def _fake_daily_gsw(start="1970-01-01", end="2020-12-31", seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    level = 5 + np.cumsum(rng.normal(0, 0.02, len(days)))
    cols = {}
    for n in range(1, 31):
        cols["SVENY" + str(n).zfill(2)] = level + 0.1 * np.log(n)
    return pd.DataFrame(cols, index=days)


def _fake_fred_md(start="1959-01-01", end="2020-12-01", seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="MS")
    raw = pd.DataFrame(
        {
            "INDPRO": np.exp(np.cumsum(rng.normal(0.002, 0.01, len(idx)))),
            "UNRATE": 5 + np.cumsum(rng.normal(0, 0.1, len(idx))),
            "HOUST": np.exp(7 + rng.normal(0, 0.1, len(idx))),
            "LATE_SERIES": np.r_[np.full(300, np.nan), np.ones(len(idx) - 300)],
        },
        index=idx,
    )
    info = pd.DataFrame(
        {"tcode": [5, 2, 4, 1], "group": [1.0, 2.0, 3.0, 4.0], "source": "test"},
        index=raw.columns,
    )
    return raw, info


def test_monthly_yields_takes_month_end():
    daily = _fake_daily_gsw("2000-01-01", "2000-03-31")
    y = monthly_yields(daily)
    assert list(y.index.strftime("%Y-%m-%d")) == [
        "2000-01-31",
        "2000-02-29",
        "2000-03-31",
    ]
    assert y.loc["2000-01-31", "y1"] == daily.loc["2000-01-31", "SVENY01"]


def test_forward_rates_flat_curve():
    y = pd.DataFrame({f"y{n}": [4.0] for n in range(1, 11)})
    f = forward_rates(y)
    assert np.allclose(f.to_numpy(), 4.0)


def test_excess_returns_formula():
    idx = pd.date_range("2000-01-31", periods=25, freq="ME")
    rng = np.random.default_rng(0)
    y = pd.DataFrame({f"y{n}": rng.uniform(1, 6, 25) for n in range(1, 11)}, index=idx)
    xr = excess_returns(y, maturities=(5,))
    t = 3
    expected = -4 * y["y4"].iloc[t + 12] + 5 * y["y5"].iloc[t] - y["y1"].iloc[t]
    assert xr["xr5"].iloc[t] == pytest.approx(expected)
    assert xr["xr5"].iloc[-12:].isna().all()


def test_transform_series_codes():
    s = pd.Series([1.0, 2.0, 4.0, 8.0, 16.0])
    assert transform_series(s, 1).equals(s)
    assert np.allclose(transform_series(s, 3).dropna(), [1.0, 2.0, 4.0])
    assert np.allclose(transform_series(s, 6).dropna(), 0.0)
    with pytest.raises(ValueError):
        transform_series(s, 9)


def test_build_dataset_alignment_and_balancing():
    raw, info = _fake_fred_md()
    yields = monthly_yields(_fake_daily_gsw())
    data = build_dataset(yields, raw, info, "1971-08", "2017-12")
    fwd, macro, xr = data["forwards"], data["macro"], data["excess_returns"]
    assert fwd.index[0] == pd.Timestamp("1971-08-31")
    assert fwd.index[-1] == pd.Timestamp("2017-12-31")
    assert fwd.index.equals(macro.index) and fwd.index.equals(xr.index)
    assert list(xr.columns) == ["xr2", "xr3", "xr4", "xr5", "xr7", "xr10"]
    assert fwd.shape[1] == 10
    # The series that starts late is dropped to keep the panel balanced
    assert "LATE_SERIES" not in macro.columns
    assert not macro.isna().any().any()
    assert set(data["macro_groups"]["group"]) == {1, 2, 3}


def test_build_dataset_rejects_end_without_future_returns():
    raw, info = _fake_fred_md()
    with pytest.raises(ValueError, match="Missing yields/returns"):
        build_dataset(
            monthly_yields(_fake_daily_gsw()), raw, info, "1971-08", "2020-12"
        )


def test_forecast_schedule_has_no_lookahead():
    dates = pd.date_range("1980-01-31", periods=200, freq="ME")
    origins, ends, _ = forecast_schedule(dates, "1990-01", horizon=12)
    # Last training row (end - 1) has its 12-month return realized by the origin
    assert np.all((ends - 1) + 12 <= origins)
    assert np.all(origins - (ends - 1) == 12)


def test_r2_oos_and_clark_west():
    rng = np.random.default_rng(0)
    signal = rng.normal(size=600)
    y = signal + rng.normal(scale=0.5, size=600)
    bench = np.zeros_like(y)
    assert r2_oos(y, signal, bench) > 0.5
    assert clark_west_pvalue(y, signal, bench) < 0.01
    assert r2_oos(y, bench, bench) == pytest.approx(0.0)
    noise = rng.normal(size=600)
    assert r2_oos(y, noise, bench) < 0


def _synthetic_predictive_data(T=220, seed=0, n_macro=6):
    rng = np.random.default_rng(seed)
    Xf = rng.normal(size=(T, 10))
    Xm = rng.normal(size=(T, n_macro))
    beta = np.zeros((10, 2))
    beta[0] = [1.0, 2.0]
    Y = Xf @ beta + 0.5 * Xm[:, [0]] + 0.3 * rng.normal(size=(T, 2))
    return Xm, Xf, Y


def test_elastic_net_beats_mean_on_predictable_data():
    Xm, Xf, Y = _synthetic_predictive_data()
    dates = pd.date_range("2000-01-31", periods=len(Y), freq="ME")
    origins, ends, refit = forecast_schedule(dates, "2012-01", horizon=12)
    origins, ends, refit = origins[:24], ends[:24], refit[:24]
    enet = run_sklearn_model(
        ElasticNetModel("macro_fwd"), Xm, Xf, Y, origins, ends, refit, n_jobs=1
    )
    mean = run_sklearn_model(
        HistoricalMean(), Xm, Xf, Y, origins, ends, refit, n_jobs=1
    )
    assert enet.shape == (24, 2)
    for k in range(2):
        assert r2_oos(Y[origins, k], enet[:, k], mean[:, k]) > 0.5


def test_linear_and_tree_models_run():
    Xm, Xf, Y = _synthetic_predictive_data(T=150, n_macro=12)
    for model in (
        PCAFwd(10),
        PCAFwd(3, squared=True),
        PCAMacro("first8"),
        PCAMacro("ln"),
        PLSModel(3, "fwd"),
        PLSModel(8, "macro_cp"),
        RidgeModel("macro_cp"),
        TreeEnsemble("ET", "macro_fwd", n_estimators=20),
        GradientBoosting("fwd", max_rounds=30),
    ):
        pred = model.fit_predict(Xm[:120], Xf[:120], Y[:120], Xm[130], Xf[130])
        assert pred.shape == (2,) and np.all(np.isfinite(pred)), model.name


def test_model_registry_covers_paper_rows():
    from bbt_nn import NN_SPECS
    from paper_tables import TABLE1, TABLE2, all_rows

    names = set(sklearn_models()) | set(NN_SPECS)
    names |= {"NNavgEW_fwd", "NNavgVL_fwd", "NNavgEW_macro", "NNavgVL_macro"}
    for table in (TABLE1, TABLE2):
        for _, model, _, orig, corr in all_rows(table):
            assert model in names, model
            for vals in (orig, corr):
                assert vals is None or len(vals) == 7


def test_pca10_equals_ols_on_forwards():
    from sklearn.linear_model import LinearRegression

    Xm, Xf, Y = _synthetic_predictive_data(T=150)
    pca = PCAFwd(10).fit_predict(Xm[:120], Xf[:120], Y[:120], Xm[130], Xf[130])
    ols = LinearRegression().fit(Xf[:120], Y[:120]).predict(Xf[[130]])[0]
    assert np.allclose(pca, ols)


def test_cp_factor_uses_training_data_only():
    _, Xf, Y = _synthetic_predictive_data(T=150)
    a = cp_factor(Xf[:100], Y[:100], [Xf[100:101]])[0]
    Y2 = Y.copy()
    Y2[100:] += 100.0  # changing future returns must not change the factor
    b = cp_factor(Xf[:100], Y2[:100], [Xf[100:101]])[0]
    assert np.allclose(a, b)


def test_neural_networks_run():
    torch = pytest.importorskip("torch")  # noqa: F841
    from bbt_nn import aggregate_members, run_seed_path

    Xm, Xf, Y = _synthetic_predictive_data(T=120)
    groups = np.array([2, 1, 3, 1, 2, 3])
    order = np.argsort(groups, kind="stable")
    origins = np.array([110, 111, 112])
    ends = origins - 11
    refit = np.array([True, False, False])
    grid = {"dropout": [0.1], "l1l2": [0.001]}
    names = [
        "NN1L3_fwd",
        "NN3L543_fwd",
        "NN3L_macro_direct",
        "NN1L_macro_net",
        "Ensem2L_direct",
        "Ensem1L_net",
    ]
    for name in names:
        out = [
            run_seed_path(
                name,
                seed,
                Xm,
                Xf,
                Y,
                origins,
                ends,
                refit,
                group_order=order,
                group_sizes=[2, 2, 2],
                param_grid=grid,
            )
            for seed in range(2)
        ]
        preds = np.stack([o[0] for o in out])
        losses = np.stack([o[1] for o in out])
        assert preds.shape == (2, 3, 2) and np.all(np.isfinite(preds)), name
        assert aggregate_members(preds, losses, 1).shape == (3, 2)
        grads = out[0][2]
        if name == "Ensem1L_net":
            assert grads.shape == (3, 6, 2) and np.all(grads >= 0)
        else:
            assert grads is None


def test_ensemble_gradients_follow_original_column_order():
    pytest.importorskip("torch")
    from bbt_nn import run_seed_path

    rng = np.random.default_rng(0)
    T = 160
    Xm = rng.normal(size=(T, 4))
    Xf = rng.normal(size=(T, 3))
    # Only macro column 2 (group 1, placed last in the data) drives returns
    Y = np.c_[2.0 * Xm[:, 2], 2.0 * Xm[:, 2]] + 0.05 * rng.normal(size=(T, 2))
    groups = np.array([2, 2, 1, 3])
    order = np.argsort(groups, kind="stable")
    origins = np.array([150])
    _, _, grads = run_seed_path(
        "Ensem1L_net",
        0,
        Xm,
        Xf,
        Y,
        origins,
        origins - 11,
        np.array([True]),
        group_order=order,
        group_sizes=[1, 2, 1],
        param_grid={"dropout": [0.1], "l1l2": [0.001]},
    )
    assert int(np.argmax(grads[0].mean(axis=1))) == 2


def test_forecast_combinations(tmp_path):
    from evaluate_oos import add_combinations

    idx = pd.date_range("2000-01-31", periods=4, freq="ME")
    cols = ["xr2", "xr10"]
    fc = {
        "NN1L3_fwd": pd.DataFrame(1.0, index=idx, columns=cols),
        "NN1L5_fwd": pd.DataFrame(3.0, index=idx, columns=cols),
    }
    for name, loss in (("NN1L3_fwd", 1.0), ("NN1L5_fwd", 3.0)):
        np.savez(
            tmp_path / f"{name}_members.npz",
            origins=np.arange(4),
            agg_val_loss=np.full(4, loss),
        )
    out = add_combinations(fc, forecast_dir=tmp_path)
    assert np.allclose(out["NNavgEW_fwd"], 2.0)
    # inverse-loss weights 1 and 1/3 -> (1 * 1 + 3 / 3) / (4 / 3) = 1.5
    assert np.allclose(out["NNavgVL_fwd"], 1.5)


def test_table_stars_only_for_positive_r2():
    from evaluate_oos import _stars, table_frame
    from paper_tables import TABLE1

    assert _stars(-28.8, 0.01) == ""
    assert _stars(5.0, 0.005) == "^{***}"
    r2 = pd.DataFrame(
        {c: [-5.0] for c in ["xr2", "xr3", "xr4", "xr5", "xr7", "xr10", "EW"]},
        index=["Ridge_fwd"],
    )
    pv = r2 * 0 + 0.001
    frame = table_frame(TABLE1, r2, pv)
    assert frame.filter(like="p_").isna().all().all()


def test_portfolio_weights_and_cer():
    from portfolio import Allocation, dm_hln_pvalue, ewma_cov

    e = np.array([[1.0], [1.0], [1.0]])
    assert np.allclose(ewma_cov(e, t=2, gap=0), [[1.0]])
    assert ewma_cov(e, t=0, gap=1) is None

    rng = np.random.default_rng(0)
    T = 300
    idx = pd.date_range("1980-01-31", periods=T, freq="ME")
    mats = ["xr2", "xr3", "xr4", "xr5", "xr7", "xr10"]
    signal = rng.normal(size=(T, 1)) * np.ones((1, 6))
    realized = pd.DataFrame(
        signal + 0.3 * rng.normal(size=(T, 6)), index=idx, columns=mats
    )
    oos = slice(150, None)
    perfect = realized.copy() * np.nan
    perfect.iloc[oos] = signal[oos]
    bench = realized.copy() * np.nan
    bench.iloc[oos] = 0.0
    alloc = Allocation({"HistoricalMean": bench, "good": perfect}, realized)
    cer, p = alloc.cer("good", "10y")
    assert cer > 0 and p < 0.05
    assert dm_hln_pvalue(-np.ones(50) + 0.01 * rng.normal(size=50)) > 0.95


def test_allocation_diagnostics():
    from portfolio import VARIANTS, Allocation, allocation_diagnostics

    rng = np.random.default_rng(0)
    T = 300
    idx = pd.date_range("1980-01-31", periods=T, freq="ME")
    mats = ["xr2", "xr3", "xr4", "xr5", "xr7", "xr10"]
    # Almost identical returns across maturities: a nearly singular covariance
    common = rng.normal(size=(T, 1)) * np.ones((1, 6))
    realized = pd.DataFrame(common + 0.05 * rng.normal(size=(T, 6)), idx, mats)
    oos = slice(150, None)
    bench = realized * np.nan
    bench.iloc[oos] = 0.5
    # Forecast noise mostly common across maturities, as in the real forecasts
    noisy = realized * np.nan
    n = T - 150
    noisy.iloc[oos] = 0.5 + rng.normal(size=(n, 1)) + 0.05 * rng.normal(size=(n, 6))
    forecasts = {"HistoricalMean": bench, "noisy": noisy}
    alloc = Allocation(forecasts, realized)

    spec = {"Model": (("noisy", None), [0, 0, 0, 0, 1.0, 2.0])}
    diag = allocation_diagnostics(alloc, spec)
    assert list(diag.index) == ["Model, fwd rates", "EH benchmark (historical mean)"]
    row = diag.loc["Model, fwd rates"]
    # Errors almost equal across maturities: near-singular covariance, weights at the bounds
    assert row["weights at bounds, All (%)"] > 50
    assert row["median condition number, All"] > 100
    assert row["adjacent error corr."] > 0.9
    assert row["CER All, paper"] == 1.0
    # The paper-rule variant is the Table 5 CER
    assert row["CER All, paper rule"] == pytest.approx(alloc.cer("noisy", "All")[0])
    assert set(VARIANTS) <= set(diag.columns)
    assert diag.loc["EH benchmark (historical mean)", list(VARIANTS)].isna().all()


def test_forecast_cache_round_trip(tmp_path):
    from forecast_cache import restore, save

    run_dir = tmp_path / "_data" / "oos_forecasts"
    run_dir.mkdir(parents=True)
    root = tmp_path / "cache"
    idx = pd.date_range("2000-01-31", periods=3, freq="ME")
    fc = pd.DataFrame({"xr2": [1.0, 2.0, 3.0]}, index=idx)
    fc.to_parquet(run_dir / "NN1L3_fwd.parquet")
    np.savez(
        run_dir / "NN1L3_fwd_members.npz",
        member_preds=np.zeros((20, 3, 1)),
        agg_val_loss=np.ones(3),
        origins=np.arange(3),
        n_mc=np.array(20),
        n_avg=np.array(5),
    )
    settings = {"BBT_SAMPLE_END": "2017-12"}
    manifest = save(run_dir, {"BBT_NO_LOOKAHEAD": True}, settings=settings, root=root)
    assert manifest["models"]["NN1L3_fwd"] == {"n_mc": 20, "n_avg": 5}
    cached = np.load(root / "oos_forecasts" / "NN1L3_fwd_members.npz")
    assert "member_preds" not in cached.files  # large arrays are not committed

    fresh = tmp_path / "fresh" / "oos_forecasts"
    assert restore("NN1L3_fwd", fresh, settings, root=root, retrain=False)
    restored = pd.read_parquet(fresh / "NN1L3_fwd.parquet")
    pd.testing.assert_frame_equal(restored, fc, check_freq=False)
    assert (fresh / "NN1L3_fwd_members.npz").exists()
    # A different sample, the retrain flag, or a missing model all bypass the cache
    assert not restore(
        "NN1L3_fwd", fresh, {"BBT_SAMPLE_END": "2024-12"}, root=root, retrain=False
    )
    assert not restore("NN1L3_fwd", fresh, settings, root=root, retrain=True)
    assert not restore("Ridge_fwd", fresh, settings, root=root, retrain=False)


def test_realized_returns_round_trip(tmp_path):
    from forecast_cache import load_realized, save_realized

    assert load_realized(tmp_path) is None
    idx = pd.date_range("2000-01-31", periods=3, freq="ME")
    realized = pd.DataFrame({"xr2": [0.1, -0.2, 0.3]}, index=idx)
    save_realized(realized, tmp_path)
    pd.testing.assert_frame_equal(load_realized(tmp_path), realized, check_freq=False)


def test_realized_returns_are_kept_per_sample(tmp_path):
    from forecast_cache import load_realized, save_realized

    idx = pd.date_range("2000-01-31", periods=3, freq="ME")
    paper = pd.DataFrame({"xr2": [0.1, -0.2, 0.3]}, index=idx)
    extended = paper * 2
    save_realized(paper, tmp_path, suffix="")
    save_realized(extended, tmp_path, suffix="_ext")
    pd.testing.assert_frame_equal(load_realized(tmp_path, suffix=""), paper, check_freq=False)
    pd.testing.assert_frame_equal(load_realized(tmp_path, suffix="_ext"), extended, check_freq=False)


def test_lagged_input_network_uses_only_past_forwards():
    """The original Table 1 lagged-input network runs, stays out of the default
    model list, and its forecast at an origin ignores the forward rates at that
    origin (its inputs are lags 1 to 11)."""
    pytest.importorskip("torch")
    from bbt_nn import NN_EXTRA_SPECS, NN_FWD_MODELS, NN_SPECS, run_seed_path

    name = "NN1L7lag_fwd"
    assert name in NN_EXTRA_SPECS and name not in NN_SPECS
    assert name not in NN_FWD_MODELS  # not in the forecast combinations
    assert NN_EXTRA_SPECS[name].lags == tuple(range(1, 12))

    Xm, Xf, Y = _synthetic_predictive_data(T=120)
    origins = np.array([110, 111])
    ends = origins - 11
    refit = np.array([True, False])
    grid = {"dropout": [0.1], "l1l2": [0.001]}
    preds, losses, grads = run_seed_path(
        name, 0, Xm, Xf, Y, origins, ends, refit, param_grid=grid
    )
    assert preds.shape == (2, Y.shape[1]) and np.all(np.isfinite(preds))
    assert np.all(np.isfinite(losses)) and grads is None

    Xf_changed = Xf.copy()
    Xf_changed[origins] += 5.0  # change only the forward rates at the origins
    preds_changed, _, _ = run_seed_path(
        name, 0, Xm, Xf_changed, Y, origins, ends, refit, param_grid=grid
    )
    np.testing.assert_allclose(preds_changed[0], preds[0])
