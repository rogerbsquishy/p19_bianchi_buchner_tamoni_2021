"""Replication tests: our out-of-sample R2 against the published tables.

Each test recomputes one row of Table 1/R1 or 2/R2 from the committed
forecasts in ``data_manual/forecasts/`` and the realized excess returns, and
checks it against the published row:

- default timing (training window ends 12 months before the origin) against
  the corrigendum's Tables R1 and R2;
- look-ahead timing against the original paper's Tables 1 and 2.

Tolerance
---------
A row passes if the mean absolute difference between our R2OOS and the
published R2OOS over the six maturities (the EW column is reported but not
used, as in ``reconciliation.py``) is at most
``TOLERANCE_PP`` percentage points. The value is a team decision recorded
here; change it only with a commit that says why, not to make a row pass.
It reflects that out-of-sample R2 relative to the historical mean moves by
several points with small changes in the data (our macro panel has 110
series instead of 128) and, for the networks, between training runs.

Rows we know miss are marked ``xfail`` with the reason (see "Known gaps" in
the README), so the test suite documents them instead of hiding them. When a
fix brings one inside the tolerance, pytest reports it as XPASS: remove it
from ``KNOWN_MISSES``.

The realized returns come from ``DATA_DIR/bbt_excess_returns.parquet`` when
the pipeline has built it, and otherwise are rebuilt from the Liu-Wu yields
(downloaded if needed), so the tests also run in CI.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from paper_tables import COLS, REPLICATION_TOLERANCE_PP, TABLE1, TABLE2, all_rows
from settings import config

DATA_DIR = Path(config("DATA_DIR"))
CACHE_ROOT = Path(config("MANUAL_DATA_DIR")) / "forecasts"
TOLERANCE_PP = REPLICATION_TOLERANCE_PP
MATS = COLS[:-1]

# Timing -> (forecast cache folder, which published numbers to compare with)
TIMINGS = {
    "corrigendum": "oos_forecasts",
    "original": "oos_forecasts_lookahead",
}

_NN_DEFAULT = "networks are ~10 pp below R1/R2 under the corrigendum timing"
_NN_SMALL = "network ensemble size in the cache is nMC=20 (paper: 100)"
_TREES_LA = "tree ensembles are 10-20 pp below Tables 1/2 under look-ahead timing"
_MACRO = "macro panel rebuilt from FRED: 110 series in 7 groups (paper: 128 in 8)"
_RIDGE = "no ridge penalty grid matches both papers"
_GBT = "R1 reports about -65% for yields-only gradient boosting; ours is near -5%"
_PLS8 = "PLS-8 under look-ahead timing misses Table 2 by ~39 pp"
_PLS5 = "PLS-5 on forward rates misses R1 by ~7 pp"
_LN = "Ludvigson-Ng factors are rebuilt from our 110-series macro panel"

_NN_FWD = [
    "NN1L3_fwd", "NN1L5_fwd", "NN1L7_fwd", "NN2L3_fwd", "NN2L5_fwd", "NN2L7_fwd",
    "NN3L3_fwd", "NN3L5_fwd", "NN3L7_fwd", "NN3L543_fwd", "NNavgEW_fwd", "NNavgVL_fwd",
]  # fmt: skip
_NN_MACRO = [
    "NN1L_macro_direct", "NN2L_macro_direct", "NN3L_macro_direct", "NN1L_macro_net",
    "NN2L_macro_net", "NN3L_macro_net", "Ensem1L_direct", "Ensem1L_net", "Ensem2L_net",
    "NNavgEW_macro", "NNavgVL_macro",
]  # fmt: skip

# (timing, model) -> reason. From the cached run in data_manual/forecasts/
# (see "Known gaps" in the README). Remove an entry when its row passes.
KNOWN_MISSES = {
    **{("corrigendum", m): _NN_DEFAULT for m in _NN_FWD + _NN_MACRO},
    ("corrigendum", "GBT_fwd"): _GBT,
    ("corrigendum", "PLS5_fwd"): _PLS5,
    ("corrigendum", "PCA8_macro"): _MACRO,
    ("corrigendum", "PCALN_macro_cp"): _LN,
    ("corrigendum", "Ridge_macro_cp"): _RIDGE,
    ("corrigendum", "Ridge_macro_fwd"): _RIDGE,
    ("corrigendum", "Lasso_macro_cp"): _MACRO,
    ("corrigendum", "ElasticNet_macro_cp"): _MACRO,
    **{
        ("original", m): _NN_SMALL
        for m in [
            "NN1L3_fwd",
            "NN1L5_fwd",
            "NN2L3_fwd",
            "NN2L7_fwd",
            "NN3L7_fwd",
            "NN1L_macro_direct",
            "NN2L_macro_net",
            "Ensem1L_direct",
            "Ensem2L_net",
        ]
    },
    **{
        ("original", m): _TREES_LA
        for m in [
            "GBT_fwd",
            "RF_fwd",
            "ET_fwd",
            "GBT_macro_fwd",
            "RF_macro_fwd",
            "ET_macro_fwd",
        ]
    },
    ("original", "PCALN_macro_cp"): _LN,
    ("original", "PLS8_macro_cp"): _PLS8,
    ("original", "Ridge_macro_cp"): _RIDGE,
    ("original", "Ridge_macro_fwd"): _RIDGE,
    ("original", "ElasticNet_macro_cp"): _MACRO,
}


def _realized():
    """Realized 12-month excess returns over the sample (percent)."""
    path = DATA_DIR / "bbt_excess_returns.parquet"
    if path.exists():
        return pd.read_parquet(path)
    from build_bbt_dataset import excess_returns
    from validate_data import sample_dates

    lw_path = DATA_DIR / "liu_wu_yields.parquet"
    if not lw_path.exists():
        try:
            import pull_liu_wu

            DATA_DIR.mkdir(parents=True, exist_ok=True)
            pull_liu_wu.pull_liu_wu().to_parquet(lw_path)
        except (OSError, ValueError) as exc:  # download failed: nothing to test
            pytest.skip(f"Liu-Wu yields unavailable: {exc}")
    from pull_liu_wu import load_liu_wu

    return excess_returns(load_liu_wu(DATA_DIR)).reindex(sample_dates())


def _cache_matches(folder):
    from forecast_cache import current_settings, manifest_matches, read_manifest

    manifest = read_manifest(CACHE_ROOT / folder)
    return manifest is not None and manifest_matches(manifest, current_settings())


@pytest.fixture(scope="module")
def r2oos():
    """Our R2OOS (percent) for every model, by timing."""
    from evaluate_oos import add_combinations, evaluate, load_forecasts

    realized = _realized()
    out = {}
    for timing, folder in TIMINGS.items():
        if not _cache_matches(folder):
            continue
        forecasts = add_combinations(
            load_forecasts(CACHE_ROOT / folder), CACHE_ROOT / folder
        )
        out[timing], _ = evaluate(forecasts, realized)
    return out


def _cases():
    for table_name, table in (("Table 1", TABLE1), ("Table 2", TABLE2)):
        for _, model, label, orig, corr in all_rows(table):
            for timing, published in (("corrigendum", corr), ("original", orig)):
                if published is None:
                    continue
                marks = []
                if (timing, model) in KNOWN_MISSES:
                    marks = [
                        pytest.mark.xfail(
                            reason=KNOWN_MISSES[timing, model], strict=False
                        )
                    ]
                yield pytest.param(
                    timing, model, published, id=f"{timing}-{model}", marks=marks
                )


def mean_abs_gap(ours, published):
    """Mean absolute difference over the six maturities (pp).

    >>> mean_abs_gap([1.0, 2.0], [0.0, 4.0])
    1.5
    """
    return float(np.mean(np.abs(np.asarray(ours) - np.asarray(published))))


@pytest.mark.parametrize("timing, model, published", list(_cases()))
def test_r2oos_matches_published_row(r2oos, timing, model, published):
    if timing not in r2oos:
        pytest.skip(
            f"forecast cache for the {timing} timing was made with other sample "
            "settings (e.g. the extension); rerun and refresh the cache"
        )
    ours = r2oos[timing].loc[model, MATS].to_numpy(dtype=float)
    gap = mean_abs_gap(ours, published[:-1])
    assert gap <= TOLERANCE_PP, (
        f"{model} ({timing}): mean |gap| {gap:.1f} pp > {TOLERANCE_PP} pp\n"
        f"ours      {np.round(ours, 1).tolist()}\npublished {published[:-1]}"
    )
