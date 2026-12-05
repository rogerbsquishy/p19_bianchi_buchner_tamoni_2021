"""Tests for the data validation checks in validate_data.py.

The validation module guards the pipeline against bad data, so these tests
show that each kind of *stop* check passes on consistent data and fails on
data broken in exactly the way it is meant to catch. All data are synthetic;
no network access is needed.
"""

import numpy as np
import pandas as pd
import pytest

from build_bbt_dataset import build_dataset
from validate_data import run_checks, sample_dates

# The synthetic panel has fewer macro series and groups than the paper, so
# the coverage *flags* warn on every run; that is expected here.
pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

START, END = "1971-08", "2017-12"


def _yields(seed=0):
    """Smooth, plausible month-end yields y1..y10 (percent), 1970-2020."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1970-01-31", "2020-12-31", freq="ME")
    level = 6 + np.cumsum(rng.normal(0, 0.15, len(idx))).clip(-5, 8)
    slope = 1.5 + np.cumsum(rng.normal(0, 0.05, len(idx))).clip(-2, 2)
    return pd.DataFrame(
        {f"y{n}": level + slope * np.log(n) / np.log(10) for n in range(1, 11)},
        index=idx,
    )


def _macro(index):
    """A tiny balanced macro panel with McCracken-Ng group codes."""
    rng = np.random.default_rng(1)
    raw = pd.DataFrame(
        {
            "INDPRO": np.exp(np.cumsum(rng.normal(0.002, 0.01, len(index)))),
            "UNRATE": 5 + np.cumsum(rng.normal(0, 0.1, len(index))),
            "HOUST": np.exp(7 + rng.normal(0, 0.1, len(index))),
        },
        index=index.to_period("M").to_timestamp(),
    )
    info = pd.DataFrame(
        {"tcode": [5, 2, 4], "group": [1.0, 2.0, 3.0], "source": "test"},
        index=raw.columns,
    )
    return raw, info


@pytest.fixture
def clean():
    """A dataset built from Liu-Wu-like yields, plus a close GSW-like curve."""
    lw = _yields()
    gsw = lw + np.random.default_rng(2).normal(0, 0.03, lw.shape)  # ~3 bp noise
    raw, info = _macro(lw.index)
    data = build_dataset(lw, raw, info, START, END)
    return data, lw, gsw, sample_dates(START, END)


def _failed_stop_checks(checks):
    stop = checks[checks["action"] == "stop"]
    return set(stop.loc[~stop["passed"], "kind"])


def test_consistent_data_passes_every_stop_check(clean):
    checks = run_checks(*clean)
    assert _failed_stop_checks(checks) == set()
    assert {"reconciliation", "identity", "plausibility", "coverage"} <= set(
        checks["kind"]
    )


def test_misaligned_holding_period_fails_identity(clean):
    data, lw, gsw, dates = clean
    xr = data["excess_returns"]
    data = {**data, "excess_returns": xr.shift(1).bfill()}  # off by one month
    assert "identity" in _failed_stop_checks(run_checks(data, lw, gsw, dates))


def test_diverging_reference_curve_fails_reconciliation(clean):
    data, lw, gsw, dates = clean
    # A 100 bp level shift leaves excess returns unchanged but must be caught
    assert _failed_stop_checks(run_checks(data, lw, gsw + 1.0, dates)) == {
        "reconciliation"
    }


def test_missing_sample_month_fails_coverage(clean):
    data, lw, gsw, dates = clean
    gap = dates[100]
    data = {
        **data,
        "forwards": data["forwards"].drop(gap),
        "excess_returns": data["excess_returns"].drop(gap),
    }
    assert "coverage" in _failed_stop_checks(run_checks(data, lw, gsw, dates))


def test_implausible_yield_fails_plausibility(clean):
    data, lw, gsw, dates = clean
    lw = lw.copy()
    lw.loc[dates[50], "y10"] = 25.0  # 25% ten-year yield
    assert "plausibility" in _failed_stop_checks(run_checks(data, lw, gsw, dates))


def test_coverage_flags_compare_with_paper_counts(clean):
    checks = run_checks(*clean).set_index("check")
    series = checks.loc["Macro series after balanced-panel filter"]
    assert series["action"] == "flag" and not series["passed"]
    assert series["statistic"] == 3 and series["threshold"] == 128


# --- Extension checks (issue #3): one yield source throughout ----------------


def test_paper_window_has_no_extension_checks(clean):
    checks = run_checks(*clean)
    assert not checks["check"].str.contains("Liu-Wu months missing").any()
    assert not checks["check"].str.contains("built from Liu-Wu").any()


def test_extension_with_full_liu_wu_coverage_passes(clean):
    checks = run_checks(*clean, extended=True)
    assert _failed_stop_checks(checks) == set()
    added = checks.set_index("check").loc[
        [
            "Liu-Wu months missing through the last realized return",
            "Dataset built from Liu-Wu yields (1 = yes)",
        ]
    ]
    assert added["passed"].all() and (added["action"] == "stop").all()


def test_extension_fails_when_liu_wu_ends_before_last_realized_return(clean):
    data, lw, gsw, dates = clean
    # The last origin is 2017-12, so its return needs Liu-Wu through 2018-12
    short = lw.loc[:"2018-06-30"]
    checks = run_checks(data, short, gsw, dates, extended=True)
    row = checks.set_index("check").loc[
        "Liu-Wu months missing through the last realized return"
    ]
    assert row["statistic"] == 6 and not row["passed"]
    assert "coverage" in _failed_stop_checks(checks)


def test_extension_fails_when_built_from_gsw(clean):
    data, lw, gsw, dates = clean
    checks = run_checks(data, lw, gsw, dates, extended=True, source="gsw")
    row = checks.set_index("check").loc["Dataset built from Liu-Wu yields (1 = yes)"]
    assert row["statistic"] == 0 and not row["passed"]
