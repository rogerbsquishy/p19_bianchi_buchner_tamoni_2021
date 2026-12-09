"""Tests for the 2022 drawdown window (``drawdown_2022.py``)."""

import pandas as pd

from drawdown_2022 import DRAWDOWN, holds_2022, sse_share, worst_window
from settings import SAMPLES


def test_window_is_every_origin_whose_return_includes_2022():
    """Window F is exactly the origins whose 12-month holding period (months
    t+1 to t+12) includes a month of 2022, and it lies inside the extended
    sample."""
    every = pd.period_range("2015-01", SAMPLES["extended"]["end"], freq="M")
    expected = [t for t in every if holds_2022(t)]
    window = list(pd.period_range(*DRAWDOWN, freq="M"))
    assert window == expected
    assert len(window) == 23


def test_sse_shares_of_a_partition_add_to_one():
    idx = pd.date_range("2000-01-31", periods=24, freq="ME")
    y = pd.Series(range(24), idx, dtype=float)
    bench = pd.Series(3.0, idx)
    first = sse_share(y, bench, "2000-01", "2000-12")
    second = sse_share(y, bench, "2001-01", "2001-12")
    assert abs(first + second - 1) < 1e-12


def test_worst_window_finds_the_lowest_mean():
    idx = pd.date_range("2000-01-31", periods=6, freq="ME")
    y = pd.Series([0.0, 1.0, -3.0, -5.0, 2.0, 0.0], idx)
    start, mean = worst_window(y, 2)
    assert start == idx[2]
    assert mean == -4.0
