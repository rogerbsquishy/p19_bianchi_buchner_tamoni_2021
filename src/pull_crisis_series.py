"""
Download the FRED series behind the credit-stress flag (issue #13).

Each series is downloaded on its own from FRED's public CSV endpoint, using
``_fetch_fredgraph`` from ``pull_fred_md.py``. Daily and weekly series are
averaged within each month. These series are saved apart from the FRED-MD
panel, so the extension never changes the replication's predictors.

Series:

- ``BAA10YM``: Moody's Baa corporate yield minus the 10-year Treasury yield,
  monthly from 1953. The main crisis measure is built from it.
- ``BAA``, ``AAA``: Moody's Baa and Aaa corporate yields, for the Baa-Aaa
  robustness version (no Treasury yield in it).
- ``GS10``: 10-year Treasury yield, for the safe-haven score.
- ``VIXCLS``: CBOE VIX, from 1990-01. Used only for the robustness splits in
  Test 1 (#14) and as a sanity check.
- ``NFCI``: Chicago Fed National Financial Conditions Index, from 1971. The
  Chicago Fed re-estimates the whole index every week, so past values change.
  Used only as a comparison rule, never as the measure.
- ``USREC``: NBER recession indicator, to compare with Table 6's split.

Output: ``DATA_DIR/crisis_series.parquet``, one column per series, one row
per month, dated at month-end (the same dates as the forecast origins in
``validate_data.sample_dates``).
"""

from pathlib import Path

import pandas as pd

from pull_fred_md import _fetch_fredgraph
from settings import config

DATA_DIR = Path(config("DATA_DIR"))

FRED_SERIES_IDS = ["BAA10YM", "BAA", "AAA", "GS10", "VIXCLS", "NFCI", "USREC"]


def to_month_end_dates(series):
    """
    Move a monthly series from month-start dates to month-end dates.

    ``_fetch_fredgraph`` dates each month on its first day. The forecast
    origins are dated on the last day of the month, so the crisis series are
    re-dated to match.

    Args:
        series (pd.Series): Monthly values dated on the first day of each month.

    Returns:
        pd.Series: The same values, dated on the last day of each month.
    """
    series = series.copy()
    series.index = series.index.to_period("M").to_timestamp(how="end").normalize()
    series.index.name = "date"
    return series


def pull_crisis_series(series_ids=FRED_SERIES_IDS):
    """
    Download each FRED series and combine them into one monthly table.

    Args:
        series_ids (list of str): FRED series ids to download.

    Returns:
        pd.DataFrame: One column per series id, one row per month (month-end
            dates). A series is missing (NaN) in months before it starts.
    """
    downloaded = {series_id: to_month_end_dates(_fetch_fredgraph(series_id)) for series_id in series_ids}
    return pd.concat(downloaded, axis=1, sort=True)


def load_crisis_series(data_dir=DATA_DIR):
    """
    Load the series saved by this script.

    Args:
        data_dir (Path): Folder holding ``crisis_series.parquet``.

    Returns:
        pd.DataFrame: The table returned by ``pull_crisis_series``.
    """
    return pd.read_parquet(Path(data_dir) / "crisis_series.parquet")


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    crisis_series = pull_crisis_series()
    crisis_series.to_parquet(DATA_DIR / "crisis_series.parquet")
    first_months = {name: f"{crisis_series[name].first_valid_index():%Y-%m}" for name in crisis_series.columns}
    print(f"Saved {list(crisis_series.columns)} through "
          f"{crisis_series.index.max():%Y-%m}; first months: {first_months}")
