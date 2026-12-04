"""Pull the Gurkaynak, Sack, and Wright (2007) zero-coupon curve from the Fed.

The paper uses the Liu and Wu (2021) curve (``pull_liu_wu.py``). GSW is kept
as an independent source: ``validate_data.py`` reconciles the Liu-Wu yields
and excess returns against it, and ``BBT_YIELD_SOURCE="gsw"`` in
``settings.py`` reruns the replication on it.

Output: ``DATA_DIR/fed_yield_curve.parquet`` (daily ``SVENY01``-``SVENY30``,
percent, continuously compounded).
"""

from io import BytesIO
from pathlib import Path

import pandas as pd
import requests

from settings import config

DATA_DIR = config("DATA_DIR")


def pull_fed_yield_curve():
    """
    Download the latest yield curve from the Federal Reserve

    This is the published data using Gurkaynak, Sack, and Wright (2007) model
    """

    url = "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv"
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    pdf_stream = BytesIO(response.content)
    df = pd.read_csv(pdf_stream, skiprows=9, index_col=0, parse_dates=True)
    cols = ["SVENY" + str(i).zfill(2) for i in range(1, 31)]
    return df[cols]


def load_fed_yield_curve(data_dir=DATA_DIR):
    """Load the cached GSW curve from ``DATA_DIR``."""
    path = data_dir / "fed_yield_curve.parquet"
    _df = pd.read_parquet(path)
    return _df


if __name__ == "__main__":
    df = pull_fed_yield_curve()
    path = Path(DATA_DIR) / "fed_yield_curve.parquet"
    df.to_parquet(path)
