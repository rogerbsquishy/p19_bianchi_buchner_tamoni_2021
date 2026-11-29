"""Liu and Wu (2021) zero-coupon Treasury yields.

Bianchi, Buchner, and Tamoni (2021, Section 2.1) and the corrigendum
(footnote 3) build forward rates and excess returns from the Liu and Wu yield
curve, not from Gurkaynak, Sack, and Wright (2007). Liu and Wu fit the curve
nonparametrically and keep Treasury bills, which matters most for the short
end of the curve.

Source: https://sites.google.com/view/jingcynthiawu/yield-data. The monthly
file is a spreadsheet on Google Drive. Its header says the data are
"Annualized continuously-compounded zero-coupon yields in percentage points",
one column per maturity from 1 to 360 months, with dates as ``YYYYMM``.

The data are obtained in this order of preference:

1. ``data_manual/LW_monthly.xlsx``, if you saved the file there by hand.
2. A download from Google Drive (``LIU_WU_URL``).

Output: ``DATA_DIR/liu_wu_yields.parquet``, month-end index, columns ``y1`` to
``y30``, the annual maturities in years (percent, continuously compounded).
"""

import io
from pathlib import Path

import pandas as pd
import requests

from settings import config

DATA_DIR = Path(config("DATA_DIR"))
MANUAL_DATA_DIR = Path(config("MANUAL_DATA_DIR"))
LIU_WU_FILE_ID = "1-wmStGZHLx55dSYi3gQK2vb3F8dMw_Nb"
LIU_WU_URL = config(
    "LIU_WU_URL",
    default=f"https://drive.google.com/uc?export=download&id={LIU_WU_FILE_ID}",
)
OUTPUT_FILE = "liu_wu_yields.parquet"


def parse_liu_wu(source):
    """Parse the Liu-Wu monthly spreadsheet into annual-maturity yields.

    The sheet has free-text notes at the top, a header row whose cells read
    ``"1 m"``, ``"2 m"``, ..., and then one row per month with the date as
    ``YYYYMM`` in the first column.

    >>> rows = [["notes", None, None], [None, "12 m", "24 m"],
    ...         [197108, 5.0, 5.5], [197109, 5.1, 5.6]]
    >>> buf = io.BytesIO()
    >>> pd.DataFrame(rows).to_excel(buf, header=False, index=False)
    >>> _ = buf.seek(0)
    >>> out = parse_liu_wu(buf)
    >>> list(out.columns), [f"{d:%Y-%m-%d}" for d in out.index]
    (['y1', 'y2'], ['1971-08-31', '1971-09-30'])
    >>> out.iloc[1].tolist()
    [5.1, 5.6]
    """
    raw = pd.read_excel(source, header=None)
    is_header = raw.apply(
        lambda r: r.astype(str).str.fullmatch(r"\s*\d+\s*m\s*").sum() > 1, axis=1
    )
    header_row = int(is_header.to_numpy().nonzero()[0][0])
    months = (
        raw.iloc[header_row, 1:]
        .astype(str)
        .str.extract(r"(\d+)", expand=False)
        .astype(int)
    )
    body = raw.iloc[header_row + 1 :].copy()
    body = body[pd.to_numeric(body.iloc[:, 0], errors="coerce").notna()]
    dates = pd.to_datetime(body.iloc[:, 0].astype(int).astype(str), format="%Y%m")
    data = body.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
    data.columns = months.to_numpy()
    data.index = dates.dt.to_period("M").dt.to_timestamp(how="end").dt.normalize()
    data.index.name = "date"
    annual = [m for m in data.columns if m % 12 == 0]
    out = data[annual].copy()
    out.columns = [f"y{m // 12}" for m in annual]
    return out.astype(float)


def pull_liu_wu(url=LIU_WU_URL, manual_dir=MANUAL_DATA_DIR):
    manual = Path(manual_dir) / "LW_monthly.xlsx"
    if manual.exists():
        print(f"Using manually downloaded Liu-Wu file: {manual}")
        return parse_liu_wu(manual)
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    if not response.content.startswith(b"PK"):
        raise ValueError(
            "Liu-Wu download did not return an Excel file. Download the monthly "
            "file from https://sites.google.com/view/jingcynthiawu/yield-data and "
            f"save it as {manual}."
        )
    return parse_liu_wu(io.BytesIO(response.content))


def load_liu_wu(data_dir=DATA_DIR):
    return pd.read_parquet(Path(data_dir) / OUTPUT_FILE)


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pull_liu_wu()
    df.to_parquet(DATA_DIR / OUTPUT_FILE)
    print(f"Saved Liu-Wu yields {df.index[0]:%Y-%m} to {df.index[-1]:%Y-%m}")
