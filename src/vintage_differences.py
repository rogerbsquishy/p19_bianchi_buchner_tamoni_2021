"""Record how our macro panel differs from the paper's FRED-MD vintage.

The paper uses the 2019 FRED-MD vintage (128 series in eight McCracken-Ng
groups). That file cannot be fetched by script, so every result here uses a
panel rebuilt from FRED (see ``pull_fred_md.py``). This module records, series
by series, where the panel we use differs from the full list of FRED-MD series
in ``fred_md_metadata.py``:

- ``not_on_fred``: no FRED series with enough history, so the rebuild cannot
  include it (the stock-market group, the ISM/NAPM survey series, ...).
- ``gaps_paper_window``: rebuilt, but dropped from the paper sample because it
  has gaps between 1971-08 and 2017-12.
- ``gaps_extended_window``: in the paper sample, but dropped from the extended
  sample because it ends before 2024-12 (for example ``MZMSL``).
- ``in_both``: used in both samples.

What this does NOT show, because it needs the 2019 file itself: which of the
metadata's series are among the paper's 128, and how revisions changed the
values of the series we share. The rebuild serves today's revised data for the
whole sample, so values for 1971-2017 differ from the paper's by every revision
made since 2019. If ``data_manual/fred_md.csv`` is added, compare it with
``_data/fred_md_raw.parquet`` to measure that.

Outputs (``OUTPUT_DIR``):

- ``vintage_differences.csv``: one row per series in the metadata.
- ``vintage_differences.tex``: only the series that are not in both samples.
"""

from pathlib import Path

import pandas as pd

from build_bbt_dataset import dataset_files
from fred_md_metadata import FRED_MD_METADATA
from settings import config

DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))

STATUS_NOTES = {
    "not_on_fred": "no FRED series with sufficient history (or its pull failed); not in the rebuild",
    "gaps_paper_window": "rebuilt, but has gaps in the paper window (1971-08 to 2017-12)",
    "gaps_extended_window": "in the paper sample, but ends before the extended window's end (2024-12)",
    "in_both": "used in the paper and the extended sample",
}


def classify(meta, rebuilt, paper, extended):
    """Say, for every series in ``meta``, why it is or is not in each sample.

    ``rebuilt``, ``paper`` and ``extended`` are collections of series ids: the
    rebuilt panel and the columns of the two datasets.

    >>> meta = pd.DataFrame(
    ...     {"group": [1, 1, 8, 2, 5], "fred_id": ["A", "B", None, "D", None]},
    ...     index=["A", "B", "S&P", "D", "CONSPI"],
    ... )
    >>> out = classify(
    ...     meta, rebuilt=["A", "B", "D", "CONSPI"], paper=["A", "B", "CONSPI"],
    ...     extended=["A", "CONSPI"],
    ... )
    >>> out["status"].to_dict()
    {'A': 'in_both', 'B': 'gaps_extended_window', 'S&P': 'not_on_fred', 'D': 'gaps_paper_window', 'CONSPI': 'in_both'}
    """
    rebuilt, paper, extended = set(rebuilt), set(paper), set(extended)
    out = meta.copy()
    out["in_rebuild"] = [s in rebuilt for s in out.index]
    out["in_paper_sample"] = [s in paper for s in out.index]
    out["in_extended_sample"] = [s in extended for s in out.index]

    def status(row):
        # Decided by the panel, not by ``fred_id``: CONSPI has no fred_id but
        # is built from two FRED series, so it is in the rebuild.
        if not row["in_rebuild"]:
            return "not_on_fred"
        if not row["in_paper_sample"]:
            return "gaps_paper_window"
        if not row["in_extended_sample"]:
            return "gaps_extended_window"
        return "in_both"

    out["status"] = out.apply(status, axis=1)
    out["note"] = out["status"].map(STATUS_NOTES)
    return out


def main():
    raw = pd.read_parquet(DATA_DIR / "fred_md_raw.parquet")
    paper = pd.read_parquet(DATA_DIR / dataset_files("")["macro"]).columns
    extended = pd.read_parquet(DATA_DIR / dataset_files("_ext")["macro"]).columns

    table = classify(FRED_MD_METADATA, raw.columns, paper, extended)
    cols = [
        "group_name", "description", "tcode", "fred_id",
        "in_rebuild", "in_paper_sample", "in_extended_sample", "status", "note",
    ]
    table = table[cols].rename_axis("series")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_DIR / "vintage_differences.csv")
    differences = table[table["status"] != "in_both"].drop(columns="note")
    (OUTPUT_DIR / "vintage_differences.tex").write_text(differences.to_latex())

    counts = table["status"].value_counts()
    print(f"{len(table)} series in the FRED-MD metadata:")
    for status, note in STATUS_NOTES.items():
        print(f"  {counts.get(status, 0):3d}  {status}: {note}")
    print(f"Paper sample: {int(table['in_paper_sample'].sum())} series; "
          f"extended sample: {int(table['in_extended_sample'].sum())} series.")


if __name__ == "__main__":
    main()
