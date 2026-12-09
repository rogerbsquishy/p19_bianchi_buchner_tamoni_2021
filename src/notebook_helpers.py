"""Helpers shared by the deliverable notebooks (``src/0*_*.ipynb.py``).

The notebooks only load what the pipeline produced. Every number in their
text comes from ``report_numbers.numbers()``, the same values the LaTeX report
prints through its macros, so the site and the report cannot disagree.
"""

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

from settings import config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
MATURITIES = ["xr2", "xr3", "xr4", "xr5", "xr7", "xr10"]


@lru_cache(maxsize=1)
def report_numbers():
    """The report's macros as a dict, e.g. ``report_numbers()["MedianGapLinCorr"]``."""
    from report_numbers import numbers

    # The report writes ranges as "2020:03--2020:05"; show en dashes on the site
    return {k: str(v).replace("--", "\u2013") for k, v in numbers(OUTPUT_DIR).items()}


# The site does not render math inside a cell's output, so md() writes these
# as plain text; markdown cells keep their LaTeX.
_PLAIN_MATH = {r"$R^2_{OOS}$": "R²OOS", r"\gamma": "γ"}


def plain_math(text):
    """Replace the inline math of a sentence with plain text.

    >>> plain_math(r"EW $R^2_{OOS}$ of 5%, $p = 0.82$, $\\gamma = -0.5$, $[-1, 2]$")
    'EW R²OOS of 5%, p = 0.82, γ = -0.5, [-1, 2]'
    """
    for latex, plain in _PLAIN_MATH.items():
        text = text.replace(latex, plain)
    return re.sub(r"\$([^$]+)\$", r"\1", text)


def md(text):
    """Render a Markdown string (used for sentences that quote numbers)."""
    display(Markdown(plain_math(text)))


def figure(name, width=900):
    """Show a figure from ``OUTPUT_DIR``."""
    display(Image(OUTPUT_DIR / name, width=width))


def read(name, **kwargs):
    """Read a CSV from ``OUTPUT_DIR``."""
    return pd.read_csv(OUTPUT_DIR / name, **kwargs)


def stars(value, p):
    """``"12.3**"`` for a positive value with its Clark-West stars, as in the
    report (stars only when the value is positive).

    >>> stars(12.34, 0.03), stars(-5.0, 0.001), stars(1.0, float("nan"))
    ('12.3**', '-5.0', '1.0')
    """
    if pd.isna(value):
        return ""
    mark = ""
    if value > 0 and not np.isnan(p):
        mark = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
    return f"{value:.1f}{mark}"


def r2_table(name):
    """A Table 1/2 style R2OOS table (percent) with Clark-West stars."""
    df = read(name)
    out = df[["panel", "label"]].copy()
    for col in [*MATURITIES, "EW"]:
        out[col] = [stars(v, p) for v, p in zip(df[col], df[f"p_{col}"])]
    return out.set_index(["panel", "label"])


def cer_table(name, assets=("2y", "10y", "All")):
    """Table 5/R3 style CER gains (percent) with the published values beside ours."""
    df = read(name, index_col=0)
    cols = {}
    for a in assets:
        for tag, title in (("fwd", "fwd rates"), ("macro", "fwd + macro")):
            cols[(a, title, "ours")] = df[f"{a}_{tag}"].round(2)
            if f"{a}_{tag}_paper" in df:
                cols[(a, title, "paper")] = df[f"{a}_{tag}_paper"].round(2)
    return pd.DataFrame(cols)
