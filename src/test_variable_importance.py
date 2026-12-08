"""Tests for the Figure 5 labels and the comparison with the paper (issue #11).

All data are synthetic; no forecasts or network access are needed.
"""

import pandas as pd

from fred_md_metadata import DESCRIPTIONS, FRED_MD_METADATA
from paper_tables import FIGURE5_PAPER_FINDINGS
from variable_importance import comparison_latex, paper_comparison, series_label


def test_every_fred_md_series_has_a_description():
    assert set(FRED_MD_METADATA.index) <= set(DESCRIPTIONS)
    assert all(d and d != s for s, d in DESCRIPTIONS.items())


def test_series_labels_keep_the_code():
    assert series_label("PERMITNE") == "Housing permits: Northeast (PERMITNE)"
    assert series_label("UNKNOWN") == "UNKNOWN (UNKNOWN)"


def test_paper_findings_name_known_groups():
    from fred_md_metadata import GROUP_NAMES

    assert set(FIGURE5_PAPER_FINDINGS) == set(GROUP_NAMES.values())


def _shares(rows):
    """Normalized group importance from {group: (share 2y, share 10y)}."""
    df = pd.DataFrame(rows, index=["xr2", "xr10"]).T
    return df / df.sum()


def test_comparison_rules():
    groups = _shares(
        {
            "Prices": (5, 5),  # top 3 at both maturities: agrees
            "Money and credit": (4, 1),  # rank 4 at 10 years: disagrees
            "Labor market": (3, 2),  # larger at 2 years: agrees (short end)
            "Output and income": (2, 3),  # larger at 10 years: agrees (long end)
            "Consumption, orders, and inventories": (1, 0.5),  # disagrees
            "Housing": (0.5, 4),  # not discussed by the paper
        }
    )
    comp = paper_comparison(groups, top=3)
    assert comp["agrees"].to_dict() == {
        "Output and income": "yes",
        "Labor market": "yes",
        "Housing": "",
        "Consumption, orders, and inventories": "no",
        "Money and credit": "no",
        "Interest and exchange rates": "",
        "Prices": "yes",
        "Stock market": "missing",
    }
    assert comp.loc["Prices", "rank 2y"] == 1


def test_comparison_latex_has_one_row_per_group():
    comp = paper_comparison(_shares({"Prices": (1, 1), "Housing": (2, 2)}))
    tex = comparison_latex(comp, 2)
    body = [line for line in tex.splitlines() if line.endswith(r"\\")][2:]
    assert len(body) == len(FIGURE5_PAPER_FINDINGS)
    assert r"\begin{tabular}" in tex and r"\bottomrule" in tex
