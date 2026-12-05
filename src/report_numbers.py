"""Every number quoted in the text of the report, written as LaTeX macros.

The report (``reports/bbt_report.tex``) never types a statistic by hand: it
uses the macros defined here, e.g. ``\\MedianGapLinCorr``, so the text always
matches the tables and figures the pipeline produced.

Reads the outputs of ``data_summary.py``, ``validate_data.py``,
``evaluate_oos.py``, ``portfolio.py``, and ``reconciliation.py`` and writes
``OUTPUT_DIR/report_numbers.tex``.
"""

from pathlib import Path

import pandas as pd

from paper_tables import REPLICATION_TOLERANCE_PP
from settings import SAMPLES, config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))


def is_network(model):
    """True for neural-network rows (single networks, ensembles, combinations).

    >>> is_network("NN2L3_fwd"), is_network("Ensem1L_net"), is_network("Lasso_fwd")
    (True, True, False)
    """
    return model.startswith(("NN", "Ensem"))


def ym(s):
    """``"2017-12"`` -> ``"2017:12"`` (the paper's date style)."""
    return str(s).replace("-", ":")


def numbers(output_dir=OUTPUT_DIR):
    """Dict of macro name -> formatted value."""
    out = {}
    rec = pd.read_csv(output_dir / "reconciliation_r2oos.csv")
    nn = rec["model"].map(is_network)
    tol = REPLICATION_TOLERANCE_PP
    for tag, name in (("corr", "Corr"), ("orig", "Orig")):
        gap = rec[f"{tag}_mean_abs_gap"]
        out[f"MedianGapLin{name}"] = f"{gap[~nn].median():.1f}"
        out[f"MedianGapNN{name}"] = f"{gap[nn].median():.1f}"
        out[f"NRows{name}"] = f"{gap.notna().sum()}"
        out[f"NRowsWithinTol{name}"] = f"{(gap <= tol).sum()}"
    out["ReplicationTolerance"] = f"{tol:.0f}"

    hybrid = rec.set_index("model").loc["NN3L_macro_direct"]
    out["HybridEWOursOrig"] = f"{hybrid['orig_ours_EW']:.1f}"
    out["HybridEWPaperOrig"] = f"{hybrid['orig_paper_EW']:.1f}"

    cer = pd.read_csv(output_dir / "table5_cer_lookahead.csv", index_col=0)
    out["EnsemCERTenOursOrig"] = f"{cer.loc['Neural net', '10y_macro']:.2f}"
    out["EnsemCERTenPaperOrig"] = f"{cer.loc['Neural net', '10y_macro_paper']:.2f}"
    cer_c = pd.read_csv(output_dir / "table5_cer.csv", index_col=0)
    out["EnsemCERTenOursCorr"] = f"{cer_c.loc['Neural net', '10y_macro']:.2f}"

    for suffix, name in (("", "Corr"), ("_lookahead", "Orig")):
        sharpe = pd.read_csv(output_dir / f"table6_sharpe{suffix}.csv", index_col=0)
        higher = (sharpe["fwd_rec"] > sharpe["fwd_exp"]).sum() + (
            sharpe["macro_rec"] > sharpe["macro_exp"]
        ).sum()
        out[f"NSharpeRecHigher{name}"] = f"{higher}"
        out[f"NSharpeCells{name}"] = f"{2 * len(sharpe)}"

    imp = pd.read_csv(output_dir / "figure5_variable_importance.csv", index_col=[0, 1])
    by_group = imp.loc["group"]
    out["TopGroupTwo"] = str(by_group["xr2"].idxmax())
    out["TopGroupTen"] = str(by_group["xr10"].idxmax())
    out["FigFiveNGroups"] = f"{len(by_group)}"
    for suffix, name in (("", "Corr"), ("_lookahead", "Orig")):
        comp = pd.read_csv(
            output_dir / f"figure5_paper_comparison{suffix}.csv", index_col=0
        )
        checked = comp["agrees"].isin(["yes", "no"])
        out[f"FigFiveNAgree{name}"] = f"{(comp['agrees'] == 'yes').sum()}"
        out[f"FigFiveNChecked{name}"] = f"{checked.sum()}"
    comp = pd.read_csv(output_dir / "figure5_paper_comparison.csv", index_col=0)
    for group, tag in (("Prices", "Prices"), ("Money and credit", "Money")):
        out[f"Rank{tag}Two"] = f"{int(comp.loc[group, 'rank 2y'])}"
        out[f"Rank{tag}Ten"] = f"{int(comp.loc[group, 'rank 10y'])}"

    macro = pd.read_csv(output_dir / "data_summary_macro.csv", index_col=0)
    out["NMacroOurs"] = f"{int(macro.loc['Total', 'ours'])}"
    out["NMacroGroupsOurs"] = f"{int((macro.drop('Total')['ours'] > 0).sum())}"
    out["NMacroPaper"] = f"{int(macro.loc['Total', 'paper'])}"

    val = pd.read_csv(output_dir / "validation_checks.csv")
    gaps = val[val["check"].str.startswith("Mean |Liu-Wu - GSW|")]["statistic"]
    corrs = val[val["check"].str.startswith("Corr. of")]["statistic"]
    out["MaxYieldGapBp"] = f"{gaps.max():.1f}"
    out["MinXrCorrGSW"] = f"{corrs.min():.3f}"
    out["NValidationChecks"] = f"{len(val)}"
    out["NValidationStopPassed"] = (
        f"{(val['passed'] & (val['action'] == 'stop')).sum()}"
    )
    out["NValidationStop"] = f"{(val['action'] == 'stop').sum()}"
    out["NValidationFlags"] = f"{(~val['passed'] & (val['action'] == 'flag')).sum()}"

    out["SampleStart"] = ym(config("BBT_SAMPLE_START"))
    out["SampleEnd"] = ym(config("BBT_SAMPLE_END"))
    oos_start = config("BBT_OOS_START")
    for sample, name in (("paper", "NOrigins"), ("extended", "NOriginsExt")):
        end = SAMPLES[sample]["end"]
        out[name] = f"{len(pd.period_range(oos_start, end, freq='M'))}"
    out["NNMC"] = str(config("BBT_NN_NMC", cast=int))
    out["NNAvg"] = str(config("BBT_NN_NAVG", cast=int))
    out["OOSStart"] = ym(config("BBT_OOS_START"))
    return out


_LATEX_SPECIAL = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def latex_escape(text):
    """Escape LaTeX special characters so a value can sit in running text.

    >>> latex_escape("Orders & inventories_10%")
    'Orders \\\\& inventories\\\\_10\\\\%'
    """
    return "".join(_LATEX_SPECIAL.get(ch, ch) for ch in str(text))


def to_tex(nums):
    """One ``\\newcommand`` per value; values are escaped for LaTeX."""
    lines = ["% Generated by src/report_numbers.py. Do not edit."]
    for k, v in nums.items():
        lines.append(rf"\newcommand{{\{k}}}{{{latex_escape(v)}}}")
    return "\n".join(lines) + "\n"


def main():
    nums = numbers()
    (OUTPUT_DIR / "report_numbers.tex").write_text(to_tex(nums))
    for k, v in nums.items():
        print(f"{k:28s} {v}")


if __name__ == "__main__":
    main()
