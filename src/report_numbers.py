"""Every number quoted in the text of the report, written as LaTeX macros.

The report (``reports/bbt_report.tex``) never types a statistic by hand: it
uses the macros defined here, e.g. ``\\MedianGapLinCorr``, so the text always
matches the tables and figures the pipeline produced.

Reads the outputs of ``data_summary.py``, ``validate_data.py``,
``evaluate_oos.py``, ``portfolio.py`` (including the multivariate
allocation diagnostics), ``reconciliation.py``, and the
credit-stress extension (``calc_crisis_measure.py``,
``calc_stress_regression.py``, ``calc_crisis_regimes.py``, both samples), the
extended-sample tables, ``compare_samples.py`` (#12) and ``drawdown_2022.py``, and
writes ``OUTPUT_DIR/report_numbers.tex``.
"""

from pathlib import Path

import pandas as pd

from paper_tables import REPLICATION_TOLERANCE_PP
from settings import SAMPLES, config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
WINDOW_LETTERS = "ABCDE"  # the windows of compare_samples.py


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
        signed = rec[f"{tag}_ours_EW"] - rec[f"{tag}_paper_EW"]  # the MAG above is unsigned; this gives the direction
        out[f"NNRows{name}"] = f"{signed[nn].notna().sum()}"
        out[f"NNBelowPaper{name}"] = f"{(signed[nn] < 0).sum()}"
    out["ReplicationTolerance"] = f"{tol:.0f}"

    hybrid = rec.set_index("model").loc["NN3L_macro_direct"]
    out["HybridEWOursOrig"] = f"{hybrid['orig_ours_EW']:.1f}"
    out["HybridEWPaperOrig"] = f"{hybrid['orig_paper_EW']:.1f}"
    combo = rec.set_index("model").loc["NNavgEW_macro"]  # the network model of Test 1
    out["NNCombEWOursCorr"] = f"{combo['corr_ours_EW']:.1f}"
    out["NNCombEWPaperCorr"] = f"{combo['corr_paper_EW']:.1f}"

    cer = pd.read_csv(output_dir / "table5_cer_lookahead.csv", index_col=0)
    out["EnsemCERTenOursOrig"] = f"{cer.loc['Neural net', '10y_macro']:.2f}"
    out["EnsemCERTenPaperOrig"] = f"{cer.loc['Neural net', '10y_macro_paper']:.2f}"
    cer_c = pd.read_csv(output_dir / "table5_cer.csv", index_col=0)
    out["EnsemCERTenOursCorr"] = f"{cer_c.loc['Neural net', '10y_macro']:.2f}"

    for suffix, name in (("", "Corr"), ("_lookahead", "Orig")):
        out.update(allocation_numbers(output_dir, suffix, name))
    out.update(network_gap_numbers(output_dir))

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
    ext_end = pd.Period(SAMPLES["extended"]["end"], freq="M")
    out["ExtEnd"] = ym(ext_end)
    out["ExtReturnsEnd"] = ym(ext_end + 12)  # the last origin's 12-month return is realized a year later
    out["NNMC"] = str(config("BBT_NN_NMC", cast=int))
    out["NNAvg"] = str(config("BBT_NN_NAVG", cast=int))
    out["OOSStart"] = ym(config("BBT_OOS_START"))
    out.update(crisis_numbers(output_dir))
    out.update(extended_numbers(output_dir))
    return out


def allocation_numbers(output_dir, suffix, name):
    """Macros for the multivariate ("All") allocation diagnostics of one timing.

    ``suffix`` is ``""`` or ``"_lookahead"`` and ``name`` the macro ending
    (``Corr`` or ``Orig``).
    """
    diag = pd.read_csv(output_dir / f"table5_all_diagnostics{suffix}.csv", index_col=0)
    models = diag.dropna(subset=["CER All, paper"])
    bounds = diag["weights at bounds, All (%)"]
    cond = diag["median condition number, All"]
    base = models["CER All, paper rule"]
    moves = pd.concat(
        [(models[k] - base).abs() for k in ("CER All, no bounds", "CER All, diagonal covariance")]
    )
    out = {
        f"AllBoundsLow{name}": f"{bounds.min():.0f}",
        f"AllBoundsHigh{name}": f"{bounds.max():.0f}",
        f"AllCondLow{name}": f"{round(cond.min(), -3):,.0f}",
        f"AllCondHigh{name}": f"{round(cond.max(), -3):,.0f}",
        f"AllErrCorr{name}": f"{diag['adjacent error corr.'].min():.2f}",
        f"AllCEROursLow{name}": f"{base.min():.2f}",
        f"AllCEROursHigh{name}": f"{base.max():.2f}",
        f"AllVariantMove{name}": f"{moves.max():.0f}",
        f"TenBoundsNNMacro{name}": (
            f"{diag.loc['Neural net, fwd + macro', 'weights at bounds, 10y (%)']:.0f}"
        ),
    }
    if name == "Corr":
        out["AllCERPaperLow"] = f"{models['CER All, paper'].min():.2f}"
        out["AllCERPaperHigh"] = f"{models['CER All, paper'].max():.2f}"
    return out


def network_gap_numbers(output_dir):
    """Macros for the networks' shortfall against Tables R1/R2 (corrigendum timing).

    Single networks only: the EW and validation-loss combinations average the
    same networks, so they are left out.
    """
    gaps = pd.read_csv(output_dir / "r2oos_vs_paper.csv")
    single = gaps["model"].map(is_network) & ~gaps["model"].str.startswith("NNavg")
    fwd = gaps[single & (gaps["table"] == "Table 1")]
    two = fwd[fwd["column"] == "xr2"]["gap"]
    ten = fwd[fwd["column"] == "xr10"]["gap"]
    rec = pd.read_csv(output_dir / "reconciliation_r2oos.csv")
    rec_single = rec["model"].map(is_network) & ~rec["model"].str.startswith("NNavg")
    mag = rec[rec_single].groupby("table")["corr_mean_abs_gap"].mean()
    return {
        "NNFwdNModels": f"{fwd['model'].nunique()}",
        "NNFwdNShortTwo": f"{(two < 0).sum()}",
        "NNFwdShortTwoLow": f"{-two.max():.0f}",
        "NNFwdShortTwoHigh": f"{-two.min():.0f}",
        "NNFwdGapTenMean": signed(ten.mean(), 1),
        "NNFwdMAG": f"{mag['Table 1']:.0f}",
        "NNMacroMAG": f"{mag['Table 2']:.0f}",
    }


def signed(x, digits=2):
    """Format with an explicit sign, for the math-mode macros of the extension.

    >>> signed(-0.514), signed(0.308)
    ('-0.51', '+0.31')
    """
    return f"{x:+.{digits}f}"


def crisis_numbers(output_dir=OUTPUT_DIR):
    """Macros for the credit-stress extension (#13, #14 and #15).

    Read from the outputs of ``calc_crisis_measure.py`` and
    ``calc_stress_regression.py``. The out-of-sample counts follow the sample
    in ``settings.py``, so they update when the sample is extended (#12).
    """
    out = {}
    years = f"{config('BBT_OOS_START')[:4]}-{config('BBT_SAMPLE_END')[:4]}"

    rules = pd.read_csv(output_dir / "crisis_rule_comparison.csv", index_col=0)
    main = rules.loc[rules.index.str.contains("(proposed)", regex=False)].iloc[0]
    out["CrisisNRules"] = f"{len(rules)}"
    out["CrisisFlagSharePct"] = f"{100 * main['share of months flagged']:.0f}"
    out["CrisisFlagsInRecPct"] = f"{100 * main['share of flags in recessions']:.0f}"
    out["CrisisVIXFlagged"] = f"{main['VIX in flagged months']:.1f}"
    out["CrisisVIXOther"] = f"{main['VIX in other months']:.1f}"
    out["CrisisNFlaggedOOS"] = f"{int(main[f'OOS months flagged {years}'])}"
    out["CrisisNRunsOOS"] = f"{int(main[f'OOS runs {years}'])}"

    episodes = pd.read_csv(output_dir / "crisis_episodes.csv", index_col=0)
    on = episodes["flag on during the episode"] == "Yes"
    out["CrisisNEpisodes"] = f"{len(episodes)}"
    out["CrisisNEpisodesOn"] = f"{on.sum()}"
    out["CrisisEpisodesOff"] = "; ".join(episodes.index[~on])
    out["CrisisNEpisodesOnNotRec"] = f"{(on & (episodes['NBER recession'] == 'No')).sum()}"

    out.update(stress_numbers(output_dir, "", "Stress"))
    out.update(stress_numbers(output_dir, "_ext", "StressExt"))
    out.update(regime_numbers(output_dir, "", "Regime"))
    out.update(regime_numbers(output_dir, "_ext", "RegimeExt"))
    # Robustness: forward-rate-only networks against PCA(10), matched information sets
    out.update(regime_numbers(output_dir, "", "RegimeFwd", matched=True))
    out.update(regime_numbers(output_dir, "_ext", "RegimeExtFwd", matched=True))
    out["RegimeExtNStressAdded"] = f"{int(out['RegimeExtNStress']) - int(out['RegimeNStress'])}"
    return out


def extended_numbers(output_dir=OUTPUT_DIR):
    """Macros for the extended-sample results (#12), read from ``compare_samples.py``
    and the ``_ext`` tables.

    Windows: A replication, B extended, C extended cut to the replication's
    months, D the months after the replication, E extended without the 2020
    origins. ``One`` is Table 1/R1 (forward rates), ``Two`` Table 2/R2 (with
    macro variables). Macro names hold letters only, so a count is spelled
    ``Positive``, ``Signif`` and a window is its capital letter.

    >>> sorted(WINDOW_LETTERS)
    ['A', 'B', 'C', 'D', 'E']
    """
    out = {}
    summary = pd.read_csv(output_dir / "sample_comparison_summary.csv", index_col=[0, 1])
    ranked = pd.read_csv(output_dir / "sample_comparison_r2oos.csv", index_col=[0, 1])
    tables = {"Table 1/R1": "One", "Table 2/R2": "Two"}
    for table, tag in tables.items():
        out[f"Ext{tag}Models"] = f"{int(summary.loc[(table, 'A'), 'models'])}"
        for w in WINDOW_LETTERS:
            row = summary.loc[(table, w)]
            out[f"Ext{tag}Positive{w}"] = f"{int(row['positive'])}"
            out[f"Ext{tag}Signif{w}"] = f"{int(row['significant'])}"
            out[f"Ext{tag}Rho{w}"] = f"{row['spearman_vs_A']:.2f}"
            out[f"Ext{tag}Best{w}"] = str(row["best_model"])
            out[f"Ext{tag}BestEW{w}"] = signed(row["best_EW"], 1)
        block = ranked.loc[table]
        flipped = (block["EW_B"] <= 0) & (block["EW_E"] > 0)
        out[f"Ext{tag}NOnlyPositiveInE"] = f"{int(flipped.sum())}"
    for w in WINDOW_LETTERS:
        out[f"ExtNOrigins{w}"] = f"{int(summary.loc[('Table 1/R1', w), 'origins'])}"

    for tag, model in (("Fwd", "NNavgEW_fwd"), ("Macro", "NNavgEW_macro")):
        row = ranked.xs(model, level="model").iloc[0]
        for w in WINDOW_LETTERS:
            out[f"ExtNN{tag}EW{w}"] = signed(row[f"EW_{w}"], 1)

    cer = pd.read_csv(output_dir / "sample_comparison_cer.csv")
    ten = cer[(cer["assets"] == "10y") & (cer["row"] == "NN model averaged EW")]
    for tag, key in (("Fwd", "fwd"), ("Macro", "macro")):
        for w in WINDOW_LETTERS:
            value = ten[(ten["forecasts"] == key) & (ten["window"] == w)]["cer"].iloc[0]
            out[f"ExtCERNN{tag}{w}"] = signed(value, 2)

    peaks = pd.read_csv(output_dir / "sample_comparison_peaks.csv", index_col=0).iloc[:, 0]
    out["ExtPeakModel"] = str(peaks.index[0])
    out["ExtPeakValue"] = f"{peaks.iloc[0]:,.0f}"
    out["ExtNPeakOverHundred"] = f"{(peaks > 100).sum()}"

    sharpe = pd.read_csv(output_dir / "table6_sharpe_ext.csv", index_col=0)
    higher = (sharpe["fwd_rec"] > sharpe["fwd_exp"]).sum() + (sharpe["macro_rec"] > sharpe["macro_exp"]).sum()
    out["ExtNSharpeRecHigher"] = f"{higher}"
    out["ExtNSharpeCells"] = f"{2 * len(sharpe)}"

    paper_end = pd.Period(SAMPLES["paper"]["end"], "M")
    out["ExtPostStart"] = ym(paper_end + 1)
    out["ExtLastOrigin"] = ym(SAMPLES["extended"]["end"])
    out.update(drawdown_numbers(output_dir))
    return out


def drawdown_numbers(output_dir=OUTPUT_DIR):
    """Macros for the 2022 bond drawdown (``drawdown_2022.py``): window F,
    origins 2021:01 to 2022:11 of the extended sample, against window D
    (2018:01 to 2024:12). ``One``/``Two`` are Tables R1/R2, as above."""
    from drawdown_2022 import DRAWDOWN

    facts = pd.read_csv(output_dir / "drawdown_2022_summary.csv", index_col=0)["value"]

    def num(key):
        return float(facts[key])

    out = {
        "DDStart": ym(DRAWDOWN[0]),
        "DDEnd": ym(DRAWDOWN[1]),
        "DDOrigins": f"{int(num('origins F'))}",
        "DDOriginSharePct": f"{100 * num('origins F') / num('origins extended OOS'):.0f}",
        "DDRealTwo": signed(num("realized mean xr2 F"), 1),
        "DDRealFive": signed(num("realized mean xr5 F"), 1),
        "DDRealTen": signed(num("realized mean xr10 F"), 1),
        "DDRealEW": signed(num("realized mean EW F"), 1),
        "DDRealTenAll": signed(num("realized mean xr10 extended OOS"), 1),
        "DDMinTen": signed(num("realized min xr10 F"), 1),
        "DDMinTenOrigin": ym(facts["realized min xr10 F origin"]),
        "DDBenchTen": signed(num("benchmark mean xr10 F"), 1),
        "DDSSEShareTenPct": f"{100 * num('benchmark SSE share xr10 F'):.0f}",
        "DDSSEShareEWPct": f"{100 * num('benchmark SSE share EW F'):.0f}",
        "DDWorstStart": ym(facts["worst window xr10 start"]),
        "DDWorstMean": signed(num("worst window xr10 mean"), 1),
    }
    for table, tag in (("R1", "One"), ("R2", "Two")):
        out[f"DD{tag}Models"] = f"{int(num(f'models {table}'))}"
        for w in ("D", "F"):
            out[f"DD{tag}Positive{w}"] = f"{int(num(f'positive {table} {w}'))}"
        out[f"DD{tag}NegMean"] = f"{int(num(f'negative mean forecast xr10 {table} F'))}"
        models = facts.get(f"negative mean forecast xr10 {table} F models")
        out[f"DD{tag}NegMeanModels"] = "" if pd.isna(models) else str(models)
        out[f"DD{tag}BelowBench"] = f"{int(num(f'below benchmark mean forecast xr10 {table} F'))}"
        out[f"DD{tag}BetterThanD"] = f"{int(num(f'EW F above D {table}'))}"
        out[f"DD{tag}Best"] = str(facts[f"best {table} F"])
        out[f"DD{tag}BestEW"] = signed(num(f"best EW {table} F"), 1)

    ranked = pd.read_csv(output_dir / "drawdown_2022_r2oos.csv", index_col=[0, 1])
    for tag, model in (("NNFwd", "NNavgEW_fwd"), ("NNMacro", "NNavgEW_macro"), ("CP", "PCA10_fwd")):
        row = ranked.xs(model, level="model").iloc[0]
        out[f"DD{tag}EW"] = signed(row["EW_F"], 1)
        out[f"DD{tag}EWD"] = signed(row["EW_D"], 1)
        out[f"DD{tag}MeanTen"] = signed(row["mean_forecast_xr10_F"], 1)

    cer = pd.read_csv(output_dir / "drawdown_2022_cer.csv")
    ten = cer[(cer["assets"] == "10y") & (cer["row"] == "NN model averaged EW")]
    for tag, key in (("Fwd", "fwd"), ("Macro", "macro")):
        for w in ("D", "F"):
            value = ten[(ten["forecasts"] == key) & (ten["window"] == w)]["cer"].iloc[0]
            out[f"DDCERNN{tag}{w}"] = signed(value, 2)
    return out


def stress_numbers(output_dir, suffix, prefix):
    """Macros for Test 2 (#15) on one sample.

    Args:
        output_dir (Path): Where ``calc_stress_regression.py`` wrote its tables.
        suffix (str): ``""`` for the paper sample, ``"_ext"`` for the extension.
        prefix (str): Start of every macro name, e.g. ``"Stress"``.

    Returns:
        dict: Macro name -> text.
    """
    out = {}
    scores = pd.read_csv(output_dir / f"stress_regression_r2oos{suffix}.csv", index_col=[0, 1])
    coefs = pd.read_csv(output_dir / f"stress_regression_coefficients{suffix}.csv", index_col=[0, 1])
    rows = {"Main": ("Main", 0), "MainThree": ("Main", 1), "Nber": ("Beyond recessions", 0),
            "NberThree": ("Beyond recessions", 1), "BaaAaa": ("Robustness", 0)}
    for name, (group, i) in rows.items():
        score, coef = scores.loc[group].iloc[i], coefs.loc[group].iloc[i]
        out[f"{prefix}Gamma{name}"] = signed(coef["flag coef (pp)"])
        out[f"{prefix}CWp{name}"] = f"{score['Clark-West p']:.2f}"
        out[f"{prefix}RtwoVsNull{name}"] = signed(score["R2 vs. null"])
    for name, i in (("Main", 0), ("MainThree", 1)):
        out[f"{prefix}NullRtwoHM{name}"] = signed(scores.loc["Main"].iloc[i]["null R2 vs. HM"], 1)
    grid = coefs.loc["Sensitivity grid", "flag coef (pp)"]
    out[f"{prefix}GammaGridMax"] = signed(grid.max())
    out[f"{prefix}GammaGridMin"] = signed(grid.min())
    out[f"{prefix}NGridNegative"] = f"{(grid < 0).sum()}"
    out[f"{prefix}NGrid"] = f"{len(grid)}"
    out[f"{prefix}MinCWp"] = f"{scores['Clark-West p'].min():.2f}"
    out[f"{prefix}NComparisons"] = f"{len(scores)}"
    out[f"{prefix}NMonths"] = f"{int(scores['months'].iloc[0])}"
    return out


def regime_numbers(output_dir, suffix, prefix, matched=False):
    """Macros for Test 1 (#14) on one sample, equal-weighted portfolio.

    Args:
        output_dir (Path): Where ``calc_crisis_regimes.py`` wrote its tables.
        suffix (str): ``""`` for the paper sample, ``"_ext"`` for the extension.
        prefix (str): Start of every macro name, e.g. ``"Regime"``.
        matched (bool): Read the matched-information robustness tables
            (forward-rate-only networks against PCA(10)) instead of the
            pre-registered pair.

    Returns:
        dict: Macro name -> text. ``Gap`` is the network combination's R2OOS
            minus the linear benchmark's, in percentage points.
    """
    from calc_crisis_regimes import MAIN_SPLIT, MATCHED_MODELS, MODELS, SPLITS

    nn, linear = MATCHED_MODELS if matched else MODELS
    r2_name, drop_name = (("crisis_regime_matched", "crisis_regime_drop_one_matched") if matched
                          else ("crisis_regime_r2oos", "crisis_regime_drop_one"))
    table = pd.read_csv(output_dir / f"{r2_name}{suffix}.csv", index_col=[0, 1, 2])
    out = {}
    for split_name, column in (("", MAIN_SPLIT), ("Vix", "vix_stress_flag"), ("Safe", "safe_haven_regime")):
        split = table.loc[SPLITS[column]]
        for regime in ("Stress", "Normal"):
            nn_r2, linear_r2 = split.loc[(regime, nn), "EW"], split.loc[(regime, linear), "EW"]
            out[f"{prefix}{split_name}Gap{regime}"] = signed(nn_r2 - linear_r2, 1)
            if split_name:
                out[f"{prefix}{split_name}NN{regime}"] = signed(nn_r2, 1)
            else:
                out[f"{prefix}NN{regime}"] = signed(nn_r2, 1)
                out[f"{prefix}Lin{regime}"] = signed(linear_r2, 1)
                out[f"{prefix}N{regime}"] = f"{int(split.loc[(regime, nn), 'months'])}"
    out[f"{prefix}NRuns"] = f"{int(table.loc[(SPLITS[MAIN_SPLIT], 'Stress', nn), 'stress runs'])}"

    drop = pd.read_csv(output_dir / f"{drop_name}{suffix}.csv", index_col=0).iloc[1:]  # row 0: none dropped
    gap = drop[f"{nn} minus {linear}"]
    out[f"{prefix}DropGapMin"] = f"{gap.min():.0f}"
    out[f"{prefix}DropGapMax"] = f"{gap.max():.0f}"
    out[f"{prefix}DropNNMin"] = signed(drop[nn].min(), 1)
    out[f"{prefix}DropNNMax"] = signed(drop[nn].max(), 1)
    first, last = drop[nn].idxmax().split(" to ")  # e.g. "2020-03 to 2020-05" -> 2020:03--2020:05, as in the text
    out[f"{prefix}DropNNMaxRun"] = f"{first.replace('-', ':')}--{last.replace('-', ':')}"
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
        if not (k.isascii() and k.isalpha()):  # a control sequence holds letters only
            raise ValueError(f"LaTeX macro names hold letters only, got {k!r}")
        lines.append(rf"\newcommand{{\{k}}}{{{latex_escape(v)}}}")
    return "\n".join(lines) + "\n"


def main():
    nums = numbers()
    (OUTPUT_DIR / "report_numbers.tex").write_text(to_tex(nums))
    for k, v in nums.items():
        print(f"{k:28s} {v}")


if __name__ == "__main__":
    main()
