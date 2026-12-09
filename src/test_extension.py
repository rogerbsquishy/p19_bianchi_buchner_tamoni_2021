"""Tests for the post-publication extension (``--BBT_SAMPLE=extended``).

The extension must sit beside the paper replication, never over it: its files
carry an ``_ext`` suffix, and on the months both samples cover, its dataset
equals the paper's. All tests use synthetic data.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from build_bbt_dataset import build_dataset, dataset_files, monthly_yields
from compare_samples import (
    WINDOWS,
    origins_in,
    r2_latex,
    ranked_table,
    restrict,
    summarize,
)
from forecast_cache import manifest_matches
from forecast_oos import forecast_schedule
from paper_tables import COLS
from portfolio import diagnostics_latex, without_paper
from settings import SAMPLES, config
from test_bbt_replication import _fake_daily_gsw, _fake_fred_md


def test_sample_suffixes_are_distinct():
    suffixes = [s["suffix"] for s in SAMPLES.values()]
    assert len(set(suffixes)) == len(suffixes)
    assert SAMPLES["paper"]["suffix"] == ""  # the replication keeps its file names


def test_dataset_files_never_collide():
    paper = set(dataset_files(SAMPLES["paper"]["suffix"]).values())
    ext = set(dataset_files(SAMPLES["extended"]["suffix"]).values())
    assert paper.isdisjoint(ext)
    assert all(f.endswith("_ext.parquet") for f in ext)


def test_extended_window_ends_after_the_paper_window():
    paper, ext = (pd.Period(SAMPLES[k]["end"], "M") for k in ("paper", "extended"))
    assert ext > paper


def test_extended_dataset_equals_paper_dataset_on_the_overlap():
    raw, info = _fake_fred_md(end="2026-06-01")
    yields = monthly_yields(_fake_daily_gsw(end="2026-06-30"))
    paper = build_dataset(yields, raw, info, "1971-08", SAMPLES["paper"]["end"])
    ext = build_dataset(yields, raw, info, "1971-08", SAMPLES["extended"]["end"])
    for key in ("forwards", "excess_returns", "macro"):
        assert ext[key].loc[paper[key].index].equals(paper[key]), key
    assert len(ext["forwards"]) > len(paper["forwards"])


def test_extension_adds_forecast_origins_after_the_paper_window():
    def origins(sample):
        end = pd.Period(SAMPLES[sample]["end"], "M").to_timestamp(how="end")
        dates = pd.date_range("1971-08-31", end.normalize(), freq="ME")
        return dates[forecast_schedule(dates, "1989-01")[0]]

    paper, ext = origins("paper"), origins("extended")
    assert len(paper) == 348  # 1989-01 to 2017-12, as in the replication
    assert len(ext) == 432  # through 2024-12
    assert ext[: len(paper)].equals(paper)


def test_paper_cache_is_not_valid_for_the_extended_sample():
    paper_settings = {"BBT_SAMPLE_END": SAMPLES["paper"]["end"]}
    ext_settings = {"BBT_SAMPLE_END": SAMPLES["extended"]["end"]}
    assert manifest_matches({"settings": paper_settings}, paper_settings)
    assert not manifest_matches({"settings": paper_settings}, ext_settings)


# ----------------------------------------------------------------------------
# Extended-sample results and the comparison with the replication (#12)
# ----------------------------------------------------------------------------

MODELS = ["PCA10_fwd", "PCA5_fwd", "PCA3_fwd"]  # rows of Table 1/R1


def _scores(ew, pvalue=0.5):
    """(R2OOS, p-value) frames with the given EW R2OOS per model."""
    r2 = pd.DataFrame({c: ew for c in COLS}, index=MODELS)
    pv = pd.DataFrame({c: [pvalue] * len(MODELS) for c in COLS}, index=MODELS)
    return r2, pv


def test_windows_cover_the_replication_the_extension_and_its_parts():
    assert list(WINDOWS) == ["A", "B", "C", "D", "E"]
    assert WINDOWS["A"][0] == "paper"
    assert all(WINDOWS[w][0] == "extended" for w in "BCDE")
    # D starts the month after the paper's last origin; C ends on it
    assert WINDOWS["C"][2] == SAMPLES["paper"]["end"]
    assert pd.Period(WINDOWS["D"][1], "M") == pd.Period(SAMPLES["paper"]["end"], "M") + 1


def test_origins_in_cuts_and_excludes_by_month():
    idx = pd.date_range("2019-11-30", periods=16, freq="ME")  # 2019-11 .. 2021-02
    kept = origins_in(idx, "2020-01", "2021-01", ("2020-03", "2020-12"))
    assert [f"{d:%Y-%m}" for d in kept] == ["2020-01", "2020-02", "2021-01"]
    assert len(origins_in(idx)) == len(idx)  # no arguments keep everything


def test_restrict_narrows_the_origins_and_keeps_the_utilities():
    idx = pd.date_range("2015-01-31", periods=48, freq="ME")
    cache = {("m", "10y"): "utilities"}
    alloc = SimpleNamespace(oos=idx, _cache=cache)
    cut = restrict(alloc, "2016-01", "2017-12")
    assert len(cut.oos) == 24 and len(alloc.oos) == 48  # the original is untouched
    assert cut._cache is cache  # utilities are shared, not recomputed


def test_ranked_table_ranks_within_each_table_with_one_is_best():
    scores = {
        "A": _scores([-10.0, 5.0, 1.0]),
        "B": _scores([-3.0, -4.0, -9.0]),
    }
    ranked = ranked_table(scores)
    t1 = ranked.loc["Table 1/R1"]
    assert t1.loc["PCA5_fwd", "rank_A"] == 1 and t1.loc["PCA10_fwd", "rank_A"] == 3
    assert t1.loc["PCA10_fwd", "rank_B"] == 1 and t1.loc["PCA3_fwd", "rank_B"] == 3
    assert "Table 2/R2" not in ranked.index.get_level_values("table")  # no model of it


def test_ranked_table_skips_rows_a_window_lacks():
    r2, pv = _scores([1.0, 2.0, 3.0])
    scores = {"A": (r2, pv), "B": (r2.drop("PCA3_fwd"), pv.drop("PCA3_fwd"))}
    assert "PCA3_fwd" not in ranked_table(scores).index.get_level_values("model")


def test_summarize_counts_positive_and_significant_models_and_rank_agreement():
    scores = {
        "A": _scores([-10.0, 5.0, 1.0], pvalue=0.04),
        "B": _scores([-1.0, 2.0, 1.0], pvalue=0.04),
        "D": _scores([3.0, 1.0, 2.0], pvalue=0.5),
    }
    ranked = ranked_table(scores)
    origins = {w: pd.date_range("2000-01-31", periods=n, freq="ME") for w, n in zip("ABD", (6, 8, 3))}
    out = summarize(ranked, origins).loc["Table 1/R1"]
    assert out.loc["A", "positive"] == 2 and out.loc["A", "significant"] == 2
    assert out.loc["D", "positive"] == 3 and out.loc["D", "significant"] == 0  # p = 0.5
    assert out.loc["B", "origins"] == 8
    assert out.loc["A", "spearman_vs_A"] == pytest.approx(1.0)
    assert out.loc["D", "spearman_vs_A"] == pytest.approx(-1.0)  # fully reversed ranking
    assert out.loc["B", "best_model"] == "PCA (5 of 10 components)"


def test_r2_latex_rows_have_one_cell_per_window_and_rank():
    ranked = ranked_table({"A": _scores([-10.0, 5.0, 1.0]), "B": _scores([1.0, 2.0, 3.0])})
    tex = r2_latex(ranked, ["A", "B"])
    rows = [ln for ln in tex.splitlines() if ln.startswith(r"\quad")]
    assert len(rows) == 3
    assert all(ln.count("&") == 4 for ln in rows)  # label + 2 R2OOS + 2 ranks
    assert "^{" not in "".join(ln for ln in rows if "$-" in ln.split("&")[1])  # no star on a negative R2OOS


def test_extended_portfolio_tables_drop_the_published_values():
    frame = pd.DataFrame(
        {"10y_fwd": [1.0], "10y_fwd_paper": [0.5], "CER All, paper": [2.0], "CER All, paper rule": [3.0]}
    )
    assert list(without_paper(frame).columns) == ["10y_fwd", "CER All, paper rule"]


def test_diagnostics_table_has_no_paper_column_without_published_values():
    cols = {
        "weights at bounds, 10y (%)": 1.0,
        "weights at bounds, All (%)": 2.0,
        "median condition number, All": 3.0,
        "adjacent error corr.": 0.9,
        "CER All, paper rule": 0.1,
        "CER All, no bounds": 0.2,
        "CER All, diagonal covariance": 0.3,
    }
    ours = pd.DataFrame([cols], index=["Neural net, fwd rates"])
    with_paper = ours.assign(**{"CER All, paper": 9.9})
    tex_ext, tex_paper = diagnostics_latex(ours, "x"), diagnostics_latex(with_paper, "x")
    assert tex_ext.startswith(r"\begin{tabular}{l" + "r" * 7 + "}")
    assert tex_paper.startswith(r"\begin{tabular}{l" + "r" * 8 + "}")
    row = next(ln for ln in tex_ext.splitlines() if ln.startswith("Neural net"))
    assert row.count("&") == 7 and "9.9" not in tex_ext


CACHE = Path(config("MANUAL_DATA_DIR")) / "forecasts"


@pytest.mark.skipif(not (CACHE / "oos_forecasts_ext").exists(), reason="no extended cache")
@pytest.mark.parametrize("model", ["HistoricalMean", "Ridge_fwd", "PCA3_fwd"])
def test_extension_repeats_the_replication_for_linear_models_on_forward_rates(model):
    """The extension keeps the replication's months: a model that uses only forward
    rates and has no seed forecasts the same on them, so the comparison window C
    differs from A only through the macro panel and the network seeds."""
    paper = pd.read_parquet(CACHE / "oos_forecasts" / f"{model}.parquet").dropna(how="all")
    ext = pd.read_parquet(CACHE / "oos_forecasts_ext" / f"{model}.parquet").loc[paper.index]
    np.testing.assert_allclose(ext.to_numpy(), paper.to_numpy(), atol=1e-8)
