"""Tests for the post-publication extension (``--BBT_SAMPLE=extended``).

The extension must sit beside the paper replication, never over it: its files
carry an ``_ext`` suffix, and on the months both samples cover, its dataset
equals the paper's. All tests use synthetic data.
"""

import pandas as pd
import pytest

from build_bbt_dataset import build_dataset, dataset_files, monthly_yields
from forecast_cache import manifest_matches
from forecast_oos import forecast_schedule
from settings import SAMPLES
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
