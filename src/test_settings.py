"""Tests for the configuration rules in settings.py.

Settings that change what is computed must come from settings.py (or an
explicit command-line flag), never from .env or the environment.
"""

import pytest

import settings
from settings import ANALYSIS_SETTINGS, config


def test_analysis_setting_in_environment_raises(monkeypatch):
    monkeypatch.setenv("BBT_SAMPLE_END", "2024-12")
    with pytest.raises(ValueError, match="must not be set in .env"):
        config("BBT_SAMPLE_END")


def test_end_date_in_environment_raises(monkeypatch):
    monkeypatch.setenv("END_DATE", "2026-01-01")
    with pytest.raises(ValueError, match="must not be set in .env"):
        config("END_DATE")


def test_analysis_settings_come_from_settings_py(monkeypatch):
    for name in ANALYSIS_SETTINGS:
        monkeypatch.delenv(name, raising=False)
    assert config("BBT_SAMPLE_END") == ANALYSIS_SETTINGS["BBT_SAMPLE_END"]
    assert config("BBT_NN_NMC", cast=int) == ANALYSIS_SETTINGS["BBT_NN_NMC"]


def test_command_line_overrides_analysis_setting(monkeypatch):
    monkeypatch.delenv("BBT_NO_LOOKAHEAD", raising=False)
    cli = {"BBT_NO_LOOKAHEAD": "False"}
    value = config(
        "BBT_NO_LOOKAHEAD", cast=lambda v: str(v).lower() == "true", cli_vars=cli
    )
    assert value is False


def test_operational_switch_may_come_from_environment(monkeypatch):
    monkeypatch.setenv("BBT_N_JOBS", "2")
    assert config("BBT_N_JOBS", default=-1, cast=int) == 2
    assert "BBT_N_JOBS" not in settings.NOT_FROM_ENV
