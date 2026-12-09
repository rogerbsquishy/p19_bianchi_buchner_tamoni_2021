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


def _config_with_flags(*flags, names=("BBT_SAMPLE_END", "BBT_SAMPLE_SUFFIX")):
    """Read settings in a fresh interpreter, as ``--BBT_SAMPLE=...`` would."""
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "from settings import config; "
        f"print(*[config(n) for n in {list(names)!r}], sep='|')"
    )
    return subprocess.run(
        [sys.executable, "-c", code, *flags],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
    )


def test_default_sample_is_the_paper_window(monkeypatch):
    monkeypatch.delenv("BBT_SAMPLE", raising=False)
    assert config("BBT_SAMPLE") == "paper"
    assert config("BBT_SAMPLE_SUFFIX") == ""
    assert config("BBT_SAMPLE_END") == "2017-12"


def test_extended_sample_from_command_line():
    out = _config_with_flags("--BBT_SAMPLE=extended")
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "2024-12|_ext"


def test_unknown_sample_is_rejected():
    out = _config_with_flags("--BBT_SAMPLE=nonsense")
    assert out.returncode != 0
    assert "BBT_SAMPLE must be one of" in out.stderr


@pytest.mark.parametrize("name", ["BBT_SAMPLE", "BBT_SAMPLE_SUFFIX"])
def test_sample_settings_must_not_come_from_environment(monkeypatch, name):
    monkeypatch.setenv(name, "extended")
    with pytest.raises(ValueError, match="must not be set in .env"):
        config(name)


def test_requirements_txt_lists_the_pyproject_packages():
    """requirements.txt (the pip fallback) and pyproject.toml (uv) agree."""
    import re
    import tomllib
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text())

    def name(requirement):
        return re.split(r"[<>=!~;\[ ]", requirement.strip(), maxsplit=1)[0].lower()

    expected = {name(r) for r in project["project"]["dependencies"]}
    expected |= {name(r) for r in project["dependency-groups"]["dev"]}
    listed = {
        name(line)
        for line in (root / "requirements.txt").read_text().splitlines()
        if line.strip() and not line.lstrip().startswith(("#", "-"))
    }
    assert listed == expected
