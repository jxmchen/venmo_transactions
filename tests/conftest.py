"""Shared fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from venmo import config


@pytest.fixture(autouse=True)
def _outputs_in_tmp(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Run records, data and saved results from tests never land in the project's data/."""
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path_factory.mktemp("runs"))
    monkeypatch.setattr(config, "DATA_DIR", tmp_path_factory.mktemp("data"))


SMALL_SCALE = 0.004  # about 18,000 users: fast, still a real network


@pytest.fixture(scope="session")
def small_cfg() -> config.Config:
    return config.load().with_overrides("synth", scale=SMALL_SCALE)


@pytest.fixture
def small_config_file(tmp_path: Path) -> Path:
    """The default config at the small scale, as a file for the CLI's --config."""
    text = config.CONFIG_FILE.read_text()
    assert "scale = 0.05\n" in text
    path = tmp_path / "small.toml"
    path.write_text(text.replace("scale = 0.05\n", f"scale = {SMALL_SCALE}\n"))
    return path
