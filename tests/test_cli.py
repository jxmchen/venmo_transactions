from __future__ import annotations

import json
from pathlib import Path

import pytest

from venmo import cli


def test_config_prints_the_resolved_settings(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["config"]) == 0
    assert json.loads(capsys.readouterr().out)["lifetime"]["months"] == 12


def test_a_bad_config_is_a_clean_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "c.toml"
    bad.write_text("[run]\nseed = 1\n")
    assert cli.main(["--config", str(bad), "config"]) == 1
    assert "missing the [lifetime] section" in capsys.readouterr().err


def test_every_pipeline_stage_is_a_command() -> None:
    assert set(cli.PIPELINE) <= set(cli.STAGES)


def test_a_folder_as_config_is_a_clean_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["--config", str(tmp_path), "config"]) == 1
    assert capsys.readouterr().err.startswith("error:")


def test_generate_makes_both_variants_and_checks_calibration(
    small_config_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["--config", str(small_config_file), "generate"]) == 0
    out = capsys.readouterr().out
    assert "main:" in out
    assert "no-influence:" in out
    assert "calibration:" in out


def test_categorize_and_describe_run_end_to_end(
    small_config_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from venmo import config, store

    args = ["--config", str(small_config_file)]
    assert cli.main([*args, "generate", "--variant", "main"]) == 0
    assert cli.main([*args, "describe"]) == 1  # nothing categorized yet
    assert "error:" in capsys.readouterr().err
    assert cli.main([*args, "categorize", "--variant", "main"]) == 0
    assert cli.main([*args, "describe"]) == 0
    assert "consistency check" in capsys.readouterr().out
    r = store.load("describe", config.load(small_config_file))
    assert {"profile_by_month", "activity_by_month", "confusion"} <= set(r.tables)
    assert 0 < r.facts["eligible_users"] < r.facts["users"]
    assert cli.main([*args, "network"]) == 0
    assert "communities" in capsys.readouterr().out
    n = store.load("network", config.load(small_config_file))
    assert {"degree_distribution", "homophily", "ego_nodes", "ego_edges"} <= set(n.tables)
    assert 0 < n.facts["community_agreement"]["nmi"] <= 1
