from __future__ import annotations

from pathlib import Path

import pytest

from venmo import config


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "c.toml"
    path.write_text(text)
    return path


def test_the_default_config_loads() -> None:
    cfg = config.load()
    assert cfg.lifetime.months == 12
    assert cfg.as_dict()["lifetime"]["month_days"] == 30


def test_a_missing_key_is_named(tmp_path: Path) -> None:
    text = config.CONFIG_FILE.read_text().replace("month_days = 30\n", "")
    with pytest.raises(config.ConfigError, match=r"missing \['month_days'\]"):
        config.load(_write(tmp_path, text))


def test_an_unknown_key_is_named(tmp_path: Path) -> None:
    text = config.CONFIG_FILE.read_text().replace("months = 12", "months = 12\nmonhts = 3")
    with pytest.raises(config.ConfigError, match="monhts"):
        config.load(_write(tmp_path, text))


def test_an_unknown_section_is_refused(tmp_path: Path) -> None:
    text = config.CONFIG_FILE.read_text() + "\n[extra]\nx = 1\n"
    with pytest.raises(config.ConfigError, match="unknown sections"):
        config.load(_write(tmp_path, text))


def test_a_wrong_type_is_refused(tmp_path: Path) -> None:
    text = config.CONFIG_FILE.read_text().replace("months = 12", 'months = "12"')
    with pytest.raises(config.ConfigError, match="wrong type"):
        config.load(_write(tmp_path, text))


def test_a_bool_is_not_an_int(tmp_path: Path) -> None:
    text = config.CONFIG_FILE.read_text().replace("seed = 2026", "seed = true")
    with pytest.raises(config.ConfigError, match="wrong type"):
        config.load(_write(tmp_path, text))


def test_an_impossible_value_is_refused(tmp_path: Path) -> None:
    text = config.CONFIG_FILE.read_text().replace("months = 12", "months = 1")
    with pytest.raises(config.ConfigError, match="months must be"):
        config.load(_write(tmp_path, text))


def test_bad_toml_names_the_file(tmp_path: Path) -> None:
    with pytest.raises(config.ConfigError, match="isn't valid TOML"):
        config.load(_write(tmp_path, "[run\nseed = 1"))


def test_overrides_are_checked() -> None:
    cfg = config.load()
    assert cfg.with_overrides("lifetime", months=8).lifetime.months == 8
    with pytest.raises(config.ConfigError, match=r"points must be"):
        cfg.with_overrides("lifetime", months=6)  # fewer prediction points than [truth] uses
    with pytest.raises(config.ConfigError, match="months must be"):
        cfg.with_overrides("lifetime", months=0)
    with pytest.raises(config.ConfigError, match="unknown"):
        cfg.with_overrides("lifetime", weeks=2)
    with pytest.raises(config.ConfigError, match="unknown section"):
        cfg.with_overrides("nope", x=1)
    with pytest.raises(config.ConfigError, match="wrong type"):
        cfg.with_overrides("run", seed=1.5)


def test_a_value_where_a_section_belongs_is_refused(tmp_path: Path) -> None:
    text = config.CONFIG_FILE.read_text().replace("[run]\nseed = 2026", "run = 5")
    with pytest.raises(config.ConfigError, match="must be a section"):
        config.load(_write(tmp_path, text))


@pytest.mark.parametrize(
    ("section", "values", "message"),
    [
        ("model", {"folds": 1}, "folds"),
        ("model", {"bootstrap": 10}, "bootstrap"),
        ("model", {"hgb_learning_rate": 0.0}, "learning_rate"),
        ("model", {"hgb_max_leaf_nodes": 1}, "hgb sizes"),
        ("truth", {"seeds": 1}, "seeds"),
        ("truth", {"levels": [0.5, 1.0]}, "levels"),
        ("truth", {"points": 0}, "points"),
    ],
)
def test_model_and_truth_settings_are_checked(
    section: str, values: dict[str, object], message: str
) -> None:
    with pytest.raises(config.ConfigError, match=message):
        config.load().with_overrides(section, **values)
