"""Settings: read from configs/default.toml into typed, frozen objects.

The TOML file is the single source of truth. Loading checks every key, its
type and its range, so a typo or an impossible value fails at start-up
instead of halfway through a run. Overrides go through the same checks.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, get_type_hints

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = PROJECT_ROOT / "configs" / "default.toml"
DATA_DIR = PROJECT_ROOT / "data"
RUNS_DIR = DATA_DIR / "runs"
DOCS_DIR = PROJECT_ROOT / "docs"


class ConfigError(ValueError):
    """The settings file is missing a key, has a wrong type, or an impossible value."""


@dataclass(frozen=True)
class RunConfig:
    seed: int


@dataclass(frozen=True)
class LifetimeConfig:
    # a lifetime month is this many days from the user's first transaction
    month_days: int
    # the horizon: activity is counted over this many lifetime months
    months: int


@dataclass(frozen=True)
class Config:
    run: RunConfig
    lifetime: LifetimeConfig

    def with_overrides(self, section: str, **values: Any) -> Config:
        """A checked copy with some values in one section replaced."""
        names = {f.name for f in fields(self)}
        if section not in names:
            raise ConfigError(f"unknown section [{section}]")
        current = getattr(self, section)
        cls = type(current)
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ConfigError(f"unknown [{section}] settings: {sorted(unknown)}")
        for name, value in values.items():
            _check_type(cls, section, name, value)
        converted = {k: _convert(cls, k, v) for k, v in values.items()}
        cfg = replace(self, **{section: replace(current, **converted)})
        _check_ranges(cfg)
        return cfg

    def as_dict(self) -> dict[str, dict[str, Any]]:
        return {
            section.name: {
                f.name: _plain(getattr(getattr(self, section.name), f.name))
                for f in fields(getattr(self, section.name))
            }
            for section in fields(self)
        }


def _plain(value: Any) -> Any:
    return list(value) if isinstance(value, tuple) else value


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _check_type(cls: type, section: str, name: str, value: Any) -> None:
    hint = get_type_hints(cls)[name]
    ok: bool
    if hint is bool:
        ok = isinstance(value, bool)
    elif hint is int:
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif hint is float:
        ok = _is_number(value)
    elif hint is str:
        ok = isinstance(value, str)
    elif hint == tuple[float, ...]:
        ok = isinstance(value, list | tuple) and all(_is_number(v) for v in value)
    elif hint == tuple[str, ...]:
        ok = isinstance(value, list | tuple) and all(isinstance(v, str) for v in value)
    else:  # pragma: no cover - a new field type needs a rule here
        raise TypeError(f"no type rule for {hint}")
    if not ok:
        raise ConfigError(f"[{section}] {name} = {value!r} has the wrong type ({hint})")


def _convert(cls: type, name: str, value: Any) -> Any:
    hint = get_type_hints(cls)[name]
    if hint is float:
        return float(value)
    if hint == tuple[float, ...]:
        return tuple(float(v) for v in value)
    if hint == tuple[str, ...]:
        return tuple(value)
    return value


def _section(cls: type, raw: dict[str, Any], name: str) -> Any:
    if name not in raw:
        raise ConfigError(f"config is missing the [{name}] section")
    values = raw[name]
    if not isinstance(values, dict):
        raise ConfigError(f"[{name}] must be a section, not {values!r}")
    expected = {f.name for f in fields(cls)}
    missing, extra = expected - set(values), set(values) - expected
    if missing or extra:
        raise ConfigError(f"[{name}]: missing {sorted(missing)}, unknown {sorted(extra)}")
    for key, value in values.items():
        _check_type(cls, name, key, value)
    return cls(**{k: _convert(cls, k, v) for k, v in values.items()})


def _check_ranges(cfg: Config) -> None:
    life = cfg.lifetime
    problems = [
        msg
        for bad, msg in [
            (not 0 <= cfg.run.seed < 2**32, "[run] seed must be in [0, 2**32)"),
            (not 7 <= life.month_days <= 31, "[lifetime] month_days must be 7 to 31"),
            (not 2 <= life.months <= 36, "[lifetime] months must be 2 to 36"),
        ]
        if bad
    ]
    if problems:
        raise ConfigError("implausible settings: " + "; ".join(problems))


def load(path: Path = CONFIG_FILE) -> Config:
    try:
        with path.open("rb") as f:
            raw = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path} isn't valid TOML: {e}") from e
    sections = {f.name: get_type_hints(Config)[f.name] for f in fields(Config)}
    extra = set(raw) - set(sections)
    if extra:
        raise ConfigError(f"unknown sections: {sorted(extra)}")
    cfg = Config(**{name: _section(cls, raw, name) for name, cls in sections.items()})
    _check_ranges(cfg)
    return cfg
