"""Settings: read from configs/default.toml into typed, frozen objects.

The TOML file is the single source of truth. Loading checks every key, its
type and its range, so a typo or an impossible value fails at start-up
instead of halfway through a run. Overrides go through the same checks.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, fields, replace
from datetime import date
from pathlib import Path
from typing import Any, get_type_hints

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# environment overrides, for CI's smoke run and for trying small settings without
# touching the saved results under data/
CONFIG_FILE = Path(os.environ.get("VENMO_CONFIG", PROJECT_ROOT / "configs" / "default.toml"))
DATA_DIR = Path(os.environ.get("VENMO_DATA_DIR", PROJECT_ROOT / "data"))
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
class SynthConfig:
    """How the synthetic data is made; synth/generator.py explains each step."""

    scale: float
    full_users: int
    start: str
    days: int
    adoption_growth: float
    activity_median: float
    activity_sigma: float
    lifetime_median_days: float
    lifetime_sigma: float
    lifetime_activity_link: float
    influence: float
    community_size_median: float
    community_size_sigma: float
    degree_median: float
    degree_sigma: float
    degree_activity_link: float
    within_community: float
    triadic_closure: float
    category_weights: tuple[float, ...]
    community_taste_concentration: float
    user_taste_concentration: float
    homophily: float
    uncategorized_share: float
    uncategorized_emoji_share: float
    unlisted_share: float
    emoji_only_share: float
    mixed_share: float
    emoji_use: tuple[float, ...]
    second_category_share: float
    celebration_share: float
    emoji_zipf: tuple[float, ...]
    charge_share: float
    business_share: float


@dataclass(frozen=True)
class ModelConfig:
    """Q4: models and their evaluation."""

    folds: int
    bootstrap: int
    oracle_replicates: int
    glm_alpha: float
    hgb_learning_rate: float
    hgb_max_iter: int
    hgb_max_leaf_nodes: int
    hgb_min_samples_leaf: int


@dataclass(frozen=True)
class TruthConfig:
    """Q5: recovering the planted influence."""

    scale: float
    seeds: int
    levels: tuple[float, ...]
    points: int


@dataclass(frozen=True)
class Config:
    run: RunConfig
    lifetime: LifetimeConfig
    synth: SynthConfig
    model: ModelConfig
    truth: TruthConfig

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


def _valid_date(text: str) -> bool:
    try:
        date.fromisoformat(text)
    except ValueError:
        return False
    return True


def _check_ranges(cfg: Config) -> None:
    life, s, m, tr = cfg.lifetime, cfg.synth, cfg.model, cfg.truth
    shares = [
        s.within_community,
        s.triadic_closure,
        s.homophily,
        s.uncategorized_share,
        s.uncategorized_emoji_share,
        s.unlisted_share,
        s.emoji_only_share,
        s.mixed_share,
        s.second_category_share,
        s.celebration_share,
        s.charge_share,
        s.business_share,
    ]
    problems = [
        msg
        for bad, msg in [
            (not 0 <= cfg.run.seed < 2**32, "[run] seed must be in [0, 2**32)"),
            (not 7 <= life.month_days <= 31, "[lifetime] month_days must be 7 to 31"),
            (not 2 <= life.months <= 36, "[lifetime] months must be 2 to 36"),
            (not 0 < s.scale <= 1, "[synth] scale must be in (0, 1]"),
            (s.full_users < 1000, "[synth] full_users must be at least 1000"),
            (not _valid_date(s.start), "[synth] start must be a date (YYYY-MM-DD)"),
            (
                s.days < 2 * life.months * life.month_days,
                "[synth] days must cover at least two lifetimes",
            ),
            (
                min(s.activity_median, s.lifetime_median_days, s.degree_median) <= 0,
                "[synth] medians must be positive",
            ),
            (
                min(s.activity_sigma, s.lifetime_sigma, s.degree_sigma, s.community_size_sigma) < 0,
                "[synth] sigmas can't be negative",
            ),
            (s.community_size_median < 2, "[synth] community_size_median must be at least 2"),
            (
                not all(-1 < x < 1 for x in (s.lifetime_activity_link, s.degree_activity_link)),
                "[synth] links must be in (-1, 1)",
            ),
            (not all(0 <= x <= 1 for x in shares), "[synth] shares must be in [0, 1]"),
            (s.emoji_only_share + s.mixed_share > 1, "[synth] emoji_only + mixed can't exceed 1"),
            (
                len(s.category_weights) != 9 or min(s.category_weights) <= 0,
                "[synth] category_weights needs 9 positive weights",
            ),
            (
                min(s.community_taste_concentration, s.user_taste_concentration) <= 0,
                "[synth] taste concentrations must be positive",
            ),
            (
                len(s.emoji_zipf) != 9 or min(s.emoji_zipf) < 0,
                "[synth] emoji_zipf needs 9 non-negative exponents",
            ),
            (
                len(s.emoji_use) != 9 or min(s.emoji_use) < 0,
                "[synth] emoji_use needs 9 non-negative multipliers",
            ),
            (
                (s.emoji_only_share + s.mixed_share) * max(s.emoji_use) > 1,
                "[synth] (emoji_only + mixed) x emoji_use can't exceed 1",
            ),
            (not 2 <= m.folds <= 20, "[model] folds must be 2 to 20"),
            (m.bootstrap < 100, "[model] bootstrap needs at least 100 resamples"),
            (m.oracle_replicates < 1, "[model] oracle_replicates must be at least 1"),
            (m.glm_alpha < 0, "[model] glm_alpha can't be negative"),
            (not 0 < m.hgb_learning_rate <= 1, "[model] hgb_learning_rate must be in (0, 1]"),
            (
                min(m.hgb_max_iter, m.hgb_max_leaf_nodes - 1, m.hgb_min_samples_leaf) < 1,
                "[model] hgb sizes must be positive (max_leaf_nodes at least 2)",
            ),
            (not 0 < tr.scale <= 1, "[truth] scale must be in (0, 1]"),
            (tr.seeds < 2, "[truth] seeds must be at least 2"),
            (
                len(tr.levels) < 3 or 0.0 not in tr.levels or min(tr.levels) < 0,
                "[truth] levels need 0 and at least two positive levels",
            ),
            (not 1 <= tr.points <= life.months - 1, "[truth] points must be 1 to months - 1"),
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
