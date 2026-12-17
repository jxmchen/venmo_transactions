"""Datasets on disk: data/synthetic/<variant>/, with a checksum and the settings that made them.

A variant is the configured generator with some settings changed:
`main` as configured, and `no-influence` with the planted influence switched
off. Each dataset folder holds the public-looking transactions and, kept
apart, the truth behind them (true categories, users' hidden parameters, the
friendship network).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from . import config
from .synth import generator

PACKAGE_DIR = Path(__file__).resolve().parent
# The code that decides what a dataset contains: a dataset made by other code is stale.
GENERATOR_FILES = (
    *sorted((PACKAGE_DIR / "synth").glob("*.py")),
    PACKAGE_DIR / "dictionary.py",
    PACKAGE_DIR / "dictionary.toml",
)

VARIANTS: dict[str, dict[str, Any]] = {"main": {}, "no-influence": {"influence": 0.0}}

TRANSACTIONS_SCHEMA = pl.Schema(
    {  # type: ignore[arg-type]
        "user1": pl.Int64,
        "user2": pl.Int64,
        "datetime": pl.Datetime("us"),
        "description": pl.String,
        "transaction_type": pl.String,
        "is_business": pl.Boolean,
        "story_id": pl.Int64,
    }
)
TABLES = ("transactions", "true_categories", "users", "friendships")


class DataError(RuntimeError):
    """A dataset is missing, damaged, or was made with other settings."""


def variant_config(cfg: config.Config, variant: str) -> config.Config:
    if variant not in VARIANTS:
        raise DataError(f"unknown variant {variant!r}; choose from {sorted(VARIANTS)}")
    overrides = VARIANTS[variant]
    return cfg.with_overrides("synth", **overrides) if overrides else cfg


def dataset_dir(variant: str) -> Path:
    return config.DATA_DIR / "synthetic" / variant


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def generator_version() -> str:
    h = hashlib.sha256()
    for path in GENERATOR_FILES:
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


def _settings(cfg: config.Config) -> dict[str, Any]:
    return {"seed": cfg.run.seed, "synth": cfg.as_dict()["synth"], "generator": generator_version()}


def validate(transactions: pl.DataFrame) -> None:
    """The data contract: columns and types, and rules any real export would also meet."""
    if transactions.schema != TRANSACTIONS_SCHEMA:
        raise DataError(
            f"transactions have schema {transactions.schema}, not {TRANSACTIONS_SCHEMA}"
        )
    problems = []
    if transactions.null_count().sum_horizontal().item():
        problems.append("missing values")
    if (transactions["user1"] == transactions["user2"]).any():
        problems.append("payments to oneself")
    if transactions["story_id"].n_unique() != transactions.height:
        problems.append("repeated story ids")
    if not transactions["transaction_type"].is_in(["payment", "charge"]).all():
        problems.append("unknown transaction types")
    if problems:
        raise DataError("transactions break the contract: " + ", ".join(problems))


@dataclass(frozen=True)
class Saved:
    path: Path
    sha256: str
    rows: int


def generate(cfg: config.Config, variant: str) -> Saved:
    """Generates a variant and writes it atomically."""
    vcfg = variant_config(cfg, variant)
    ds = generator.generate(vcfg.synth, vcfg.run.seed)
    validate(ds.transactions)
    final = dataset_dir(variant)
    final.parent.mkdir(parents=True, exist_ok=True)
    _recover(final)
    tag = uuid.uuid4().hex[:8]
    tmp = final.with_name(f"{final.name}.part-{tag}")
    try:
        tmp.mkdir()
        for name in TABLES:
            getattr(ds, name).write_parquet(tmp / f"{name}.parquet")
        checksums = {name: sha256_of(tmp / f"{name}.parquet") for name in TABLES}
        info = {
            "variant": variant,
            "settings": _settings(vcfg),
            "sha256": checksums,
            "transactions_sha256": checksums["transactions"],
            "rows": ds.transactions.height,
        }
        (tmp / "meta.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    old = final.with_name(f"{final.name}.old-{tag}")
    if final.exists():
        final.rename(old)
    tmp.rename(final)
    shutil.rmtree(old, ignore_errors=True)
    return Saved(final, checksums["transactions"], ds.transactions.height)


def _recover(final: Path) -> None:
    """Undoes a swap a crash interrupted: puts back the old dataset, drops half-written ones."""
    for stray in final.parent.glob(f"{final.name}.old-*"):
        if final.exists():
            shutil.rmtree(stray, ignore_errors=True)
        else:
            stray.rename(final)
    for stray in final.parent.glob(f"{final.name}.part-*"):
        shutil.rmtree(stray, ignore_errors=True)


def meta(variant: str) -> dict[str, Any]:
    _recover(dataset_dir(variant))
    path = dataset_dir(variant) / "meta.json"
    if not path.exists():
        raise DataError(f"no {variant} dataset: run `uv run venmo generate`")
    result: dict[str, Any] = json.loads(path.read_text())
    return result


def load(cfg: config.Config, variant: str = "main", table: str = "transactions") -> pl.DataFrame:
    """Reads a table, after checking the dataset matches the current settings and checksum."""
    if table not in TABLES:
        raise DataError(f"unknown table {table!r}")
    info = meta(variant)
    if info["settings"] != _settings(variant_config(cfg, variant)):
        raise DataError(
            f"the {variant} dataset was made with other settings: run `uv run venmo generate`"
        )
    path = dataset_dir(variant) / f"{table}.parquet"
    if sha256_of(path) != info["sha256"][table]:
        raise DataError(f"the {variant} {table} file has changed since it was generated")
    df = pl.read_parquet(path)
    if table == "transactions":
        validate(df)
    return df
