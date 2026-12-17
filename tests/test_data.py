from __future__ import annotations

from datetime import datetime

import polars as pl
import pytest

from venmo import config, data


def test_generate_then_load(small_cfg: config.Config) -> None:
    out = data.generate(small_cfg, "main")
    assert out.rows > 1000
    df = data.load(small_cfg, "main")
    assert df.schema == data.TRANSACTIONS_SCHEMA
    assert data.meta("main")["transactions_sha256"] == out.sha256
    users = data.load(small_cfg, "main", "users")
    assert "activity_eff" in users.columns


def test_other_settings_refuse_the_dataset(small_cfg: config.Config) -> None:
    data.generate(small_cfg, "main")
    other = small_cfg.with_overrides("run", seed=small_cfg.run.seed + 1)
    with pytest.raises(data.DataError, match="other settings"):
        data.load(other, "main")


def test_a_changed_file_is_detected(small_cfg: config.Config) -> None:
    out = data.generate(small_cfg, "main")
    df = pl.read_parquet(out.path / "transactions.parquet").head(10)
    df.write_parquet(out.path / "transactions.parquet")
    with pytest.raises(data.DataError, match="has changed"):
        data.load(small_cfg, "main")


def test_every_table_is_checked(small_cfg: config.Config) -> None:
    out = data.generate(small_cfg, "main")
    f = pl.read_parquet(out.path / "friendships.parquet").head(10)
    f.write_parquet(out.path / "friendships.parquet")
    data.load(small_cfg, "main")  # transactions are untouched
    with pytest.raises(data.DataError, match="friendships file has changed"):
        data.load(small_cfg, "main", "friendships")


def test_a_dataset_from_other_generator_code_is_refused(
    small_cfg: config.Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    data.generate(small_cfg, "main")
    monkeypatch.setattr(data, "generator_version", lambda: "0" * 16)
    with pytest.raises(data.DataError, match="other settings"):
        data.load(small_cfg, "main")


def test_an_interrupted_swap_is_recovered(small_cfg: config.Config) -> None:
    out = data.generate(small_cfg, "main")
    old = out.path.with_name("main.old-deadbeef")
    out.path.rename(old)  # crash after moving the old dataset aside
    (out.path.with_name("main.part-cafe")).mkdir()
    assert data.load(small_cfg, "main").height == out.rows
    assert not old.exists()
    assert not out.path.with_name("main.part-cafe").exists()


def test_missing_data_says_how_to_make_it(small_cfg: config.Config) -> None:
    with pytest.raises(data.DataError, match="venmo generate"):
        data.load(small_cfg, "no-influence")


def test_the_no_influence_variant_switches_influence_off(small_cfg: config.Config) -> None:
    assert data.variant_config(small_cfg, "no-influence").synth.influence == 0
    assert data.variant_config(small_cfg, "main") == small_cfg
    with pytest.raises(data.DataError, match="unknown variant"):
        data.variant_config(small_cfg, "nope")


def _row(**over: object) -> dict[str, object]:
    row: dict[str, object] = {
        "user1": 1,
        "user2": 2,
        "datetime": datetime(2016, 1, 1),
        "description": "pizza",
        "transaction_type": "payment",
        "is_business": False,
        "story_id": 1,
    }
    return row | over


def test_the_contract_catches_broken_rows() -> None:
    good = pl.DataFrame([_row()], schema=data.TRANSACTIONS_SCHEMA)
    data.validate(good)
    for bad, message in [
        (_row(user2=1), "oneself"),
        (_row(transaction_type="gift"), "unknown transaction types"),
        (_row(description=None), "missing values"),
    ]:
        with pytest.raises(data.DataError, match=message):
            data.validate(pl.DataFrame([bad], schema=data.TRANSACTIONS_SCHEMA))
    twice = pl.DataFrame([_row(), _row(user1=3)], schema=data.TRANSACTIONS_SCHEMA)
    with pytest.raises(data.DataError, match="repeated story ids"):
        data.validate(twice)
    with pytest.raises(data.DataError, match="schema"):
        data.validate(good.drop("story_id"))
