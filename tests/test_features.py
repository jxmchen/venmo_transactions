from __future__ import annotations

import itertools
from datetime import date, datetime, timedelta

import polars as pl
import pytest

from venmo import config, data, features

D0 = date(2016, 1, 1)
CFG = config.load().lifetime
KEYS = ("food", "cash")


def _data(rows: list[tuple[int, int, int, str]]) -> tuple[pl.DataFrame, pl.DataFrame]:
    t = pl.DataFrame(
        {
            "user1": [r[0] for r in rows],
            "user2": [r[1] for r in rows],
            "datetime": [
                datetime.combine(D0 + timedelta(days=r[2]), datetime.min.time()) for r in rows
            ],
            "description": ["x"] * len(rows),
            "transaction_type": ["payment"] * len(rows),
            "is_business": [False] * len(rows),
            "story_id": list(range(1, len(rows) + 1)),
        },
        schema=data.TRANSACTIONS_SCHEMA,
    )
    c = pl.DataFrame({"story_id": t["story_id"], "category": [r[3] for r in rows]})
    return t, c


STORY = [
    (1, 2, 0, "food"),
    (1, 2, 5, "none"),
    (3, 1, 40, "cash"),  # user 1, month 1
    (1, 3, 200, "food"),  # user 1, month 6
    (9, 8, 700, "none"),  # keeps the data running long enough
]


def _frame() -> pl.DataFrame:
    t, c = _data(STORY)
    return features.build(t, c, KEYS, CFG, seed=1)


def test_history_features_at_each_point() -> None:
    f = _frame().filter(pl.col("user") == 1).sort("t")
    assert f.height == CFG.months - 1
    r0, r1 = f.row(0, named=True), f.row(1, named=True)
    assert (r0["payments_so_far"], r0["active_days"], r0["days_since_last"]) == (2, 2, 24)
    assert r0["payments_per_day"] == pytest.approx(2 / 30)
    assert r0["share_cash"] == 0.0  # food is the reference: no share_food column
    assert "share_food" not in f.columns
    assert r0["share_uncategorized"] == 0.5
    assert r0["no_categorized"] == 0
    assert r0["target"] == 2  # days 40 and 200
    assert (r1["payments_month_t"], r1["share_cash"], r1["days_since_last"]) == (1, 0.5, 19)
    assert f.filter(pl.col("t") == 6)["target"].item() == 0


def test_features_never_see_the_future() -> None:
    base = _frame()
    # the day after t = 0's cutoff (day 29): nothing at t = 0 may change
    t, c = _data([*STORY, (1, 2, 30, "cash"), (4, 2, 30, "food"), (2, 5, 30, "food")])
    later = features.build(t, c, KEYS, CFG, seed=1)
    cols = [c for c in base.columns if c not in {"target"}]
    keep = pl.col("t") == 0
    a = base.filter(keep).filter(pl.col("user").is_in([1, 2])).select(cols).sort("user")
    b = later.filter(keep).filter(pl.col("user").is_in([1, 2])).select(cols).sort("user")
    assert a.equals(b)
    # ...but the target does
    assert later.filter(keep & (pl.col("user") == 1))["target"].item() == 3


def test_feature_sets_are_nested() -> None:
    sets = features.feature_sets(("food", "cash", "travel"))
    names = list(sets)
    assert names == ["rf", "spending", "network", "friends"]
    for small, big in itertools.pairwise(names):
        assert set(sets[small]) < set(sets[big])
    assert "share_food" not in sets["spending"]
    assert "friends_share_food" not in sets["friends"]


def test_categories_must_be_keys_or_uncategorized() -> None:
    from venmo import social

    keys = ("food", "travel")
    social.check_categories(pl.DataFrame({"category": ["food", "none"]}), keys)
    with pytest.raises(ValueError, match="aren't keys"):
        social.check_categories(pl.DataFrame({"category": ["food", "rent"]}), keys)
    with pytest.raises(ValueError, match="null"):
        social.check_categories(pl.DataFrame({"category": ["food", None]}), keys)
