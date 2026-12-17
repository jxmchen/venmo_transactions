from __future__ import annotations

from datetime import date, datetime, timedelta

import polars as pl
import pytest

from venmo import config, data, lifetime

CFG = config.load().lifetime  # 30-day months, 12 of them


def _payments(rows: list[tuple[int, int, date, str]]) -> tuple[pl.DataFrame, pl.DataFrame]:
    t = pl.DataFrame(
        {
            "user1": [r[0] for r in rows],
            "user2": [r[1] for r in rows],
            "datetime": [datetime.combine(r[2], datetime.min.time()) for r in rows],
            "description": ["x"] * len(rows),
            "transaction_type": ["payment"] * len(rows),
            "is_business": [False] * len(rows),
            "story_id": list(range(1, len(rows) + 1)),
        },
        schema=data.TRANSACTIONS_SCHEMA,
    )
    c = pl.DataFrame({"story_id": t["story_id"], "category": [r[3] for r in rows]})
    return t, c


D0 = date(2016, 1, 1)


def test_every_payment_counts_for_both_sides() -> None:
    t, c = _payments([(1, 2, D0, "food")])
    s = lifetime.stack(t, c)
    assert sorted(s.select("user", "counterpart", "role").rows()) == [
        (1, 2, "payer"),
        (2, 1, "payee"),
    ]


def test_months_start_on_the_first_payment_either_side() -> None:
    t, c = _payments(
        [
            (1, 2, D0, "food"),
            (2, 3, D0 + timedelta(days=29), "food"),  # user 2: day 29 -> month 0
            (
                2,
                3,
                D0 + timedelta(days=30),
                "food",
            ),  # day 30 -> month 1 (2020: ceil gave 1 at day 1)
        ]
    )
    s = lifetime.stack(t, c)
    first = lifetime.users(s, D0 + timedelta(days=1000), CFG)
    tl = lifetime.timeline(s, first, CFG).filter(pl.col("user") == 2).sort("day")
    assert tl["day"].to_list() == [0, 29, 30]
    assert tl["month"].to_list() == [0, 0, 1]
    # user 3's lifetime starts on its own first payment
    assert first.filter(pl.col("user") == 3)["first_date"].item() == D0 + timedelta(days=29)


def test_eligibility_needs_the_whole_horizon_in_the_data() -> None:
    last = D0 + timedelta(days=359)
    t, c = _payments([(1, 2, D0, "food"), (3, 4, D0 + timedelta(days=1), "food")])
    first = lifetime.users(lifetime.stack(t, c), last, CFG)
    eligible = dict(first.select("user", "eligible").iter_rows())
    assert eligible == {1: True, 2: True, 3: False, 4: False}  # days 0..359 vs 1..360


def test_monthly_counts_fill_inactive_months_with_zeros() -> None:
    t, c = _payments(
        [
            (1, 2, D0, "food"),
            (1, 2, D0 + timedelta(days=65), "none"),  # month 2, uncategorized
            (1, 2, D0 + timedelta(days=400), "food"),  # after the horizon: ignored
        ]
    )
    s = lifetime.stack(t, c)
    first = lifetime.users(s, D0 + timedelta(days=1000), CFG)
    m = lifetime.monthly_counts(lifetime.timeline(s, first, CFG), ("food", "cash"), CFG)
    u1 = m.filter(pl.col("user") == 1)
    assert u1.height == 12
    assert u1["payments"].to_list()[:3] == [1, 0, 1]
    assert u1["food"].to_list()[:3] == [1, 0, 0]
    assert u1["categorized"].to_list()[:3] == [1, 0, 0]
    assert u1["payments"].sum() == 2


def test_two_averages_of_the_profile() -> None:
    t, c = _payments(
        [
            (1, 2, D0, "food"),
            (1, 3, D0 + timedelta(days=31), "food"),  # users 1 and 3 active in month 1
            (2, 3, D0 + timedelta(days=0), "cash"),
        ]
    )
    s = lifetime.stack(t, c)
    first = lifetime.users(s, D0 + timedelta(days=1000), CFG)
    m = lifetime.monthly_counts(lifetime.timeline(s, first, CFG), ("food", "cash"), CFG)
    p = lifetime.profile_by_month(m, ("food", "cash"))
    month1 = p.filter((pl.col("month") == 1) & (pl.col("category") == "food"))
    got = dict(month1.select("average", "share").iter_rows())
    # month 1: users 1 and 3 all food (active average 1); user 2 inactive counts as 0
    assert got["active"] == 1.0
    assert got["all users"] == pytest.approx(2 / 3)
    act = lifetime.activity_by_month(m)
    assert act["active_share"].to_list()[0] == 1.0


def test_uncategorized_payments_keep_a_user_active() -> None:
    t, c = _payments(
        [
            (1, 2, D0, "food"),
            (1, 2, D0 + timedelta(days=31), "none"),  # month 1: users 1 and 2, uncategorized
            (3, 4, D0, "cash"),
        ]
    )
    s = lifetime.stack(t, c)
    first = lifetime.users(s, D0 + timedelta(days=1000), CFG)
    m = lifetime.monthly_counts(lifetime.timeline(s, first, CFG), ("food", "cash"), CFG)
    p = lifetime.profile_by_month(m, ("food", "cash")).filter(pl.col("month") == 1)
    active = p.filter(pl.col("average") == "active")
    assert active["users"].unique().to_list() == [2]
    assert dict(active.select("category", "share").iter_rows())["none"] == 1.0
    # the all-users shares add up to the share of users active that month
    act = lifetime.activity_by_month(m)
    for month in range(CFG.months):
        total = (
            lifetime.profile_by_month(m, ("food", "cash"))
            .filter((pl.col("month") == month) & (pl.col("average") == "all users"))["share"]
            .sum()
        )
        assert total == pytest.approx(act["active_share"][month])
    assert act["categorized_share"][1] == 0.0
    assert act["active_share"][1] == 0.5


def test_stack_refuses_payments_without_a_category() -> None:
    t, c = _payments([(1, 2, D0, "food"), (2, 3, D0, "food")])
    with pytest.raises(ValueError, match="don't match"):
        lifetime.stack(t, c.head(1))
