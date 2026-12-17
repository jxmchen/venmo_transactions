from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from venmo import config, dictionary
from venmo.synth import calibration, generator


@pytest.fixture(scope="module")
def ds(small_cfg: config.Config) -> generator.Dataset:
    return generator.generate(small_cfg.synth, small_cfg.run.seed)


@pytest.fixture(scope="module")
def ds0(small_cfg: config.Config) -> generator.Dataset:
    return generator.generate(small_cfg.synth, small_cfg.run.seed, influence=0.0)


def test_the_same_seed_gives_the_same_data(small_cfg: config.Config, ds: generator.Dataset) -> None:
    again = generator.generate(small_cfg.synth, small_cfg.run.seed)
    assert_frame_equal(again.transactions, ds.transactions)


def test_another_seed_gives_other_data(small_cfg: config.Config, ds: generator.Dataset) -> None:
    other = generator.generate(small_cfg.synth, small_cfg.run.seed + 1)
    assert not other.transactions.equals(ds.transactions)


def test_variants_share_users_network_and_tastes(
    ds: generator.Dataset, ds0: generator.Dataset
) -> None:
    assert_frame_equal(ds.friendships, ds0.friendships)
    shared = [c for c in ds.users.columns if not c.endswith("_eff") and c != "active_end_day"]
    assert_frame_equal(ds.users.select(shared), ds0.users.select(shared))
    assert not ds.users["activity_eff"].equals(ds0.users["activity_eff"])
    np.testing.assert_allclose(ds0.users["activity_eff"], ds0.users["activity"])
    np.testing.assert_allclose(ds0.users["lifetime_eff"], ds0.users["lifetime_days"])


def test_influence_is_planted_as_documented(
    small_cfg: config.Config, ds: generator.Dataset
) -> None:
    u = ds.users
    z = u["friends_z"].to_numpy()
    assert abs(z.mean()) < 1e-9
    assert abs(z.std() - 1) < 1e-9
    beta = small_cfg.synth.influence
    # both multipliers are exp(beta * z) up to a constant
    life = (u["lifetime_eff"] / u["lifetime_days"]).to_numpy() / np.exp(beta * z)
    rate = (u["activity_eff"] / u["activity"]).to_numpy() / np.exp(beta * z)
    np.testing.assert_allclose(life, life[0])
    np.testing.assert_allclose(rate, rate[0])


def test_influence_keeps_the_expected_volume(ds: generator.Dataset, ds0: generator.Dataset) -> None:
    def expected(users: pl.DataFrame) -> float:
        span = users["active_end_day"] - users["join_day"]
        return float((users["activity_eff"] * span).sum())

    assert expected(ds.users) == pytest.approx(expected(ds0.users), rel=1e-9)
    assert ds.transactions.height == pytest.approx(ds0.transactions.height, rel=0.05)


def test_every_payment_is_between_friends(ds: generator.Dataset) -> None:
    pairs = ds.transactions.select(
        pl.min_horizontal("user1", "user2").alias("user_a"),
        pl.max_horizontal("user1", "user2").alias("user_b"),
    ).unique()
    assert pairs.join(ds.friendships, on=["user_a", "user_b"], how="anti").is_empty()
    assert (ds.transactions["user1"] != ds.transactions["user2"]).all()


def test_payers_pay_only_while_active(small_cfg: config.Config, ds: generator.Dataset) -> None:
    start = pl.lit(small_cfg.synth.start).str.to_datetime()
    days = ds.transactions.select(
        "user1", ((pl.col("datetime") - start).dt.total_seconds() / 86_400).alias("day")
    ).join(ds.users, left_on="user1", right_on="user", how="left")
    assert (days["day"] >= days["join_day"] - 1e-5).all()
    assert (days["day"] <= days["active_end_day"] + 1e-5).all()


def test_payees_are_paid_only_while_active(small_cfg: config.Config, ds: generator.Dataset) -> None:
    start = pl.lit(small_cfg.synth.start).str.to_datetime()
    days = ds.transactions.select(
        "user2", ((pl.col("datetime") - start).dt.total_seconds() / 86_400).alias("day")
    ).join(ds.users, left_on="user2", right_on="user", how="left")
    assert (days["day"] >= days["join_day"] - 1e-5).all()
    assert (days["day"] <= days["active_end_day"] + 1e-5).all()


def test_payments_pick_only_active_friends() -> None:
    # user 0 has friends 1 (active) and 2 (gone before user 0 joins)
    n = 3
    edges = np.array([[0, 1], [0, 2]])
    lat = generator.Latent(
        ids=np.arange(1, n + 1),
        join=np.array([100.0, 0.0, 0.0]),
        activity=np.array([1.0, 0.0, 0.0]),
        lifetime=np.array([50.0, 500.0, 10.0]),
        friends_z=np.zeros(n),
        activity_eff=np.array([1.0, 0.0, 0.0]),
        lifetime_eff=np.array([50.0, 500.0, 10.0]),
        active_end=np.array([150.0, 500.0, 10.0]),
        community=np.zeros(n, dtype=np.int64),
        edges=edges,
        adj=generator._adjacency(n, edges),
        taste=np.full((n, 1), 1.0),
        business=np.zeros(n, dtype=bool),
    )
    payer, payee, day = generator.payments(lat, np.random.default_rng(0))
    assert len(payer) > 20
    assert (payer == 0).all()
    assert (payee == 1).all()
    assert ((day >= 100) & (day <= 150)).all()


def test_categories_do_not_drift_over_a_payers_payments(ds: generator.Dataset) -> None:
    # tastes are fixed, so a payer's first and second halves have the same mix
    t = (
        ds.transactions.join(ds.true_categories, on="story_id")
        .filter(pl.col("true_category") != dictionary.UNCATEGORIZED)
        .sort("datetime")
        .with_columns(
            (pl.int_range(pl.len()).over("user1") >= pl.len().over("user1") / 2).alias("late")
        )
    )
    food = t.group_by("late").agg((pl.col("true_category") == "food").mean()).sort("late")
    early, late = food["true_category"].to_list()
    assert abs(early - late) < 0.03


def test_the_network_is_clean(ds: generator.Dataset) -> None:
    f = ds.friendships
    assert (f["user_a"] < f["user_b"]).all()
    assert f.unique().height == f.height
    degree = pl.concat([f["user_a"], f["user_b"]]).value_counts()
    assert degree.height == ds.users.height  # everyone has a friend


def test_ids_dont_follow_join_order(ds: generator.Dataset) -> None:
    order = ds.users.sort("join_day")["user"].to_numpy()
    assert abs(np.corrcoef(order, np.arange(len(order)))[0, 1]) < 0.05


def test_the_dictionary_finds_most_true_categories(ds: generator.Dataset) -> None:
    d = dictionary.load()
    t = ds.transactions.join(ds.true_categories, on="story_id")
    plain = t.filter(~pl.col("unlisted") & (pl.col("true_category") != dictionary.UNCATEGORIZED))
    found = [dictionary.classify(dictionary.tokens(text), d) for text in plain["description"]]
    accuracy = np.mean(np.array(found) == plain["true_category"].to_numpy())
    assert accuracy > 0.85
    hidden = t.filter(pl.col("unlisted"))["description"]
    missed = [dictionary.classify(dictionary.tokens(x), d) for x in hidden]
    assert np.mean(np.array(missed) == dictionary.UNCATEGORIZED) > 0.85


def test_shares_match_2020_even_at_small_scale(
    small_cfg: config.Config, ds: generator.Dataset
) -> None:
    checks = calibration.checks(calibration.measure(ds.transactions), small_cfg.synth.scale)
    shares = [c for c in checks if not c.name.endswith("(full scale)")]
    off = [f"{c.name}: {c.synthetic:.4f} vs {c.target:.4f}" for c in shares if not c.ok]
    # small samples: allow the rarest emoji or category to miss
    assert len(off) <= 2, off
