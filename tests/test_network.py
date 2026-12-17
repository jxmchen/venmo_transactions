from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from venmo import config, data, lifetime, network, social

D0 = date(2016, 1, 1)


def _transactions(rows: list[tuple[int, int, int]]) -> pl.DataFrame:
    """(payer, payee, day) rows as a transactions table."""
    return pl.DataFrame(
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


def test_friendships_form_on_the_first_payment_either_way() -> None:
    f = network.friendships(_transactions([(2, 1, 5), (1, 2, 3), (3, 1, 9)]))
    assert f.rows() == [(1, 2, D0 + timedelta(days=3), 2), (1, 3, D0 + timedelta(days=9), 1)]


def test_snapshots_never_reach_past_the_day() -> None:
    assert network.snapshot_for(D0, D0) == -1  # the first week isn't over
    assert network.snapshot_for(D0 + timedelta(days=6), D0) == 0
    assert network.snapshot_for(D0 + timedelta(days=12), D0) == 0
    assert network.snapshot_for(D0 + timedelta(days=13), D0) == 1
    ends = network.snapshot_dates(D0, D0 + timedelta(days=20))
    assert ends == [D0 + timedelta(days=6), D0 + timedelta(days=13), D0 + timedelta(days=20)]
    for s, end in enumerate(ends):
        assert network.snapshot_for(end, D0) == s


def test_snapshot_features_ignore_later_payments() -> None:
    pay = network.pairs(_transactions([(1, 2, 0), (2, 3, 2), (1, 3, 8)]))
    needed = pl.DataFrame({"user": [1, 1, 4], "snapshot": [0, 1, -1]})
    f = network.snapshot_features(pay, needed, D0, seed=1).sort("user", "snapshot")
    rows = {(r["user"], r["snapshot"]): r for r in f.iter_rows(named=True)}
    assert rows[(1, 0)]["snapshot_degree"] == 1  # 1-3 forms on day 8, in snapshot 1
    assert rows[(1, 1)]["snapshot_degree"] == 2
    assert rows[(1, 1)]["clustering"] == 1.0
    assert rows[(1, 0)]["pagerank_n"] == pytest.approx(
        3 * network.build(pay, D0 + timedelta(days=6)).graph.pagerank(weights="weight")[0]
    )
    assert not rows[(4, -1)]["in_snapshot"]
    assert rows[(4, -1)]["snapshot_degree"] == 0


def _two_cliques() -> network.Graph:
    # users 10..14 and 20..24, each group fully connected, one bridge 14-20
    rows = []
    for group in (range(10, 15), range(20, 25)):
        rows += [(a, b, 0) for a in group for b in group if a < b]
    rows.append((14, 20, 0))
    return network.build(network.pairs(_transactions(rows)))


def test_communities_and_global_stats() -> None:
    g = _two_cliques()
    planted = pl.DataFrame(
        {"user": [*range(10, 15), *range(20, 25)], "community": [0] * 5 + [1] * 5}
    )
    agree = network.community_agreement(g, planted, seed=3)
    assert agree["nmi"] == pytest.approx(1.0)
    stats = network.global_stats(g, seed=3)
    assert stats["users"] == 10
    assert stats["friendships"] == 21
    assert stats["communities"] == 2
    assert stats["largest_component_share"] == 1.0
    dist = network.degree_distribution(g)
    assert dist.rows() == [(4, 8), (5, 2)]


def test_homophily_lines_values_up_with_the_right_users() -> None:
    g = _two_cliques()
    # listed out of id order on purpose: values must follow their users
    users = [24, 10, 23, 11, 22, 12, 21, 13, 20, 14]
    food = [0.0 if u >= 20 else 1.0 for u in users]
    mix = pl.DataFrame({"user": users, "food": food, "cash": [1 - x for x in food]})
    h = network.homophily(g, mix, ("food", "cash"), seed=1, shuffles=3)
    food_row = h.filter(pl.col("category") == "food").row(0, named=True)
    assert food_row["observed"] > 0.8
    assert food_row["shuffled_mean"] < food_row["observed"]
    assert food_row["users"] == 10


def test_mixes_use_the_payers_side_only() -> None:
    t = _transactions([(1, 2, 0), (1, 2, 1), (2, 1, 2)])
    c = pl.DataFrame({"story_id": [1, 2, 3], "category": ["food", "cash", "food"]})
    m = network.mixes(lifetime.stack(t, c), ("food", "cash"), min_payments=2)
    assert m.rows() == [(1, 0.5, 0.5)]  # user 2 made one payment: left out


def test_ego_network() -> None:
    g = _two_cliques()
    nodes, edges = network.ego(g, 10, radius=1)
    assert sorted(nodes["user"].to_list()) == [10, 11, 12, 13, 14]
    assert dict(nodes.select("user", "distance").iter_rows())[10] == 0
    assert edges.height == 10
    with pytest.raises(KeyError):
        network.ego(g, 99)
    assert network.pick_ego(g, seed=0, degree=(5, 5)) in {14, 20}


# ---- exact social features ---------------------------------------------------------


def test_social_features_on_a_small_story() -> None:
    cfg = config.load().lifetime
    # 1-2 friends on day 0; 2-3 on day 10; 3-4 on day 40; 2 pays 1 on day 35
    t = _transactions([(1, 2, 0), (2, 3, 10), (3, 4, 40), (2, 1, 35), (2, 3, 45)])
    c = pl.DataFrame(
        {"story_id": [1, 2, 3, 4, 5], "category": ["food", "cash", "food", "none", "food"]}
    )
    st = lifetime.stack(t, c)
    first = lifetime.users(st, D0 + timedelta(days=1000), cfg)
    pts = social.points(first.filter(pl.col("user") == 1), cfg)
    f = social.features(pts, st, network.friendships(t), ("food", "cash"))
    t0, t1 = (
        f.filter(pl.col("t") == 0).row(0, named=True),
        f.filter(pl.col("t") == 1).row(0, named=True),
    )
    assert t0["friends"] == 1
    assert t0["friends_of_friends"] == 1  # user 3, via 2, from day 10
    assert t0["friends_payments"] == 1  # 2-3 on day 10; 2 paying 1 doesn't count
    assert t0["friends_share_cash"] == 1.0
    assert t1["friends_of_friends"] == 1  # still 3: user 4 is three steps from 1
    assert t1["friends_payments"] == 1  # day 45 is in month 1 (days 30-59); day 35 is with 1
    assert t1["friends_payments_to_date"] == 2
    assert t1["friends_share_food"] == 0.5
    assert t1["friends_payments_mean"] == 1.0
    assert all(f.schema[c] == pl.Int64 for c in ("friends", "friends_payments"))


def test_friends_payments_mean_is_a_true_ratio() -> None:
    cfg = config.load().lifetime
    # user 1 has three friends; one of them pays someone else twice in month 0: mean 2/3
    t = _transactions([(1, 2, 0), (1, 3, 0), (1, 4, 0), (2, 9, 3), (2, 9, 4), (7, 8, 700)])
    c = pl.DataFrame({"story_id": list(range(1, 7)), "category": ["none"] * 6})
    st = lifetime.stack(t, c)
    first = lifetime.users(st, D0 + timedelta(days=1000), cfg)
    pts = social.points(first.filter(pl.col("user") == 1), cfg)
    f = social.features(pts, st, network.friendships(t), ("food",)).filter(pl.col("t") == 0)
    assert f["friends_payments_mean"].item() == pytest.approx(2 / 3)
    assert f.schema["friends_payments_mean"] == pl.Float64


def test_social_features_match_a_brute_force_recount(small_cfg: config.Config) -> None:
    from venmo import categorize
    from venmo.synth import generator

    ds = generator.generate(small_cfg.synth, small_cfg.run.seed)
    t = ds.transactions
    st = lifetime.stack(t, categorize.classify(t))
    first = lifetime.users(st, lifetime.end_date(t), small_cfg.lifetime)
    rng = np.random.default_rng(0)
    some = first.filter(pl.col("eligible")).sample(40, seed=1)
    pts = social.points(some, small_cfg.lifetime)
    pts = pts.filter(pl.col("t").is_in(rng.choice(11, 3, replace=False).tolist()))
    f = social.features(pts, st, network.friendships(t), ("food",))
    fr = network.friendships(t)
    rows = st.select("user", "counterpart", "date", "category").rows()
    for p in pts.iter_rows(named=True):
        u, cut, start = p["user"], p["cutoff"], p["window_start"]
        edges = fr.filter(pl.col("since") <= cut)
        mine = set(edges.filter(pl.col("a") == u)["b"]) | set(edges.filter(pl.col("b") == u)["a"])
        theirs = set()
        for x in mine:
            theirs |= set(edges.filter(pl.col("a") == x)["b"]) | set(
                edges.filter(pl.col("b") == x)["a"]
            )
        fof = theirs - mine - {u}
        q = [r for r in rows if r[0] in mine and r[1] != u and r[2] <= cut]
        window = sum(1 for r in q if r[2] >= start)
        got = f.filter((pl.col("user") == u) & (pl.col("t") == p["t"])).row(0, named=True)
        assert (got["friends"], got["friends_of_friends"], got["friends_payments"]) == (
            len(mine),
            len(fof),
            window,
        )
        assert got["friends_payments_to_date"] == len(q)


def test_social_features_refuse_odd_category_keys() -> None:
    empty = pl.DataFrame(
        schema={"user": pl.Int64, "t": pl.Int64, "window_start": pl.Date, "cutoff": pl.Date}
    )
    with pytest.raises(ValueError, match="identifiers"):
        social.features(empty, pl.DataFrame(), pl.DataFrame(), ("food'; drop",))


def test_ego_edges_are_real_friendships() -> None:
    # a path 50-40-30-20-10 and a branch 30-60: radius 2 around 40, centre not the lowest id
    rows = [(50, 40, 0), (40, 30, 0), (30, 20, 0), (20, 10, 0), (30, 60, 0)]
    t = _transactions(rows)
    g = network.build(network.pairs(t))
    nodes, edges = network.ego(g, 40, radius=2)
    assert dict(nodes.select("user", "distance").iter_rows()) == {
        20: 2,
        30: 1,
        40: 0,
        50: 1,
        60: 2,
    }
    real = set(network.friendships(t).select("a", "b").iter_rows())
    got = {(min(a, b), max(a, b)) for a, b in edges.select("a", "b").iter_rows()}
    assert got == {(40, 50), (30, 40), (20, 30), (30, 60)}
    assert got <= real


def test_community_agreement_follows_users_not_positions() -> None:
    g = _two_cliques()
    # the planted table listed in reverse order
    planted = pl.DataFrame(
        {"user": [*range(24, 19, -1), *range(14, 9, -1)], "community": [1] * 5 + [0] * 5}
    )
    agree = network.community_agreement(g, planted, seed=3)
    assert agree["ari"] == pytest.approx(1.0)
    assert agree["purity"] == 1.0
    assert agree["completeness"] == 1.0
    assert agree["nmi_everyone_alone"] < 1.0


def test_friends_mix_uses_payments_they_made() -> None:
    cfg = config.load().lifetime
    # 1-2 friends; 2 pays 3 for food, 3 pays 2 for cash: only the food one is 2's spending
    t = _transactions([(1, 2, 0), (2, 3, 1), (3, 2, 2), (9, 8, 700)])
    c = pl.DataFrame({"story_id": [1, 2, 3, 4], "category": ["none", "food", "cash", "none"]})
    st = lifetime.stack(t, c)
    first = lifetime.users(st, D0 + timedelta(days=1000), cfg)
    pts = social.points(first.filter(pl.col("user") == 1), cfg)
    f = social.features(pts, st, network.friendships(t), ("food", "cash")).filter(pl.col("t") == 0)
    row = f.row(0, named=True)
    assert row["friends_payments"] == 2  # both payments involve friend 2, neither involves 1
    assert row["friends_share_food"] == 1.0
    assert row["friends_share_cash"] == 0.0
    assert row["friends_share_uncategorized"] == 0.0
