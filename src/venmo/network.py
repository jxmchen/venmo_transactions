"""Q3: the payment network, and graph features that never see the future.

Two users are **friends** from the date of their first payment, in either
direction. The network at a date holds every friendship formed by then; an
edge's weight is the number of payments between the pair by then.

Snapshot metrics (PageRank, local clustering, community size) are computed
with igraph on weekly snapshots: snapshot s holds everything up to the end of
day `start + 7 (s + 1) - 1`. A prediction point uses the latest snapshot on or
before its date, so these features are at most 6 days stale and never use a
later payment. PageRank is reported as N x PageRank (1 = the average user), so
values are comparable across snapshots of different sizes.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import igraph as ig
import numpy as np
import polars as pl

SNAPSHOT_DAYS = 7
# Leiden passes: on the main data 5 passes reach modularity 0.8623 against 0.8626
# run to convergence, ten times faster; that matters over ~150 weekly snapshots
LEIDEN_PASSES = 5


def pairs(transactions: pl.DataFrame) -> pl.DataFrame:
    """Every payment as an undirected pair: a < b, date, sorted by date."""
    return transactions.select(
        pl.min_horizontal("user1", "user2").alias("a"),
        pl.max_horizontal("user1", "user2").alias("b"),
        pl.col("datetime").dt.date().alias("date"),
    ).sort("date", "a", "b")


def friendships(transactions: pl.DataFrame) -> pl.DataFrame:
    """Each friendship once: a < b, the date it formed, and its number of payments."""
    return (
        pairs(transactions)
        .group_by("a", "b")
        .agg(pl.col("date").min().alias("since"), pl.len().alias("payments"))
        .sort("since", "a", "b")
    )


def snapshot_dates(first: date, last: date) -> list[date]:
    """Ends of the weekly snapshots, from the first week to the one that covers `last`."""
    out = []
    end = first + timedelta(days=SNAPSHOT_DAYS - 1)
    while True:
        out.append(end)
        if end >= last:
            return out
        end += timedelta(days=SNAPSHOT_DAYS)


def snapshot_for(day: date, first: date) -> int:
    """Index of the latest snapshot ending on or before `day` (-1 if none yet)."""
    return ((day - first).days + 1) // SNAPSHOT_DAYS - 1


def snapshot_expr(column: str, first: date) -> pl.Expr:
    """`snapshot_for` over a date column."""
    days = (pl.col(column) - pl.lit(first)).dt.total_days()
    return ((days + 1) // SNAPSHOT_DAYS - 1).cast(pl.Int64)


@dataclass(frozen=True)
class Graph:
    """A snapshot as an igraph graph, with the user id of each vertex."""

    graph: ig.Graph
    users: np.ndarray


def build(pay: pl.DataFrame, until: date | None = None) -> Graph:
    """The weighted friendship graph of all payments on or before `until`."""
    if until is not None:
        pay = pay.filter(pl.col("date") <= until)
    weighted = pay.group_by("a", "b").len("weight")
    users = np.unique(np.concatenate([weighted["a"].to_numpy(), weighted["b"].to_numpy()]))
    a = np.searchsorted(users, weighted["a"].to_numpy())
    b = np.searchsorted(users, weighted["b"].to_numpy())
    g = ig.Graph(n=len(users), edges=np.column_stack([a, b]).tolist())
    g.es["weight"] = weighted["weight"].to_list()
    return Graph(g, users)


def metrics(snap: Graph, seed: int) -> pl.DataFrame:
    """Per user: degree, N x PageRank, local clustering, community size (Leiden)."""
    g = snap.graph
    n = g.vcount()
    if n == 0:
        return pl.DataFrame(
            schema={
                "user": pl.Int64,
                "degree": pl.Int64,
                "pagerank_n": pl.Float64,
                "clustering": pl.Float64,
                "community_size": pl.Int64,
            }
        )
    pagerank = np.asarray(g.pagerank(weights="weight")) * n
    clustering = np.asarray(g.transitivity_local_undirected(mode="zero"))
    membership = np.asarray(_leiden(g, seed))
    sizes = np.bincount(membership)
    return pl.DataFrame(
        {
            "user": snap.users,
            "degree": np.asarray(g.degree(), dtype=np.int64),
            "pagerank_n": pagerank,
            "clustering": clustering,
            "community_size": sizes[membership].astype(np.int64),
        }
    )


def _leiden(g: ig.Graph, seed: int) -> list[int]:
    import random

    state = random.getstate()
    random.seed(seed)  # igraph's Leiden draws from Python's random module
    try:
        part = g.community_leiden(
            objective_function="modularity", weights="weight", n_iterations=LEIDEN_PASSES
        )
    finally:
        random.setstate(state)
    return list(part.membership)


def snapshot_features(
    pay: pl.DataFrame, needed: pl.DataFrame, first: date, seed: int
) -> pl.DataFrame:
    """Snapshot metrics for each (user, snapshot) in `needed`.

    `needed` has columns user and snapshot (index from `snapshot_for`). Users
    not in their snapshot yet (or snapshot -1) get zeros and in_snapshot = False.
    """
    out = []
    wanted = needed.filter(pl.col("snapshot") >= 0).partition_by("snapshot", as_dict=True)
    for (s,), users in sorted(wanted.items()):
        until = first + timedelta(days=SNAPSHOT_DAYS * (int(s) + 1) - 1)
        m = metrics(build(pay, until), seed)
        out.append(
            users.select("user", "snapshot")
            .unique()
            .join(m, on="user", how="left")
            .with_columns(pl.col("degree").is_not_null().alias("in_snapshot"))
        )
    found = pl.concat(out) if out else None
    base = needed.select("user", "snapshot").unique()
    if found is None:
        result = base.with_columns(
            pl.lit(None, pl.Int64).alias("degree"),
            pl.lit(None, pl.Float64).alias("pagerank_n"),
            pl.lit(None, pl.Float64).alias("clustering"),
            pl.lit(None, pl.Int64).alias("community_size"),
            pl.lit(False).alias("in_snapshot"),
        )
    else:
        result = base.join(found, on=["user", "snapshot"], how="left")
    return result.with_columns(
        pl.col("in_snapshot").fill_null(False),
        pl.col("degree", "community_size").fill_null(0),
        pl.col("pagerank_n", "clustering").fill_null(0.0),
    ).rename({"degree": "snapshot_degree"})


# ---- Q3: describing the network -------------------------------------------------


def degree_distribution(snap: Graph) -> pl.DataFrame:
    """How many users have each number of friends."""
    degree = np.asarray(snap.graph.degree(), dtype=np.int64)
    values, counts = np.unique(degree, return_counts=True)
    return pl.DataFrame({"degree": values, "users": counts.astype(np.int64)})


def global_stats(snap: Graph, seed: int) -> dict[str, float]:
    g = snap.graph
    membership = _leiden(g, seed)
    components = g.connected_components()
    return {
        "users": g.vcount(),
        "friendships": g.ecount(),
        "mean_degree": 2 * g.ecount() / max(g.vcount(), 1),
        "max_degree": max(g.degree(), default=0),
        "average_clustering": float(g.transitivity_avglocal_undirected(mode="zero")),
        "transitivity": float(g.transitivity_undirected()),
        "largest_component_share": max(components.sizes(), default=0) / max(g.vcount(), 1),
        "communities": len(set(membership)),
        "modularity": float(g.modularity(membership, weights="weight")),
    }


def mixes(stacked: pl.DataFrame, categories: tuple[str, ...], min_payments: int) -> pl.DataFrame:
    """Each user's mix of categories over the categorized payments they made (as payer).

    Payer side only: a payment between two friends would otherwise count in
    both of their mixes and make friends look alike by construction. Users
    with fewer than `min_payments` such payments are left out.
    """
    counts = (
        stacked.filter((pl.col("category") != "none") & (pl.col("role") == "payer"))
        .group_by("user")
        .agg(
            pl.len().alias("categorized"),
            *[(pl.col("category") == k).sum().alias(k) for k in categories],
        )
        .filter(pl.col("categorized") >= min_payments)
    )
    return counts.select(
        "user", *[(pl.col(k) / pl.col("categorized")).alias(k) for k in categories]
    )


def homophily(
    snap: Graph,
    mix: pl.DataFrame,
    categories: tuple[str, ...],
    seed: int,
    shuffles: int = 5,
) -> pl.DataFrame:
    """Do friends spend alike? Assortativity of each category share, observed and shuffled.

    Computed on the friendships between users in `mix`. The shuffled networks
    rewire those friendships at random while keeping every user's number of
    friends, so the gap is what the network structure adds beyond degree.
    """
    index = {int(u): i for i, u in enumerate(snap.users)}
    # sorted: induced_subgraph numbers the kept vertices in increasing order
    keep = sorted(index[int(u)] for u in mix["user"] if int(u) in index)
    sub = snap.graph.induced_subgraph(keep)
    users = snap.users[keep]
    values = pl.DataFrame({"user": users}).join(mix, on="user", how="left", maintain_order="left")
    rng_state = np.random.default_rng(seed)
    rows = []
    rewired = []
    for _ in range(shuffles):
        g = sub.copy()
        import random

        state = random.getstate()
        random.seed(int(rng_state.integers(2**31)))
        try:
            g.rewire(n=10 * g.ecount(), allowed_edge_types="simple")
        finally:
            random.setstate(state)
        rewired.append(g)
    for k in categories:
        x = values[k].to_numpy()
        observed = sub.assortativity(x, directed=False)
        shuffled = [g.assortativity(x, directed=False) for g in rewired]
        rows.append(
            {
                "category": k,
                "observed": float(observed),
                "shuffled_mean": float(np.mean(shuffled)),
                "shuffled_sd": float(np.std(shuffled, ddof=1)) if shuffles > 1 else 0.0,
            }
        )
    return pl.DataFrame(rows).with_columns(
        users=pl.lit(sub.vcount()), friendships=pl.lit(sub.ecount())
    )


def _purity(found: np.ndarray, planted: np.ndarray) -> float:
    """Share of users whose found community's most common planted community is theirs."""
    pairs = pl.DataFrame({"found": found, "planted": planted})
    top = pairs.group_by("found", "planted").len().group_by("found").agg(pl.col("len").max())
    return float(top["len"].sum() / len(found))


def community_agreement(snap: Graph, truth: pl.DataFrame, seed: int) -> dict[str, float]:
    """Leiden communities against the generator's planted ones.

    ARI is the headline. NMI comes with two baselines, because it rewards many
    small communities: every user alone, and a random partition with Leiden's
    community sizes. Purity: how far a found community is one planted community;
    completeness: how far a planted community stays in one found community.
    """
    found = np.asarray(_leiden(snap.graph, seed))
    planted = (
        pl.DataFrame({"user": snap.users})
        .join(truth.select("user", "community"), on="user", how="left", maintain_order="left")[
            "community"
        ]
        .to_numpy()
    )
    alone = np.arange(len(found))
    shuffled = np.random.default_rng(seed).permutation(found)
    return {
        "ari": float(ig.compare_communities(found, planted, method="adjusted_rand")),
        "nmi": float(ig.compare_communities(found, planted, method="nmi")),
        "nmi_everyone_alone": float(ig.compare_communities(alone, planted, method="nmi")),
        "nmi_random_same_sizes": float(ig.compare_communities(shuffled, planted, method="nmi")),
        "purity": _purity(found, planted),
        "completeness": _purity(planted, found),
        "found": len(set(found.tolist())),
        "planted": len(set(planted.tolist())),
    }


def ego(snap: Graph, user: int, radius: int = 2) -> tuple[pl.DataFrame, pl.DataFrame]:
    """A user's neighbourhood for drawing: nodes (user, distance) and weighted edges."""
    g = snap.graph
    centre = int(np.searchsorted(snap.users, user))
    if centre >= len(snap.users) or snap.users[centre] != user:
        raise KeyError(f"user {user} is not in the network")
    # sorted: induced_subgraph numbers the kept vertices in increasing order
    hood = sorted(g.neighborhood(centre, order=radius))
    distance = g.distances(source=centre, target=hood)[0]
    sub = g.induced_subgraph(hood)
    ids = snap.users[hood]
    nodes = pl.DataFrame({"user": ids, "distance": np.asarray(distance, dtype=np.int64)})
    edge_list = np.asarray(sub.get_edgelist(), dtype=np.int64).reshape(-1, 2)
    edges = pl.DataFrame(
        {
            "a": ids[edge_list[:, 0]],
            "b": ids[edge_list[:, 1]],
            "weight": np.asarray(sub.es["weight"], dtype=np.int64),
        }
    )
    return nodes, edges


def pick_ego(snap: Graph, seed: int, degree: tuple[int, int] = (6, 10)) -> int:
    """A typical-looking user to draw: a given range of friends, chosen reproducibly."""
    deg = np.asarray(snap.graph.degree())
    candidates = snap.users[(deg >= degree[0]) & (deg <= degree[1])]
    if not len(candidates):
        candidates = snap.users[deg == deg.max()]
    return int(np.random.default_rng(seed).choice(candidates))
