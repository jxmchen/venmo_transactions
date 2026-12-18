"""Q4: features at each prediction point, and the target.

One row per eligible user and prediction point t = 0 .. months-2 (the end of
lifetime month t). Every feature uses only payments on or before that day;
the target counts the user's payments in months t+1 .. months-1. See the
feature table in docs/analysis_plan.md.
"""

from __future__ import annotations

from datetime import date

import polars as pl

from . import lifetime, network, social
from .config import LifetimeConfig
from .dictionary import UNCATEGORIZED

# The category left out of the share features (shares add up to 1, so one is
# redundant): the most common one.
REFERENCE = "food"

RF = (
    "payments_so_far",
    "active_days",
    "days_since_last",
    "payments_per_day",
    "payments_month_t",
)
NETWORK = (
    "friends",
    "friends_of_friends",
    "clustering",
    "pagerank_n",
    "community_size",
)


def spending_columns(categories: tuple[str, ...]) -> tuple[str, ...]:
    return (
        *(f"share_{k}" for k in categories if k != REFERENCE),
        "share_uncategorized",
        "no_categorized",
    )


def friends_columns(categories: tuple[str, ...]) -> tuple[str, ...]:
    return (
        "friends_payments",
        "friends_payments_mean",
        *(f"friends_share_{k}" for k in categories if k != REFERENCE),
        "friends_share_uncategorized",
    )


def feature_sets(categories: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    """The four nested feature sets of the plan, by name."""
    spending = (*RF, *spending_columns(categories))
    net = (*spending, *NETWORK)
    return {
        "rf": RF,
        "spending": spending,
        "network": net,
        "friends": (*net, *friends_columns(categories)),
    }


def _history(tl: pl.DataFrame, categories: tuple[str, ...], cfg: LifetimeConfig) -> pl.DataFrame:
    """RF, spending and the target from the user's own payments, per (user, t)."""
    months = cfg.months
    monthly = lifetime.monthly_counts(tl, categories, cfg)
    days = (
        tl.filter(pl.col("eligible") & (pl.col("month") < months))
        .group_by("user", "month")
        .agg(pl.col("day").n_unique().alias("days"), pl.col("day").max().alias("last_day"))
    )
    m = (
        monthly.join(days, on=["user", "month"], how="left")
        .with_columns(pl.col("days").fill_null(0))
        .sort("user", "month")
    )
    cum = [*categories, UNCATEGORIZED, "payments", "categorized", "days"]
    m = m.with_columns(
        *[pl.col(c).cum_sum().over("user").alias(f"cum_{c}") for c in cum],
        pl.col("last_day").forward_fill().over("user").alias("last_day_so_far"),
        (pl.col("payments").sum().over("user") - pl.col("payments").cum_sum().over("user")).alias(
            "target"
        ),
    )
    elapsed = (pl.col("month") + 1) * cfg.month_days
    return m.filter(pl.col("month") < months - 1).select(
        "user",
        pl.col("month").alias("t"),
        pl.col("cum_payments").alias("payments_so_far"),
        pl.col("cum_days").alias("active_days"),
        (elapsed - 1 - pl.col("last_day_so_far")).alias("days_since_last"),
        (pl.col("cum_payments") / elapsed).alias("payments_per_day"),
        pl.col("payments").alias("payments_month_t"),
        *[
            pl.when(pl.col("cum_categorized") > 0)
            .then(pl.col(f"cum_{k}") / pl.col("cum_categorized"))
            .otherwise(0.0)
            .alias(f"share_{k}")
            for k in categories
            if k != REFERENCE
        ],
        # uncategorized over all payments; 1 when none is categorized (the plan's indicator)
        (pl.col(f"cum_{UNCATEGORIZED}") / pl.col("cum_payments")).alias("share_uncategorized"),
        (pl.col("cum_categorized") == 0).cast(pl.Int8).alias("no_categorized"),
        "target",
    )


def build(
    transactions: pl.DataFrame,
    classified: pl.DataFrame,
    categories: tuple[str, ...],
    cfg: LifetimeConfig,
    seed: int,
) -> pl.DataFrame:
    """Features and target for every eligible user and prediction point.

    Also carries first_date and cutoff, for the join-cohort split and the oracle.
    """
    social.check_categories(classified, categories)
    stacked = lifetime.stack(transactions, classified)
    last = lifetime.end_date(transactions)
    first = lifetime.users(stacked, last, cfg)
    tl = lifetime.timeline(stacked, first, cfg)
    own = _history(tl, categories, cfg)

    pts = social.points(first, cfg)
    friendships = network.friendships(transactions)
    soc = social.features(pts, stacked, friendships, categories)

    start: date = transactions["datetime"].min().date()  # type: ignore[union-attr]
    needed = pts.select("user", network.snapshot_expr("cutoff", start).alias("snapshot"), "t")
    snap = network.snapshot_features(
        network.pairs(transactions), needed.select("user", "snapshot"), start, seed
    )
    snap_by_t = needed.join(snap, on=["user", "snapshot"], how="left").select(
        "user",
        "t",
        "clustering",
        "pagerank_n",
        "community_size",
        "in_snapshot",
    )

    friend_cols = [c for c in friends_columns(categories) if c in soc.columns]
    out = (
        pts.select("user", "t", "first_date", "cutoff")
        .join(own, on=["user", "t"], how="left")
        .join(
            soc.select("user", "t", "friends", "friends_of_friends", *friend_cols),
            on=["user", "t"],
            how="left",
        )
        .join(snap_by_t, on=["user", "t"], how="left")
        .sort("user", "t")
    )
    if out.null_count().sum_horizontal().item() != 0:
        raise ValueError("a feature is missing for some (user, t)")
    # with 30-day months and weekly snapshots, everyone is in a snapshot by the end of
    # month 0; a user who isn't would get zeros, which the model can't tell apart
    if not out["in_snapshot"].all():
        raise ValueError("a user is not in any snapshot at a prediction point")
    return out.drop("in_snapshot")
