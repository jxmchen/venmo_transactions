"""Users' lifetimes: each payment seen from both sides, on each user's own clock.

A user's lifetime starts on the date of their first payment, as payer or
payee. Lifetime day d is d calendar days after that date; lifetime month m
covers days m * month_days to m * month_days + month_days - 1. A user is
eligible for the 12-month analysis only if the data runs long enough to see
all of their first `months` lifetime months (see docs/analysis_plan.md).
"""

from __future__ import annotations

from datetime import date, timedelta

import polars as pl

from .config import LifetimeConfig
from .dictionary import UNCATEGORIZED


def stack(transactions: pl.DataFrame, classified: pl.DataFrame) -> pl.DataFrame:
    """One row per (payment, side): user, counterpart, date, story_id, category, role."""
    base = transactions.join(classified.select("story_id", "category"), on="story_id")
    if base.height != transactions.height:
        raise ValueError("the categorized payments don't match the transactions")
    cols: list[pl.Expr | str] = [
        pl.col("datetime").dt.date().alias("date"),
        "datetime",
        "story_id",
        "category",
    ]
    return pl.concat(
        [
            base.select(
                pl.col("user1").alias("user"),
                pl.col("user2").alias("counterpart"),
                *cols,
                pl.lit("payer").alias("role"),
            ),
            base.select(
                pl.col("user2").alias("user"),
                pl.col("user1").alias("counterpart"),
                *cols,
                pl.lit("payee").alias("role"),
            ),
        ]
    )


def end_date(transactions: pl.DataFrame) -> date:
    value = transactions["datetime"].max()
    if value is None:
        raise ValueError("no transactions")
    return value.date()  # type: ignore[union-attr,no-any-return]


def horizon_days(cfg: LifetimeConfig) -> int:
    return cfg.months * cfg.month_days


def users(stacked: pl.DataFrame, last: date, cfg: LifetimeConfig) -> pl.DataFrame:
    """user, first_date and whether the whole horizon is inside the data."""
    latest_start = last - timedelta(days=horizon_days(cfg) - 1)
    return (
        stacked.group_by("user")
        .agg(pl.col("date").min().alias("first_date"))
        .with_columns((pl.col("first_date") <= latest_start).alias("eligible"))
        .sort("user")
    )


def timeline(stacked: pl.DataFrame, first: pl.DataFrame, cfg: LifetimeConfig) -> pl.DataFrame:
    """The stacked rows with each user's lifetime day and month."""
    return (
        stacked.join(first.select("user", "first_date", "eligible"), on="user")
        .with_columns(
            (pl.col("date") - pl.col("first_date")).dt.total_days().alias("day"),
        )
        .with_columns((pl.col("day") // cfg.month_days).alias("month"))
    )


def monthly_counts(
    tl: pl.DataFrame, categories: tuple[str, ...], cfg: LifetimeConfig
) -> pl.DataFrame:
    """Eligible users x months 0..months-1: payments in each category and in total.

    Every eligible user has a row for every month, with zeros when inactive.
    `categorized` counts the payments in a category; `none` the rest.
    """
    eligible = tl.filter(pl.col("eligible") & (pl.col("month") < cfg.months))
    counts = eligible.group_by("user", "month").agg(
        pl.len().alias("payments"),
        *[(pl.col("category") == k).sum().alias(k) for k in categories],
    )
    grid = (
        tl.filter(pl.col("eligible"))
        .select("user")
        .unique()
        .join(pl.DataFrame({"month": range(cfg.months)}, schema={"month": pl.Int64}), how="cross")
    )
    out = grid.join(counts, on=["user", "month"], how="left").fill_null(0)
    return (
        out.with_columns(pl.sum_horizontal(categories).alias("categorized"))
        .with_columns((pl.col("payments") - pl.col("categorized")).alias(UNCATEGORIZED))
        .sort("user", "month")
    )


def profile_by_month(monthly: pl.DataFrame, categories: tuple[str, ...]) -> pl.DataFrame:
    """Q2: average category shares by lifetime month, two ways.

    A user's shares in a month are their payments in each category over all
    their payments that month, with uncategorized payments as a category of
    their own (`none`), as in 2020; an active user's shares add up to 1.

    - `active`: among users with at least one payment that month.
    - `all users`: over every eligible user, counting an inactive user as 0 in
      every category (the 2020 notebook's average). Its shares add up to the
      share of users active that month, so its fall is churn.
    """
    keys = (*categories, UNCATEGORIZED)
    shares = monthly.with_columns(
        [
            pl.when(pl.col("payments") > 0)
            .then(pl.col(k) / pl.col("payments"))
            .otherwise(0.0)
            .alias(k)
            for k in keys
        ]
    )
    active = (
        shares.filter(pl.col("payments") > 0)
        .group_by("month")
        .agg(pl.len().alias("users"), *[pl.col(k).mean() for k in keys])
        .with_columns(pl.lit("active").alias("average"))
    )
    everyone = (
        shares.group_by("month")
        .agg(pl.len().alias("users"), *[pl.col(k).mean() for k in keys])
        .with_columns(pl.lit("all users").alias("average"))
    )
    long = pl.concat([active, everyone]).unpivot(
        index=["average", "month", "users"],
        on=list(keys),
        variable_name="category",
        value_name="share",
    )
    return long.sort("average", "category", "month")


def activity_by_month(monthly: pl.DataFrame) -> pl.DataFrame:
    """Per lifetime month: share of eligible users with any payment (active), the share
    with a categorized one, and mean payments."""
    return (
        monthly.group_by("month")
        .agg(
            (pl.col("payments") > 0).mean().alias("active_share"),
            (pl.col("categorized") > 0).mean().alias("categorized_share"),
            pl.col("payments").mean().alias("mean_payments"),
        )
        .sort("month")
    )
