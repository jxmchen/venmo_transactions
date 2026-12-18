"""Exact social features at each prediction point, in DuckDB SQL.

For user u at prediction point t (the end of u's lifetime month t):

- `friends`: users u has paid or been paid by on or before that day;
- `friends_of_friends`: their friends as of the same day, excluding u and u's
  own friends;
- `friends_payments`: payments the friends made **with others than u** during
  u's month t (u's own calendar window, not each friend's month t);
- `friends_share_<category>`: the friends' pooled mix of the categorized
  payments they **made** to others up to that day, and
  `friends_share_uncategorized` (uncategorized over all they made). Payer side
  only: a payment's description reflects the payer.

"Pooled" means summed over friends, so a heavy-paying friend weighs more, and
a payment between two of u's friends counts once for each of them.

These are exact: no snapshot, no future payment.
"""

from __future__ import annotations

import re

import duckdb
import polars as pl

from .config import LifetimeConfig
from .dictionary import UNCATEGORIZED

_IDENTIFIER = re.compile(r"[a-z][a-z0-9_]*")


def check_categories(classified: pl.DataFrame, categories: tuple[str, ...]) -> None:
    """Every payment is one of the keys or uncategorized, never null.

    Both engines count "categorized" as "not uncategorized"; this keeps that the
    same as "one of the keys".
    """
    allowed = {*categories, UNCATEGORIZED}
    seen = classified["category"]
    if seen.null_count():
        raise ValueError("some payments have no category (null)")
    bad = sorted(set(seen.unique().to_list()) - allowed)
    if bad:
        raise ValueError(f"categories that aren't keys: {bad}")


def check_keys(categories: tuple[str, ...]) -> None:
    """Category keys go into SQL text: allow only lower-case identifiers."""
    bad = [k for k in categories if _IDENTIFIER.fullmatch(k) is None]
    if bad:
        raise ValueError(f"category keys must be lower-case identifiers: {bad}")


def points(first: pl.DataFrame, cfg: LifetimeConfig) -> pl.DataFrame:
    """Eligible users x prediction points t = 0 .. months-2, with their dates.

    cutoff: the last day of month t (the prediction day); window_start: its first day.
    """
    ts = pl.DataFrame({"t": range(cfg.months - 1)}, schema={"t": pl.Int64})
    return (
        first.filter(pl.col("eligible"))
        .select("user", "first_date")
        .join(ts, how="cross")
        .with_columns(
            (pl.col("first_date") + pl.duration(days=pl.col("t") * cfg.month_days)).alias(
                "window_start"
            ),
            (pl.col("first_date") + pl.duration(days=(pl.col("t") + 1) * cfg.month_days - 1)).alias(
                "cutoff"
            ),
        )
        .with_columns(pl.col("window_start", "cutoff").cast(pl.Date))
        .sort("user", "t")
    )


def features(
    pts: pl.DataFrame,
    stacked: pl.DataFrame,
    friendships: pl.DataFrame,
    categories: tuple[str, ...],
) -> pl.DataFrame:
    """One row per (user, t) in `pts` with the social features above."""
    check_keys(categories)  # they are written into the SQL below
    edges = pl.concat(
        [
            friendships.select(pl.col("a").alias("u"), pl.col("b").alias("f"), "since"),
            friendships.select(pl.col("b").alias("u"), pl.col("a").alias("f"), "since"),
        ]
    )
    pay = stacked.select("user", "counterpart", "date", "category", "role")
    # mixes from the payments friends made (payer side), as in network.mixes
    share_sql = ",\n".join(
        f"coalesce(sum(CASE WHEN made AND category = '{k}' THEN 1 ELSE 0 END)::DOUBLE "
        f"/ nullif(sum(CASE WHEN made AND category <> 'none' THEN 1 ELSE 0 END), 0), 0) "
        f"AS friends_share_{k}"
        for k in categories
    )
    share_cols = ", ".join(
        f"coalesce(fpay.friends_share_{k}, 0) AS friends_share_{k}" for k in categories
    )
    con = duckdb.connect()
    try:
        con.register("pts", pts.select("user", "t", "window_start", "cutoff").to_arrow())
        con.register("edges", edges.to_arrow())
        con.register("pay", pay.to_arrow())
        # only the checked category keys are interpolated
        query = f"""
        WITH fr AS (
            SELECT p.user, p.t, p.window_start, p.cutoff, e.f
            FROM pts p JOIN edges e ON e.u = p.user AND e.since <= p.cutoff
        ),
        n_fr AS (SELECT user, t, count(*) AS friends FROM fr GROUP BY user, t),
        fof AS (
            SELECT fr.user, fr.t, count(DISTINCT e.f) AS friends_of_friends
            FROM fr JOIN edges e ON e.u = fr.f AND e.since <= fr.cutoff
            WHERE e.f <> fr.user
              AND NOT EXISTS (
                SELECT 1 FROM fr AS own
                WHERE own.user = fr.user AND own.t = fr.t AND own.f = e.f
              )
            GROUP BY fr.user, fr.t
        ),
        fpay AS (
            SELECT fr.user, fr.t,
                   sum(CASE WHEN q.date >= fr.window_start THEN 1 ELSE 0 END) AS friends_payments,
                   count(*) AS friends_payments_to_date,
                   coalesce(
                       sum(CASE WHEN made AND q.category = 'none' THEN 1 ELSE 0 END)::DOUBLE
                       / nullif(sum(CASE WHEN made THEN 1 ELSE 0 END), 0), 0)
                       AS friends_share_uncategorized,
                   {share_sql}
            FROM fr JOIN (SELECT *, role = 'payer' AS made FROM pay) q
              ON q.user = fr.f AND q.counterpart <> fr.user AND q.date <= fr.cutoff
            GROUP BY fr.user, fr.t
        )
        SELECT p.user, p.t,
               coalesce(n_fr.friends, 0) AS friends,
               coalesce(fof.friends_of_friends, 0) AS friends_of_friends,
               coalesce(fpay.friends_payments, 0) AS friends_payments,
               coalesce(fpay.friends_payments_to_date, 0) AS friends_payments_to_date,
               coalesce(fpay.friends_share_uncategorized, 0) AS friends_share_uncategorized,
               {share_cols}
        FROM pts p
        LEFT JOIN n_fr USING (user, t)
        LEFT JOIN fof USING (user, t)
        LEFT JOIN fpay USING (user, t)
        ORDER BY p.user, p.t
        """  # noqa: S608
        out: pl.DataFrame = con.sql(query).pl()
    finally:
        con.close()
    # DuckDB's sum() is a DECIMAL: cast first, then divide (dividing decimals rounds)
    return out.with_columns(
        pl.col(
            "friends", "friends_of_friends", "friends_payments", "friends_payments_to_date"
        ).cast(pl.Int64)
    ).with_columns(
        (pl.col("friends_payments") / pl.col("friends").clip(lower_bound=1)).alias(
            "friends_payments_mean"
        ),
    )
