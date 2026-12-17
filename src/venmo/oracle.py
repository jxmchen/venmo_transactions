"""The oracle: a user's expected future count given the generator's hidden state.

Given every user's true rate, active window and friends, the future count is
Poisson with a known mean, and the user's history adds nothing. That mean is
the best possible prediction in expectation.

It is estimated by simulation rather than by formula: the payment step of the
generator (`generator.payments`) is re-run from the same hidden state with
fresh random draws, and each user's count in the target window is averaged
over the replicates. That reuses the generator's own rules (a payee must be an
active friend; a payment with none is dropped), so the oracle can't drift from
them. With R replicates the estimate adds noise of variance mean / R.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from .config import Config, LifetimeConfig
from .synth import generator


def _counts_by_month(
    lat: generator.Latent,
    payer: np.ndarray,
    payee: np.ndarray,
    day: np.ndarray,
    first_day: pl.DataFrame,
    cfg: LifetimeConfig,
) -> pl.DataFrame:
    """Payments (either side) per eligible user and lifetime month 0 .. months-1."""
    whole_day = np.floor(day).astype(np.int64)  # payments land on calendar days
    sides = pl.DataFrame(
        {
            "user": np.concatenate([lat.ids[payer], lat.ids[payee]]),
            "day": np.concatenate([whole_day, whole_day]),
        }
    )
    return (
        sides.join(first_day, on="user")
        .with_columns(((pl.col("day") - pl.col("first_day")) // cfg.month_days).alias("month"))
        .filter((pl.col("month") >= 0) & (pl.col("month") < cfg.months))
        .group_by("user", "month")
        .len("payments")
    )


def expected(
    cfg: Config,
    seed: int,
    influence: float,
    first: pl.DataFrame,
    replicates: int,
) -> pl.DataFrame:
    """user, t and `oracle`: the expected payments in months t+1 .. months-1.

    `first` has user and first_date for the users to score (eligible users);
    `influence` is the dataset's influence (0 for the no-influence variant).
    """
    life = cfg.lifetime
    lat = generator.latent(cfg.synth, seed, influence=influence)
    start = pl.lit(cfg.synth.start).str.to_date()
    first_day = first.select(
        "user", (pl.col("first_date") - start).dt.total_days().alias("first_day")
    )
    total = pl.DataFrame(schema={"user": pl.Int64, "month": pl.Int64, "payments": pl.UInt32})
    for r in range(replicates):
        rng = np.random.default_rng([seed, 7_919, r])  # independent of the data's own draws
        payer, payee, day = generator.payments(lat, rng)
        counts = _counts_by_month(lat, payer, payee, day, first_day, life)
        # keep a running total, so memory doesn't grow with the replicates
        total = (
            pl.concat([total, counts], how="vertical_relaxed")
            .group_by("user", "month")
            .agg(pl.col("payments").sum())
        )
    by_month = total.select("user", "month", (pl.col("payments") / replicates).alias("mean"))
    grid = first.select("user").join(
        pl.DataFrame({"t": range(life.months - 1)}, schema={"t": pl.Int64}), how="cross"
    )
    # expected count after t = sum of the monthly means for months > t
    future = (
        grid.join(by_month, on="user", how="left")
        .filter(pl.col("month") > pl.col("t"))
        .group_by("user", "t")
        .agg(pl.col("mean").sum().alias("oracle"))
    )
    return (
        grid.join(future, on=["user", "t"], how="left")
        .with_columns(pl.col("oracle").fill_null(0.0))
        .sort("user", "t")
    )
