from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from venmo import config, oracle, truth
from venmo.synth import generator


def _rows(effect: float) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    parts = []
    for seed in (1, 2, 3):
        for level in (0.0, 0.5, 1.0):
            n = 300
            parts.append(
                pl.DataFrame(
                    {
                        "part": ["social"] * n,
                        "seed": [seed] * n,
                        "level": [level] * n,
                        "scheme": ["cv"] * (n // 2) + ["cohort"] * (n // 2),
                        "user": np.arange(n),
                        "t": np.zeros(n, dtype=np.int64),
                        "gain": rng.normal(0.1 + effect * level, 0.05, n),
                        "base": np.full(n, 2.0),
                    }
                )
            )
    return pl.concat(parts)


def test_a_growing_gain_is_recovered() -> None:
    for v in truth.judge(_rows(effect=0.2), resamples=200, seed=0):
        assert v.recovered
        assert v.contrast == pytest.approx(0.2, abs=0.03)
        assert v.contrast_lo > 0
        assert v.table["level"].to_list() == [0.0, 0.5, 1.0]
        assert v.seed_t_lo < v.contrast < v.seed_t_hi
        assert v.table["relative"][2] == pytest.approx((0.1 + 0.2) / 2.0, abs=0.02)


def test_no_effect_is_not_recovered() -> None:
    assert not any(v.recovered for v in truth.judge(_rows(effect=0.0), resamples=200, seed=0))


def test_the_oracle_matches_the_simulated_mean(small_cfg: config.Config) -> None:
    # the oracle's expected counts agree with the counts in the data itself, on average
    seed = small_cfg.run.seed
    ds = generator.generate(small_cfg.synth, seed)
    t = ds.transactions
    days = (
        pl.concat(
            [
                t.select(pl.col("user1").alias("user"), "datetime"),
                t.select(pl.col("user2").alias("user"), "datetime"),
            ]
        )
        .group_by("user")
        .agg(pl.col("datetime").min().dt.date().alias("first_date"))
        .filter(pl.col("first_date") <= pl.date(2017, 12, 1))
    )
    o = oracle.expected(small_cfg, seed, small_cfg.synth.influence, days, replicates=10)
    assert o.height == days.height * (small_cfg.lifetime.months - 1)
    assert (o["oracle"] >= 0).all()
    # monotone in t: fewer months left, fewer payments expected
    wide = o.pivot("t", index="user", values="oracle")
    assert (wide["0"] >= wide["5"]).all()
    # the data's actual counts in months 1..11 match the oracle's mean within 3%
    first = days.select("user", "first_date")
    actual = (
        pl.concat(
            [
                t.select(pl.col("user1").alias("user"), "datetime"),
                t.select(pl.col("user2").alias("user"), "datetime"),
            ]
        )
        .join(first, on="user")
        .with_columns(
            ((pl.col("datetime").dt.date() - pl.col("first_date")).dt.total_days() // 30).alias(
                "month"
            )
        )
        .filter((pl.col("month") >= 1) & (pl.col("month") <= 11))
        .height
    )
    expected_total = o.filter(pl.col("t") == 0)["oracle"].sum()
    assert actual == pytest.approx(expected_total, rel=0.03)


def test_two_levels_cannot_pass_the_order_rule() -> None:
    rows = _rows(effect=0.2).filter(pl.col("level") != 0.5)
    assert not any(v.recovered for v in truth.judge(rows, resamples=100, seed=0))


def test_the_oracle_uses_the_datas_own_conventions(small_cfg: config.Config) -> None:
    # re-running the payment step with the data's own random stream gives the data's
    # own payments, so the oracle's counting must reproduce the observed targets exactly
    from venmo import categorize, lifetime

    seed = small_cfg.run.seed
    ds = generator.generate(small_cfg.synth, seed)
    lat = generator.latent(small_cfg.synth, seed)
    payer, payee, day = generator.payments(lat, generator._streams(seed)["payments"])
    st = lifetime.stack(ds.transactions, categorize.classify(ds.transactions))
    first = lifetime.users(st, lifetime.end_date(ds.transactions), small_cfg.lifetime)
    eligible = first.filter(pl.col("eligible"))
    start = pl.lit(small_cfg.synth.start).str.to_date()
    first_day = eligible.select(
        "user", (pl.col("first_date") - start).dt.total_days().alias("first_day")
    )
    counts = oracle._counts_by_month(lat, payer, payee, day, first_day, small_cfg.lifetime)
    monthly = lifetime.monthly_counts(
        lifetime.timeline(st, first, small_cfg.lifetime), ("food",), small_cfg.lifetime
    )
    observed = monthly.filter(pl.col("payments") > 0).select("user", "month", "payments")
    both = observed.join(
        counts.with_columns(pl.col("payments").cast(pl.Int64)),
        on=["user", "month"],
        how="full",
        coalesce=True,
    )
    assert both.height > 1000
    assert both.filter(pl.col("payments") != pl.col("payments_right")).is_empty()
    assert both.null_count().sum_horizontal().item() == 0


def test_the_verdict_does_not_depend_on_row_order() -> None:
    rows = _rows(effect=0.05)
    shuffled = rows.sample(fraction=1.0, shuffle=True, seed=1)
    a = truth.judge(rows, resamples=100, seed=0)
    b = truth.judge(shuffled, resamples=100, seed=0)
    for x, y in zip(a, b, strict=True):
        assert (x.contrast_lo, x.contrast_hi) == pytest.approx(
            (y.contrast_lo, y.contrast_hi), rel=1e-12
        )
        assert x.table["lo"].to_list() == pytest.approx(y.table["lo"].to_list(), rel=1e-12)
