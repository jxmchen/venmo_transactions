"""Q5: does the method recover the planted influence?

The social gain is the Poisson deviance of feature set "spending" (RF +
spending) minus that of set "friends" (everything), for the boosted model,
averaged over prediction points 0 .. points-1. Payments are shared between
friends, so the gain is positive even with no influence; the test is whether
it grows with the planted influence (docs/analysis_plan.md, "Truth recovery").

Datasets are made in memory at `[truth] scale`, for every seed x level. Within
a seed every level shares the latent users, network and tastes; the users seen
in the data, and so analysed, differ a little (a user with a low lift may never
pay), and so does the eligible cohort's volume.

Beyond the pre-registered verdict, the gain is split into its two halves:
`network` (spending -> network: the user's own friends, friends of friends,
clustering, PageRank, community) and `friends` (network -> friends: friends'
activity and spending). The generator's influence score grows with the number
of friends (friends are biased toward active users), so the network half can
carry it without any friend's activity. This split was added after the review
of the first model results; it describes, it doesn't change the verdict.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from . import categorize, dictionary, features, model
from .config import Config
from .synth import generator

BASE = "spending"
MIDDLE = "network"
FULL = "friends"
MODEL = "hgb"
# the pre-registered gain, then its two halves
PARTS = {"social": (BASE, FULL), "network": (BASE, MIDDLE), "friends": (MIDDLE, FULL)}


def seeds(cfg: Config) -> list[int]:
    return [cfg.run.seed + i + 1 for i in range(cfg.truth.seeds)]


def gains(cfg: Config, seed: int, level: float) -> pl.DataFrame:
    """Per (part, scheme, user, t < points): the deviance gain of each part, and the
    base set's deviance (for gains relative to it)."""
    small = cfg.with_overrides("synth", scale=cfg.truth.scale)
    influence = level * cfg.synth.influence
    ds = generator.generate(small.synth, seed, influence=influence)
    keys = dictionary.load().keys
    classified = categorize.classify(ds.transactions)
    frame = features.build(ds.transactions, classified, keys, small.lifetime, seed)
    all_sets = features.feature_sets(keys)
    sets = {name: all_sets[name] for name in (BASE, MIDDLE, FULL)}
    run = small.with_overrides("run", seed=seed)
    folds = model.user_folds(frame["user"], small.model.folds, seed)
    parts = []
    for t in range(cfg.truth.points):
        p = model.predict_point(frame.filter(pl.col("t") == t), sets, run, folds, models=(MODEL,))
        parts.append(model.with_errors(model.long(p)))
    errors = pl.concat(parts).filter(pl.col("model") == MODEL)
    wide = errors.pivot("set", index=["scheme", "user", "t"], values="deviance")
    return pl.concat(
        [
            wide.select(
                pl.lit(part).alias("part"),
                pl.lit(seed).alias("seed"),
                pl.lit(level).alias("level"),
                "scheme",
                "user",
                "t",
                (pl.col(without) - pl.col(with_)).alias("gain"),
                pl.col(BASE).alias("base"),
            )
            for part, (without, with_) in PARTS.items()
        ]
    )


def _seed_user_means(rows: pl.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """seed -> (sum of gains per user, rows per user)."""
    out = {}
    for (s,), part in rows.partition_by("seed", as_dict=True).items():
        # sorted: the resample indices must pick the same users on every run
        by_user = part.group_by("user").agg(pl.col("gain").sum(), pl.len()).sort("user")
        out[int(s)] = (by_user["gain"].to_numpy(), by_user["len"].to_numpy().astype(np.float64))
    return out


def _resampled_means(
    rows: pl.DataFrame, chosen: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Two-stage bootstrap of the mean gain: the seeds in each row of `chosen`,
    then users within each seed. The same `chosen` is used for every level, so
    differences between levels are paired on seeds."""
    per_seed = _seed_user_means(rows)
    out = np.empty(len(chosen))
    for r, picked in enumerate(chosen):
        means = []
        for s in picked:
            g, n = per_seed[int(s)]
            w = np.bincount(rng.integers(0, len(g), len(g)), minlength=len(g))
            means.append((w @ g) / (w @ n))
        out[r] = np.mean(means)
    return out


def _mean(rows: pl.DataFrame) -> float:
    """Mean over seeds of each seed's mean gain per row."""
    per = rows.group_by("seed").agg(pl.col("gain").mean())
    return float(per["gain"].mean())  # type: ignore[arg-type]


def _relative(rows: pl.DataFrame) -> float:
    """Gain as a share of the base set's deviance, averaged over seeds."""
    per = rows.group_by("seed").agg((pl.col("gain").sum() / pl.col("base").sum()).alias("r"))
    return float(per["r"].mean())  # type: ignore[arg-type]


def _seed_t_interval(rows: pl.DataFrame, low: float, top: float) -> tuple[float, float]:
    """95% t-interval of the contrast from the per-seed contrasts (a check on the bootstrap)."""
    from scipy import stats

    per = (
        rows.filter(pl.col("level").is_in([low, top]))
        .group_by("seed", "level")
        .agg(pl.col("gain").mean())
        .pivot("level", index="seed", values="gain")
    )
    diffs = (per[str(top)] - per[str(low)]).to_numpy()
    half = stats.t.ppf(0.975, len(diffs) - 1) * diffs.std(ddof=1) / np.sqrt(len(diffs))
    return float(diffs.mean() - half), float(diffs.mean() + half)


@dataclass(frozen=True)
class Verdict:
    part: str
    scheme: str
    table: pl.DataFrame  # level, gain, lo, hi, relative
    contrast: float  # gain at the top level minus gain at 0
    contrast_lo: float
    contrast_hi: float
    seed_t_lo: float  # the same contrast's t-interval over seeds
    seed_t_hi: float
    ordered: bool  # middle levels fall between the ends
    recovered: bool  # the pre-registered rule (only meaningful for part "social")


def judge(rows: pl.DataFrame, resamples: int, seed: int) -> list[Verdict]:
    """The pre-registered reading, per part and validation scheme."""
    verdicts = []
    parts = sorted(rows["part"].unique().to_list())
    for name, scheme in [(p, s) for p in parts for s in model.SCHEMES]:
        part = rows.filter((pl.col("scheme") == scheme) & (pl.col("part") == name))
        levels = sorted(part["level"].unique().to_list())
        rng = np.random.default_rng(seed)
        all_seeds = np.asarray(sorted(part["seed"].unique().to_list()))
        chosen = rng.choice(all_seeds, size=(resamples, len(all_seeds)), replace=True)
        draws = {
            lv: _resampled_means(part.filter(pl.col("level") == lv), chosen, rng) for lv in levels
        }
        table = pl.DataFrame(
            {
                "level": levels,
                "gain": [_mean(part.filter(pl.col("level") == lv)) for lv in levels],
                "lo": [float(np.quantile(draws[lv], 0.025)) for lv in levels],
                "hi": [float(np.quantile(draws[lv], 0.975)) for lv in levels],
                "relative": [_relative(part.filter(pl.col("level") == lv)) for lv in levels],
            }
        )
        low, top = levels[0], levels[-1]
        diff = draws[top] - draws[low]
        gain = dict(zip(table["level"].to_list(), table["gain"].to_list(), strict=True))
        contrast = gain[top] - gain[low]
        lo, hi = (float(x) for x in np.quantile(diff, [0.025, 0.975]))
        ordered = len(levels) > 2 and all(gain[low] <= gain[lv] <= gain[top] for lv in levels[1:-1])
        t_lo, t_hi = _seed_t_interval(part, low, top)
        verdicts.append(
            Verdict(
                name,
                scheme,
                table,
                contrast,
                lo,
                hi,
                t_lo,
                t_hi,
                ordered,
                recovered=lo > 0 and ordered,
            )
        )
    return verdicts
