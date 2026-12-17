"""Q4: predicting a user's future activity, and judging the predictions honestly.

For each prediction point t there is one model per (model, feature set), fitted
on that t's rows only. Two validation schemes use the same rows:

- `cv`: K folds by user; every model and feature set uses the same folds.
- `cohort`: train on users who joined in the first half of the eligible period,
  test on the later joiners (predictions only for those).

Baselines: `zero` (no more payments), `pace` (the rate so far, kept for the
remaining days) and `mean` (the training users' mean target at that t).
Metrics: mean Poisson deviance (main), MAE and RMSE.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.base import RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .config import Config, LifetimeConfig, ModelConfig

MODELS = ("glm", "hgb")
SCHEMES = ("cv", "cohort")
# a prediction is never below this: Poisson deviance needs a positive mean
FLOOR = 1e-6


def make(name: str, cfg: ModelConfig, seed: int) -> RegressorMixin:
    """A fresh, unfitted model."""
    if name == "glm":
        # counts and rates are skewed: log1p, then standardize (all features are >= 0)
        model: RegressorMixin = make_pipeline(
            FunctionTransformer(np.log1p),
            StandardScaler(),
            PoissonRegressor(alpha=cfg.glm_alpha, max_iter=1000),
        )
        return model
    if name == "hgb":
        return HistGradientBoostingRegressor(
            loss="poisson",
            learning_rate=cfg.hgb_learning_rate,
            max_iter=cfg.hgb_max_iter,
            max_leaf_nodes=cfg.hgb_max_leaf_nodes,
            min_samples_leaf=cfg.hgb_min_samples_leaf,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=seed,
        )
    raise ValueError(f"unknown model {name!r}")


def user_folds(users: pl.Series, k: int, seed: int) -> pl.DataFrame:
    """user -> fold, balanced and reproducible."""
    unique = np.sort(users.unique().to_numpy())
    order = np.random.default_rng(seed).permutation(len(unique))
    fold = np.empty(len(unique), dtype=np.int64)
    fold[order] = np.arange(len(unique)) % k
    return pl.DataFrame({"user": unique, "fold": fold})


def cohort_split(frame: pl.DataFrame) -> pl.Series:
    """True for the later joiners: first_date after the middle of the eligible period."""
    lo, hi = frame["first_date"].min(), frame["first_date"].max()
    middle = lo + (hi - lo) / 2  # type: ignore[operator]
    return frame["first_date"] > middle


def pace(frame: pl.DataFrame, cfg: LifetimeConfig) -> np.ndarray:
    """The rate so far, kept up for the rest of the horizon."""
    remaining = (cfg.months - 1 - frame["t"].to_numpy()) * cfg.month_days
    out: np.ndarray = frame["payments_per_day"].to_numpy() * remaining
    return out


def _splits(fold: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    for f in np.unique(fold):
        yield np.flatnonzero(fold != f), np.flatnonzero(fold == f)


@dataclass(frozen=True)
class Predictions:
    """Out-of-sample predictions for one prediction point: one column per model x set."""

    rows: pl.DataFrame  # user, t, target, fold, later (cohort test), and prediction columns


def predict_point(
    frame: pl.DataFrame,
    sets: dict[str, tuple[str, ...]],
    cfg: Config,
    folds: pl.DataFrame,
    models: tuple[str, ...] = MODELS,
) -> pl.DataFrame:
    """Rows of one t with `<scheme>:<model>:<set>` prediction columns and baselines.

    cohort predictions are null for the earlier joiners (the training users).
    """
    df = frame.join(folds, on="user", how="left").sort("user")
    y = df["target"].to_numpy().astype(np.float64)
    fold = df["fold"].to_numpy()
    later = cohort_split(df).to_numpy()
    seed = cfg.run.seed
    cols: dict[str, np.ndarray] = {}
    for model_name in models:
        for set_name, features in sets.items():
            x = df.select(features).to_numpy().astype(np.float64)
            cv = np.empty(len(y))
            for train, test in _splits(fold):
                m = make(model_name, cfg.model, seed).fit(x[train], y[train])
                cv[test] = m.predict(x[test])
            cohort = np.full(len(y), np.nan)
            if later.any() and (~later).any():
                m = make(model_name, cfg.model, seed).fit(x[~later], y[~later])
                cohort[later] = m.predict(x[later])
            cols[f"cv:{model_name}:{set_name}"] = np.maximum(cv, FLOOR)
            cols[f"cohort:{model_name}:{set_name}"] = np.maximum(cohort, FLOOR)
    mean_cv = np.empty(len(y))
    for train, test in _splits(fold):
        mean_cv[test] = y[train].mean()
    cols["cv:mean:-"] = np.maximum(mean_cv, FLOOR)
    train_mean = float(y[~later].mean()) if (~later).any() else np.nan
    cols["cohort:mean:-"] = np.where(later, max(train_mean, FLOOR), np.nan)
    base = pace(df, cfg.lifetime)
    for scheme in SCHEMES:
        cols[f"{scheme}:pace:-"] = np.where(
            later | (scheme == "cv"), np.maximum(base, FLOOR), np.nan
        )
        cols[f"{scheme}:zero:-"] = np.where(later | (scheme == "cv"), 0.0, np.nan)
    return df.select("user", "t", "target", "fold").with_columns(
        pl.Series("later", later),
        *[pl.Series(k, v).fill_nan(None) for k, v in cols.items()],
    )


def poisson_deviance(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Per-row Poisson deviance (infinite where mu = 0 < y)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0, y * np.log(y / mu), 0.0)
    out: np.ndarray = 2 * (term - (y - mu))
    return out


def long(predictions: pl.DataFrame) -> pl.DataFrame:
    """Prediction columns as rows: user, t, target, scheme, model, set, prediction."""
    value_cols = [c for c in predictions.columns if c.count(":") == 2]
    return (
        predictions.unpivot(
            index=["user", "t", "target"], on=value_cols, variable_name="key", value_name="pred"
        )
        .drop_nulls("pred")
        .with_columns(pl.col("key").str.split_exact(":", 2).alias("k"))
        .unnest("k")
        .rename({"field_0": "scheme", "field_1": "model", "field_2": "set"})
        .drop("key")
    )


def with_errors(rows: pl.DataFrame) -> pl.DataFrame:
    """Adds per-row deviance, absolute and squared error."""
    y = rows["target"].to_numpy().astype(np.float64)
    mu = rows["pred"].to_numpy()
    return rows.with_columns(
        pl.Series("deviance", poisson_deviance(y, mu)),
        pl.Series("abs_error", np.abs(y - mu)),
        pl.Series("sq_error", (y - mu) ** 2),
    )


def metrics(errors: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Mean deviance, MAE and RMSE; deviance is null for the zero baseline."""
    return (
        errors.group_by(by)
        .agg(
            pl.len().alias("rows"),
            pl.when(pl.col("model") != "zero")
            .then(pl.col("deviance"))
            .otherwise(None)
            .mean()
            .alias("deviance"),
            pl.col("abs_error").mean().alias("mae"),
            pl.col("sq_error").mean().sqrt().alias("rmse"),
        )
        .sort(by)
    )


def paired_bootstrap(
    users: np.ndarray, a: np.ndarray, b: np.ndarray, resamples: int, seed: int
) -> tuple[float, float, float]:
    """Mean of a - b and its 95% interval, resampling users (all their rows together).

    `a` and `b` are per-row errors of two predictions on the same rows.
    """
    codes, inverse = np.unique(users, return_inverse=True)
    diff_by_user = np.bincount(inverse, weights=a - b, minlength=len(codes))
    rows_by_user = np.bincount(inverse, minlength=len(codes)).astype(np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(resamples)
    for r in range(resamples):
        weight = np.bincount(rng.integers(0, len(codes), len(codes)), minlength=len(codes))
        means[r] = (weight @ diff_by_user) / (weight @ rows_by_user)
    point = float(diff_by_user.sum() / rows_by_user.sum())
    lo, hi = np.quantile(means, [0.025, 0.975])
    return point, float(lo), float(hi)
