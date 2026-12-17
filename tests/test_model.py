from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from venmo import config, model


def test_poisson_deviance() -> None:
    y = np.array([0.0, 2.0, 3.0])
    mu = np.array([1.0, 2.0, 1.0])
    expected = [2 * 1.0, 0.0, 2 * (3 * np.log(3) - 2)]
    np.testing.assert_allclose(model.poisson_deviance(y, mu), expected)
    assert np.isinf(model.poisson_deviance(np.array([1.0]), np.array([0.0])))[0]


def test_user_folds_are_balanced_and_stable() -> None:
    users = pl.Series([5, 3, 9, 1, 7, 3, 5])
    f = model.user_folds(users, 2, seed=0)
    assert f.height == 5
    assert sorted(f["fold"].value_counts()["count"].to_list()) == [2, 3]
    assert f.equals(model.user_folds(users, 2, seed=0))


def test_cohort_split_and_pace() -> None:
    d = date(2016, 1, 1)
    frame = pl.DataFrame(
        {
            "first_date": [d, d + timedelta(days=10), d + timedelta(days=100)],
            "t": [0, 0, 10],
            "payments_per_day": [0.1, 0.2, 0.3],
        }
    )
    assert model.cohort_split(frame).to_list() == [False, False, True]
    cfg = config.load().lifetime
    np.testing.assert_allclose(
        model.pace(frame, cfg), [0.1 * 330, 0.2 * 330, 0.3 * 30]
    )  # t = 10: month 11 is left


def test_paired_bootstrap_resamples_users() -> None:
    users = np.repeat(np.arange(200), 2)
    rng = np.random.default_rng(0)
    a = rng.normal(1.0, 1.0, 400)
    b = a - 0.5  # b is better by exactly 0.5 on every row
    mean, lo, hi = model.paired_bootstrap(users, a, b, 200, seed=1)
    assert mean == pytest.approx(0.5)
    assert lo == pytest.approx(0.5) and hi == pytest.approx(0.5)
    mean, lo, hi = model.paired_bootstrap(users, a, rng.normal(1.0, 1.0, 400), 200, seed=1)
    assert lo < mean < hi


def test_models_predict_counts_and_metrics_skip_zero_deviance() -> None:
    cfg = config.load().with_overrides("model", hgb_max_iter=20)
    rng = np.random.default_rng(0)
    n = 400
    x = rng.random(n)
    frame = pl.DataFrame(
        {
            "user": np.arange(n),
            "t": np.zeros(n, dtype=np.int64),
            "first_date": [date(2016, 1, 1) + timedelta(days=int(i % 50)) for i in range(n)],
            "payments_per_day": x / 10,
            "x": x,
            "target": rng.poisson(1 + 4 * x),
        }
    )
    folds = model.user_folds(frame["user"], 3, seed=0)
    p = model.predict_point(frame, {"one": ("x",)}, cfg, folds)
    assert p.height == n
    assert (p["cv:hgb:one"] > 0).all()
    assert p["cohort:glm:one"].null_count() == int((~p["later"]).sum())
    m = model.metrics(model.with_errors(model.long(p)), ["scheme", "model", "set"])
    cv = {r["model"]: r for r in m.filter(pl.col("scheme") == "cv").iter_rows(named=True)}
    assert cv["zero"]["deviance"] is None
    assert cv["glm"]["deviance"] < cv["pace"]["deviance"]


def test_cv_predictions_never_see_their_own_targets() -> None:
    cfg = config.load().with_overrides("model", hgb_max_iter=20)
    rng = np.random.default_rng(1)
    n = 300
    x = rng.random(n)
    frame = pl.DataFrame(
        {
            "user": np.arange(n),
            "t": np.zeros(n, dtype=np.int64),
            "first_date": [date(2016, 1, 1)] * n,
            "payments_per_day": x / 10,
            "x": x,
            "target": rng.poisson(1 + 4 * x),
        }
    )
    folds = model.user_folds(frame["user"], 3, seed=0)
    test = folds.filter(pl.col("fold") == 0)["user"]
    changed = frame.with_columns(
        pl.when(pl.col("user").is_in(test.implode()))
        .then(pl.col("target") * 10 + 7)
        .otherwise(pl.col("target"))
        .alias("target")
    )
    a = model.predict_point(frame, {"one": ("x",)}, cfg, folds).filter(pl.col("fold") == 0)
    b = model.predict_point(changed, {"one": ("x",)}, cfg, folds).filter(pl.col("fold") == 0)
    for col in ("cv:glm:one", "cv:hgb:one", "cv:mean:-"):
        np.testing.assert_allclose(a[col].to_numpy(), b[col].to_numpy())
