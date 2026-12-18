"""Parity: the Spark engine must give the main engine's numbers on the same data."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from venmo import categorize, config, dictionary, features, network
from venmo.synth import generator

# CI's spark job sets REQUIRE_SPARK=1: there a missing extra or Java is a failure
REQUIRED = os.environ.get("REQUIRE_SPARK") == "1"

if not REQUIRED:
    pytest.importorskip("pyspark")
    pytest.importorskip("graphframes")

from venmo import spark_engine  # noqa: E402

try:
    spark_engine._java_home()
except spark_engine.SparkUnavailableError:  # pragma: no cover - depends on the machine
    if REQUIRED:
        raise
    pytest.skip("Spark needs Java 17 or 21", allow_module_level=True)

pytestmark = pytest.mark.spark


@pytest.fixture(scope="module")
def small() -> tuple[config.Config, pl.DataFrame, pl.DataFrame]:
    cfg = config.load().with_overrides("synth", scale=0.002)
    t = generator.generate(cfg.synth, cfg.run.seed).transactions
    return cfg, t, categorize.classify(t)


def test_spark_features_equal_the_main_engine(
    small: tuple[config.Config, pl.DataFrame, pl.DataFrame],
) -> None:
    cfg, t, c = small
    keys = dictionary.load().keys
    main = features.build(t, c, keys, cfg.lifetime, cfg.run.seed)
    spark = spark_engine.features(t, c, keys, cfg.lifetime)
    assert spark.height == main.height
    both = main.join(spark, on=["user", "t"], suffix="_spark", how="full", coalesce=True)
    assert both.filter(pl.col("target").is_null() | pl.col("target_spark").is_null()).is_empty()
    compared = [c for c in spark.columns if c not in {"user", "t"}]
    # everything but the snapshot metrics (Leiden, weighted PageRank) and dates
    assert set(main.columns) - set(spark.columns) == {
        "clustering",
        "pagerank_n",
        "community_size",
        "first_date",
        "cutoff",
    }
    for col in compared:
        np.testing.assert_allclose(
            both[col].cast(pl.Float64).to_numpy(),
            both[f"{col}_spark"].cast(pl.Float64).to_numpy(),
            rtol=1e-12,
            atol=1e-12,
            err_msg=col,
        )


def test_graphframes_degrees_and_clustering_equal_igraph(
    small: tuple[config.Config, pl.DataFrame, pl.DataFrame],
) -> None:
    _, t, _ = small
    g = network.build(network.pairs(t))
    ref = pl.DataFrame(
        {
            "user": g.users,
            "degree": np.asarray(g.graph.degree(), dtype=np.int64),
            "clustering": np.asarray(g.graph.transitivity_local_undirected(mode="zero")),
        }
    )
    spark = spark_engine.degrees_and_triangles(t)
    both = ref.join(spark, on="user", suffix="_spark", how="full", coalesce=True)
    assert both.height == ref.height
    assert (both["degree"] == both["degree_spark"]).all()
    np.testing.assert_allclose(both["clustering"], both["clustering_spark"], atol=1e-12)


def test_the_spark_stage_reports_parity(
    small_config_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from venmo import cli

    text = (
        small_config_file.read_text()
        .replace("oracle_replicates = 200\n", "oracle_replicates = 2\n")
        .replace("hgb_max_iter = 300\n", "hgb_max_iter = 10\n")
    )
    small_config_file.write_text(text)
    args = ["--config", str(small_config_file)]
    for stage in (["generate", "--variant", "main"], ["categorize", "--variant", "main"]):
        assert cli.main([*args, *stage]) == 0
    assert cli.main([*args, "model", "--variant", "main"]) == 0
    assert cli.main([*args, "spark"]) == 0
    assert "-> parity" in capsys.readouterr().out


def test_a_bad_java_home_is_a_clean_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JAVA_HOME", "/nonexistent")
    with pytest.raises(spark_engine.SparkUnavailableError, match="no bin/java"):
        spark_engine._java_home()
