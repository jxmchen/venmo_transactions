"""The showcase engine: the same features in PySpark, and the network in GraphFrames.

Its SQL is built with f-strings, but only from integers in the config and
category keys that `social.check_keys` allows (ruff's S608 is off for this file).

Optional (`uv sync --extra spark`, Java 17 or 21). The main engine is Polars +
DuckDB; this one exists to show the same pipeline at Spark's scale, and a parity
test (tests/test_spark.py) requires it to give the main engine's numbers on the
same data.

Covered: the target, RF and spending features, the exact friend features, and
the network's degree and triangle counts (GraphFrames). Not covered: Leiden
communities (Spark has no equivalent) and weighted PageRank (GraphFrames'
PageRank is unweighted), so snapshot metrics stay in the main engine.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import polars as pl

from .config import LifetimeConfig
from .dictionary import UNCATEGORIZED
from .features import REFERENCE
from .social import check_categories, check_keys

# GraphFrames' JVM package, fetched by Spark from Maven Central on first use
GRAPHFRAMES_PACKAGE = "io.graphframes:graphframes-spark4_2.13:0.12.3"

JAVA_HOMES = (
    "/opt/homebrew/opt/openjdk@21",
    "/opt/homebrew/opt/openjdk@17",
    "/usr/local/opt/openjdk@21",
    "/usr/local/opt/openjdk@17",
    "/usr/lib/jvm/java-21-openjdk-amd64",
    "/usr/lib/jvm/java-21-openjdk-arm64",
    "/usr/lib/jvm/java-17-openjdk-amd64",
    "/usr/lib/jvm/java-17-openjdk-arm64",
    "/usr/lib/jvm/temurin-21-jdk-amd64",
)
JAVA_VERSIONS = ("21", "17")


class SparkUnavailableError(RuntimeError):
    """PySpark or a supported Java is missing."""


def _has_java(home: str | Path) -> bool:
    return Path(home, "bin", "java").is_file()


def _java_home() -> str:
    """JAVA_HOME if set (and real); else a known install, macOS's registry or `java` on PATH."""
    env = os.environ.get("JAVA_HOME")
    if env:
        if not _has_java(env):
            raise SparkUnavailableError(f"JAVA_HOME={env} has no bin/java")
        return env
    for home in JAVA_HOMES:
        if _has_java(home):
            return home
    if Path("/usr/libexec/java_home").exists():  # macOS
        for version in JAVA_VERSIONS:
            found = subprocess.run(  # noqa: S603 - fixed program and arguments
                ["/usr/libexec/java_home", "-v", version],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
            if found and _has_java(found):
                return found
    java = shutil.which("java")
    if java and java != "/usr/bin/java":  # macOS's /usr/bin/java is a stub
        root = Path(java).resolve().parent.parent
        if _has_java(root):
            return str(root)
    raise SparkUnavailableError("Spark needs Java 17 or 21: set JAVA_HOME")


@contextmanager
def session(name: str = "venmo") -> Iterator[object]:
    """A local Spark session with GraphFrames, stopped afterwards."""
    try:
        from pyspark.errors import PySparkRuntimeError
        from pyspark.sql import SparkSession
    except ImportError as e:
        raise SparkUnavailableError("install the extra: uv sync --extra spark") from e
    if SparkSession.getActiveSession() is not None:
        # its settings (GraphFrames, UTC) would be ignored, and we'd stop it afterwards
        raise SparkUnavailableError("a Spark session is already running in this process")
    home = _java_home()
    os.environ["JAVA_HOME"] = home  # read by the JVM launcher at start-up
    try:
        spark = (
            SparkSession.builder.appName(name)
            .master("local[2]")
            .config("spark.sql.shuffle.partitions", "4")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.session.timeZone", "UTC")
            .config("spark.driver.memory", "2g")
            .config("spark.jars.packages", GRAPHFRAMES_PACKAGE)
            .getOrCreate()
        )
    except PySparkRuntimeError as e:
        raise SparkUnavailableError(
            f"Spark didn't start with Java at {home} (it needs 17 or 21). On a first run it "
            f"also downloads {GRAPHFRAMES_PACKAGE} from Maven Central into ~/.ivy2.5.2. "
            f"Cause: {e}"
        ) from e
    spark.sparkContext.setLogLevel("ERROR")
    try:
        yield spark
    finally:
        spark.stop()


def _to_spark(spark: object, df: pl.DataFrame) -> object:
    # Arrow both ways (PySpark 4): no pandas needed
    return spark.createDataFrame(df.to_arrow())  # type: ignore[attr-defined]


def _to_polars(sdf: object) -> pl.DataFrame:
    out = pl.from_arrow(sdf.toArrow())  # type: ignore[attr-defined]
    if not isinstance(out, pl.DataFrame):  # pragma: no cover - a table always converts
        raise TypeError("expected a table from Spark")
    return out


def _register(spark: object, transactions: pl.DataFrame, classified: pl.DataFrame) -> None:
    pay = transactions.join(classified.select("story_id", "category"), on="story_id").select(
        "user1", "user2", pl.col("datetime").dt.date().alias("date"), "category"
    )
    if pay.height != transactions.height:  # as lifetime.stack: never drop payments quietly
        raise ValueError("every payment needs exactly one classification row")
    _to_spark(spark, pay).createOrReplaceTempView("pay")  # type: ignore[attr-defined]
    spark.sql(  # type: ignore[attr-defined]
        """
        CREATE OR REPLACE TEMP VIEW stacked AS
        SELECT user1 AS user, user2 AS counterpart, date, category, 'payer' AS role FROM pay
        UNION ALL
        SELECT user2 AS user, user1 AS counterpart, date, category, 'payee' AS role FROM pay
        """
    )
    spark.sql(  # type: ignore[attr-defined]
        """
        CREATE OR REPLACE TEMP VIEW friendships AS
        SELECT least(user1, user2) AS a, greatest(user1, user2) AS b, min(date) AS since
        FROM pay GROUP BY least(user1, user2), greatest(user1, user2)
        """
    )
    spark.sql(  # type: ignore[attr-defined]
        """
        CREATE OR REPLACE TEMP VIEW edges AS
        SELECT a AS u, b AS f, since FROM friendships
        UNION ALL SELECT b AS u, a AS f, since FROM friendships
        """
    )


def features(
    transactions: pl.DataFrame,
    classified: pl.DataFrame,
    categories: tuple[str, ...],
    cfg: LifetimeConfig,
) -> pl.DataFrame:
    """The target, RF, spending and exact friend features, in Spark SQL.

    Same rows and definitions as features.build (minus the snapshot metrics).
    """
    check_keys(categories)  # they are written into the SQL below
    check_categories(classified, categories)
    horizon = cfg.months * cfg.month_days
    shares = ",\n".join(
        f"CASE WHEN categorized > 0 THEN n_{k} / categorized ELSE 0.0 END AS share_{k}"
        for k in categories
        if k != REFERENCE
    )
    counts = ",\n".join(
        f"sum(CASE WHEN category = '{k}' THEN 1 ELSE 0 END) AS n_{k}" for k in categories
    )
    friend_shares = ",\n".join(
        f"coalesce(sum(CASE WHEN made AND category = '{k}' THEN 1 ELSE 0 END)"
        f" / nullif(sum(CASE WHEN made AND category <> '{UNCATEGORIZED}' THEN 1 ELSE 0 END), 0)"
        f", 0.0) AS friends_share_{k}"
        for k in categories
        if k != REFERENCE
    )
    friend_cols = ", ".join(
        f"coalesce(fpay.friends_share_{k}, 0.0) AS friends_share_{k}"
        for k in categories
        if k != REFERENCE
    )
    with session("venmo-features") as spark:
        _register(spark, transactions, classified)
        sql = spark.sql  # type: ignore[attr-defined]
        sql(
            f"""
            CREATE OR REPLACE TEMP VIEW users AS
            SELECT user, min(date) AS first_date FROM stacked GROUP BY user
            HAVING min(date) <= date_sub((SELECT max(date) FROM pay), {horizon - 1})
            """
        )
        sql(
            f"""
            CREATE OR REPLACE TEMP VIEW points AS
            SELECT u.user, u.first_date, t.t,
                   date_add(u.first_date, t.t * {cfg.month_days}) AS window_start,
                   date_add(u.first_date, (t.t + 1) * {cfg.month_days} - 1) AS cutoff
            FROM users u CROSS JOIN (SELECT explode(sequence(0, {cfg.months - 2})) AS t) t
            """
        )
        sql(
            f"""
            CREATE OR REPLACE TEMP VIEW timeline AS
            SELECT s.user, s.category, datediff(s.date, u.first_date) AS day,
                   floor(datediff(s.date, u.first_date) / {cfg.month_days}) AS month
            FROM stacked s JOIN users u USING (user)
            WHERE datediff(s.date, u.first_date) < {horizon}
            """
        )
        own = sql(
            f"""
            WITH so_far AS (
                SELECT p.user, p.t,
                       count(*) AS payments_so_far,
                       count(DISTINCT l.day) AS active_days,
                       ((p.t + 1) * {cfg.month_days} - 1) - max(l.day) AS days_since_last,
                       count(*) / ((p.t + 1) * {cfg.month_days}) AS payments_per_day,
                       sum(CASE WHEN l.month = p.t THEN 1 ELSE 0 END) AS payments_month_t,
                       sum(CASE WHEN l.category <> '{UNCATEGORIZED}' THEN 1 ELSE 0 END)
                           AS categorized,
                       sum(CASE WHEN l.category = '{UNCATEGORIZED}' THEN 1 ELSE 0 END)
                           AS uncategorized,
                       {counts}
                FROM points p JOIN timeline l ON l.user = p.user AND l.month <= p.t
                GROUP BY p.user, p.t
            ),
            future AS (
                SELECT p.user, p.t, count(l.user) AS target
                FROM points p LEFT JOIN timeline l ON l.user = p.user AND l.month > p.t
                GROUP BY p.user, p.t
            )
            SELECT s.user, s.t, payments_so_far, active_days, days_since_last,
                   payments_per_day, payments_month_t,
                   {shares},
                   uncategorized / payments_so_far AS share_uncategorized,
                   CASE WHEN categorized = 0 THEN 1 ELSE 0 END AS no_categorized,
                   f.target
            FROM so_far s JOIN future f USING (user, t)
            """
        )
        friends = sql(
            f"""
            WITH fr AS (
                SELECT p.user, p.t, p.window_start, p.cutoff, e.f
                FROM points p JOIN edges e ON e.u = p.user AND e.since <= p.cutoff
            ),
            n_fr AS (SELECT user, t, count(*) AS friends FROM fr GROUP BY user, t),
            reach AS (
                SELECT DISTINCT fr.user, fr.t, e.f AS g
                FROM fr JOIN edges e ON e.u = fr.f AND e.since <= fr.cutoff
                WHERE e.f <> fr.user
            ),
            fof AS (
                SELECT r.user, r.t, count(*) AS friends_of_friends
                FROM reach r LEFT ANTI JOIN fr ON fr.user = r.user AND fr.t = r.t AND fr.f = r.g
                GROUP BY r.user, r.t
            ),
            fpay AS (
                SELECT fr.user, fr.t,
                       sum(CASE WHEN q.date >= fr.window_start THEN 1 ELSE 0 END)
                           AS friends_payments,
                       coalesce(
                           sum(CASE WHEN made AND category = '{UNCATEGORIZED}' THEN 1 ELSE 0 END)
                           / nullif(sum(CASE WHEN made THEN 1 ELSE 0 END), 0), 0.0)
                           AS friends_share_uncategorized,
                       {friend_shares}
                FROM fr JOIN (SELECT *, role = 'payer' AS made FROM stacked) q
                  ON q.user = fr.f AND q.counterpart <> fr.user AND q.date <= fr.cutoff
                GROUP BY fr.user, fr.t
            )
            SELECT p.user, p.t,
                   coalesce(n_fr.friends, 0) AS friends,
                   coalesce(fof.friends_of_friends, 0) AS friends_of_friends,
                   coalesce(fpay.friends_payments, 0) AS friends_payments,
                   coalesce(fpay.friends_payments, 0) / greatest(coalesce(n_fr.friends, 0), 1)
                       AS friends_payments_mean,
                   coalesce(fpay.friends_share_uncategorized, 0.0)
                       AS friends_share_uncategorized,
                   {friend_cols}
            FROM points p
            LEFT JOIN n_fr ON n_fr.user = p.user AND n_fr.t = p.t
            LEFT JOIN fof ON fof.user = p.user AND fof.t = p.t
            LEFT JOIN fpay ON fpay.user = p.user AND fpay.t = p.t
            """
        )
        out = own.join(friends, on=["user", "t"])
        result = _to_polars(out)
    return result.sort("user", "t")


def degrees_and_triangles(transactions: pl.DataFrame) -> pl.DataFrame:
    """Per user: degree, triangles and local clustering, with GraphFrames."""
    try:
        from graphframes import GraphFrame
    except ImportError as e:
        raise SparkUnavailableError("install the extra: uv sync --extra spark") from e

    with session("venmo-graph") as spark:
        _register(
            spark, transactions, transactions.select("story_id", pl.lit("x").alias("category"))
        )
        sql = spark.sql  # type: ignore[attr-defined]
        vertices = sql("SELECT DISTINCT user AS id FROM stacked")
        edges = sql("SELECT a AS src, b AS dst FROM friendships")
        g = GraphFrame(vertices, edges)
        from pyspark import StorageLevel

        triangles = g.triangleCount(StorageLevel.MEMORY_AND_DISK, algorithm="exact")
        joined = g.degrees.join(triangles.select("id", "count"), on="id")
        result = _to_polars(joined)
    return (
        result.rename({"id": "user", "count": "triangles"})
        .with_columns(
            pl.when(pl.col("degree") > 1)
            .then(2 * pl.col("triangles") / (pl.col("degree") * (pl.col("degree") - 1)))
            .otherwise(0.0)
            .alias("clustering")
        )
        .sort("user")
    )
