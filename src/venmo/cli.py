"""Command line: `venmo <stage>`.

Each stage reads the typed config (configs/default.toml), so every run uses
the same settings unless a flag overrides them. `venmo all` runs every stage
in order.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import polars as pl

from . import (
    categorize,
    config,
    data,
    dictionary,
    features,
    lifetime,
    model,
    network,
    oracle,
    spark_engine,
    store,
    tracking,
    truth,
)
from .stats import rate
from .synth import calibration

Command = Callable[[config.Config, argparse.Namespace], int]


def _cmd_config(cfg: config.Config, _: argparse.Namespace) -> int:
    print(json.dumps(cfg.as_dict(), indent=2))
    return 0


def _cmd_generate(cfg: config.Config, args: argparse.Namespace) -> int:
    variants = _variants(args)
    for variant in variants:
        with tracking.track("generate", cfg) as run:
            saved = data.generate(cfg, variant)
            run.data_sha256 = saved.sha256
            run.log(variant=variant, rows=saved.rows)
            run.output(saved.path)
        print(f"{variant}: {saved.rows:,} transactions -> {saved.path}")
    if "main" not in variants:
        return 0
    with tracking.track("calibrate", cfg) as run:
        transactions = data.load(cfg, "main")
        run.data_sha256 = data.meta("main")["transactions_sha256"]
        checks = calibration.checks(calibration.measure(transactions), cfg.synth.scale)
        table = pl.DataFrame(
            {
                "check": [c.name for c in checks],
                "target_2020": [float(c.target) for c in checks],
                "synthetic": [float(c.synthetic) for c in checks],
                "tolerance": [c.tolerance for c in checks],
                "ok": [c.ok for c in checks],
            }
        )
        path = store.save(
            "calibrate",
            cfg,
            {"checks": table},
            {"all_ok": all(c.ok for c in checks)},
            inputs={"main": run.data_sha256},
        )
        run.output(path)
        run.log(failed=[c.name for c in checks if not c.ok])
    failed = [c for c in checks if not c.ok]
    print(f"calibration: {len(checks) - len(failed)} of {len(checks)} checks within tolerance")
    for c in failed:
        print(f"  off: {c.name}: 2020 {c.target:.4g}, synthetic {c.synthetic:.4g}")
    return 0


def _variants(args: argparse.Namespace) -> list[str]:
    return [args.variant] if getattr(args, "variant", None) else list(data.VARIANTS)


def _cmd_categorize(cfg: config.Config, args: argparse.Namespace) -> int:
    for variant in _variants(args):
        with tracking.track("categorize", cfg) as run:
            transactions = data.load(cfg, variant)
            run.data_sha256 = data.meta(variant)["transactions_sha256"]
            classified = categorize.classify(transactions)
            path = store.save(
                f"categorize-{variant}",
                cfg,
                {"classified": classified},
                {"payments": classified.height},
                inputs={variant: run.data_sha256},
            )
            run.output(path)
            run.log(variant=variant, payments=classified.height)
        print(f"{variant}: {classified.height:,} payments categorized")
    return 0


def _cmd_describe(cfg: config.Config, _: argparse.Namespace) -> int:
    d = dictionary.load()
    with tracking.track("describe", cfg) as run:
        transactions = data.load(cfg, "main")
        run.data_sha256 = data.meta("main")["transactions_sha256"]
        classified = _classified(cfg, "main", run.data_sha256)
        truth = data.load(cfg, "main", "true_categories")
        confusion, accuracy = categorize.accuracy(classified, truth)
        stacked = lifetime.stack(transactions, classified)
        first = lifetime.users(stacked, lifetime.end_date(transactions), cfg.lifetime)
        monthly = lifetime.monthly_counts(
            lifetime.timeline(stacked, first, cfg.lifetime), d.keys, cfg.lifetime
        )
        shares = categorize.category_shares(classified, d.labels)
        facts = {
            "payments": transactions.height,
            "users": first.height,
            "eligible_users": int(first["eligible"].sum()),
            "emoji_only_share": rate(classified["emoji_only"]),
            "uncategorized_share": rate(classified["category"] == dictionary.UNCATEGORIZED),
            "accuracy": accuracy,
        }
        path = store.save(
            "describe",
            cfg,
            {
                "category_shares": shares,
                "top_emojis": categorize.top_emojis(classified, d=d),
                "confusion": confusion,
                "profile_by_month": lifetime.profile_by_month(monthly, d.keys),
                "activity_by_month": lifetime.activity_by_month(monthly),
            },
            facts,
            inputs={"main": run.data_sha256},
        )
        run.output(path)
        run.log(**{k: v for k, v in facts.items() if k != "accuracy"}, **accuracy)
    print(
        f"{facts['payments']:,} payments, {facts['users']:,} users "
        f"({facts['eligible_users']:,} followed for a full year); "
        f"{facts['emoji_only_share']:.1%} emoji-only, "
        f"{facts['uncategorized_share']:.1%} uncategorized"
    )
    print(
        f"dictionary vs truth (a consistency check; see categorize.accuracy): right "
        f"{accuracy['right_when_found']:.1%} of the time it finds a category; finds one for "
        f"{accuracy['found_when_categorized']:.1%} of categorized payments"
    )
    return 0


def _classified(cfg: config.Config, variant: str, sha256: str) -> pl.DataFrame:
    saved = store.load(f"categorize-{variant}", cfg)
    if saved.inputs.get(variant) != sha256:
        raise store.StaleResultsError(
            f"categories were saved for other {variant} data: run `uv run venmo categorize`"
        )
    return saved.tables["classified"]


MIX_MIN_PAYMENTS = 3


def _cmd_network(cfg: config.Config, _: argparse.Namespace) -> int:
    d = dictionary.load()
    seed = cfg.run.seed
    with tracking.track("network", cfg) as run:
        transactions = data.load(cfg, "main")
        run.data_sha256 = data.meta("main")["transactions_sha256"]
        classified = _classified(cfg, "main", run.data_sha256)
        planted = data.load(cfg, "main", "users")
        graph = network.build(network.pairs(transactions))
        stats = network.global_stats(graph, seed)
        agreement = network.community_agreement(graph, planted, seed)
        mix = network.mixes(lifetime.stack(transactions, classified), d.keys, MIX_MIN_PAYMENTS)
        homophily = network.homophily(graph, mix, d.keys, seed)
        # ground truth on the same users: the generator's tastes, without payment noise
        tastes = planted.join(mix.select("user"), on="user").select(
            "user", *[pl.col(f"taste_{k}").alias(k) for k in d.keys]
        )
        true_h = network.homophily(graph, tastes, d.keys, seed, shuffles=2)
        homophily = homophily.join(
            true_h.select("category", pl.col("observed").alias("true_tastes")), on="category"
        )
        # the effect size depends on how many payments a mix rests on
        stacked = lifetime.stack(transactions, classified)
        threshold = pl.DataFrame(
            [
                {
                    "min_payments": k,
                    "users": h["users"][0],
                    "assortativity": float(h["observed"].mean()),  # type: ignore[arg-type]
                }
                for k in (1, 3, 10)
                for h in [
                    network.homophily(
                        graph, network.mixes(stacked, d.keys, k), d.keys, seed, shuffles=2
                    )
                ]
            ]
        )
        centre = network.pick_ego(graph, seed)
        nodes, edges = network.ego(graph, centre)
        nodes = nodes.join(
            mix.select(
                "user",
                pl.concat_list(list(d.keys)).list.arg_max().alias("top"),
            ).with_columns(pl.col("top").replace_strict(dict(enumerate(d.keys)), default=None)),
            on="user",
            how="left",
        ).rename({"top": "top_category"})
        facts = {
            **stats,
            "community_agreement": agreement,
            "ego_user": centre,
            "mix_min_payments": MIX_MIN_PAYMENTS,
        }
        path = store.save(
            "network",
            cfg,
            {
                "degree_distribution": network.degree_distribution(graph),
                "homophily": homophily,
                "homophily_by_threshold": threshold,
                "ego_nodes": nodes,
                "ego_edges": edges,
            },
            facts,
            inputs={"main": run.data_sha256},
        )
        run.output(path)
        run.log(**stats, nmi=agreement["nmi"])
    print(
        f"{stats['users']:,} users, {stats['friendships']:,} friendships "
        f"(mean {stats['mean_degree']:.1f} friends); clustering {stats['average_clustering']:.3f}; "
        f"{stats['largest_component_share']:.1%} in the largest component"
    )
    gap = float((homophily["observed"] - homophily["shuffled_mean"]).mean())  # type: ignore[arg-type]
    print(
        f"{stats['communities']:,} communities (modularity {stats['modularity']:.2f}); "
        f"against the planted ones ARI {agreement['ari']:.2f}, purity {agreement['purity']:.2f}"
        f", completeness {agreement['completeness']:.2f}; friends' spending mixes correlate "
        f"{gap:+.3f} more than in shuffled networks"
    )
    return 0


# nested comparisons reported with paired bootstrap intervals: (without, with)
COMPARISONS = (
    ("rf", "spending"),
    ("spending", "network"),
    ("network", "friends"),
    ("spending", "friends"),  # the social gain
)


def _comparisons(errors: pl.DataFrame, cfg: config.Config) -> pl.DataFrame:
    rows = []
    early = cfg.truth.points
    for (scheme, model_name), part in (
        errors.filter(pl.col("model").is_in(list(model.MODELS)))
        .partition_by("scheme", "model", as_dict=True)
        .items()
    ):
        for span, sub in (("all", part), ("early", part.filter(pl.col("t") < early))):
            wide = sub.pivot("set", index=["user", "t"], values="deviance")
            for without, with_ in COMPARISONS:
                mean, lo, hi = model.paired_bootstrap(
                    wide["user"].to_numpy(),
                    wide[without].to_numpy(),
                    wide[with_].to_numpy(),
                    cfg.model.bootstrap,
                    cfg.run.seed,
                )
                rows.append(
                    {
                        "scheme": scheme,
                        "model": model_name,
                        "points": span,
                        "without": without,
                        "with": with_,
                        "gain": mean,
                        "lo": lo,
                        "hi": hi,
                    }
                )
    return pl.DataFrame(rows).sort("scheme", "model", "points", "without", "with")


def _gap_closed(summary: pl.DataFrame) -> pl.DataFrame:
    """Share of the deviance gap to the oracle that each prediction closes, measured
    from the pace baseline (pre-registered) and from the mean baseline (stricter:
    pace does worse than predicting the average)."""
    ref = summary.filter(pl.col("model").is_in(["pace", "mean", "oracle"])).pivot(
        "model", index="scheme", values="deviance"
    )
    return (
        summary.filter(pl.col("model").is_in(list(model.MODELS)))
        .join(ref, on="scheme")
        .select(
            "scheme",
            "model",
            "set",
            "deviance",
            ((pl.col("pace") - pl.col("deviance")) / (pl.col("pace") - pl.col("oracle"))).alias(
                "gap_closed"
            ),
            ((pl.col("mean") - pl.col("deviance")) / (pl.col("mean") - pl.col("oracle"))).alias(
                "gap_closed_from_mean"
            ),
        )
        .sort("scheme", "model", "set")
    )


def _cmd_model(cfg: config.Config, args: argparse.Namespace) -> int:
    keys = dictionary.load().keys
    sets = features.feature_sets(keys)
    for variant in _variants(args):
        vcfg = data.variant_config(cfg, variant)
        with tracking.track("model", cfg) as run:
            transactions = data.load(cfg, variant)
            run.data_sha256 = data.meta(variant)["transactions_sha256"]
            classified = _classified(cfg, variant, run.data_sha256)
            frame = features.build(transactions, classified, keys, cfg.lifetime, cfg.run.seed)
            folds = model.user_folds(frame["user"], cfg.model.folds, cfg.run.seed)
            parts = [
                model.predict_point(frame.filter(pl.col("t") == t), sets, cfg, folds)
                for t in range(cfg.lifetime.months - 1)
            ]
            predictions = pl.concat(parts)
            expected = oracle.expected(
                vcfg,
                cfg.run.seed,
                vcfg.synth.influence,
                frame.select("user", "first_date").unique(),
                cfg.model.oracle_replicates,
            )
            predictions = (
                predictions.join(expected, on=["user", "t"], how="left")
                .with_columns(
                    pl.col("oracle").clip(lower_bound=model.FLOOR).alias("cv:oracle:-"),
                    pl.when(pl.col("later"))
                    .then(pl.col("oracle").clip(lower_bound=model.FLOOR))
                    .alias("cohort:oracle:-"),
                )
                .drop("oracle")
            )
            errors = model.with_errors(model.long(predictions))
            by_t = model.metrics(errors, ["scheme", "model", "set", "t"])
            summary = model.metrics(errors, ["scheme", "model", "set"])
            comparisons = _comparisons(errors, cfg)
            gap = _gap_closed(summary)
            path = store.save(
                f"model-{variant}",
                cfg,
                {
                    "features": frame,
                    "predictions": predictions,
                    "metrics_by_t": by_t,
                    "metrics": summary,
                    "comparisons": comparisons,
                    "gap_closed": gap,
                },
                {"rows": frame.height, "users": frame["user"].n_unique()},
                inputs={variant: run.data_sha256},
            )
            run.output(path)
        best = gap.filter((pl.col("scheme") == "cv") & (pl.col("model") == "hgb"))
        social = comparisons.filter(
            (pl.col("scheme") == "cv")
            & (pl.col("model") == "hgb")
            & (pl.col("points") == "early")
            & (pl.col("without") == "spending")
            & (pl.col("with") == "friends")
        ).row(0, named=True)
        print(
            f"{variant}: boosted trees close "
            + ", ".join(f"{r['set']} {r['gap_closed']:.0%}" for r in best.iter_rows(named=True))
            + " of the pace-to-oracle gap ("
            + ", ".join(f"{r['gap_closed_from_mean']:.0%}" for r in best.iter_rows(named=True))
            + " from the mean); social gain (t < "
            f"{cfg.truth.points}) {social['gain']:+.3f} [{social['lo']:+.3f}, {social['hi']:+.3f}]"
        )
    return 0


def _cmd_truth(cfg: config.Config, _: argparse.Namespace) -> int:
    with tracking.track("truth", cfg) as run:
        parts = []
        for seed in truth.seeds(cfg):
            for level in cfg.truth.levels:
                parts.append(truth.gains(cfg, seed, level))
                print(f"seed {seed}, influence x{level:g}: done", flush=True)
        rows = pl.concat(parts)
        verdicts = truth.judge(rows, cfg.model.bootstrap, cfg.run.seed)
        levels = pl.concat(
            [
                v.table.with_columns(pl.lit(v.part).alias("part"), pl.lit(v.scheme).alias("scheme"))
                for v in verdicts
            ]
        )
        verdict_table = pl.DataFrame(
            [
                {
                    "part": v.part,
                    "scheme": v.scheme,
                    "contrast": v.contrast,
                    "lo": v.contrast_lo,
                    "hi": v.contrast_hi,
                    "seed_t_lo": v.seed_t_lo,
                    "seed_t_hi": v.seed_t_hi,
                    "ordered": v.ordered,
                    "recovered": v.recovered,
                }
                for v in verdicts
            ]
        )
        social = {v.scheme: v.recovered for v in verdicts if v.part == "social"}
        # both validation schemes must agree to call it recovered
        overall = (
            "recovered" if all(social.values()) else "mixed" if any(social.values()) else "not"
        )
        tables = {
            "gains": rows.group_by("part", "seed", "level", "scheme", "t").agg(
                pl.col("gain").mean(), pl.col("base").mean(), pl.len().alias("rows")
            ),
            "levels": levels,
            "verdicts": verdict_table,
        }
        facts = {"recovered": overall, "by_scheme": social}
        path = store.save("truth", cfg, tables, facts)
        run.output(path)
        run.log(recovered=overall)
    for v in verdicts:
        tag = " (pre-registered)" if v.part == "social" else ""
        print(
            f"{v.part}{tag}, {v.scheme}: gain at full influence minus none {v.contrast:+.4f} "
            f"[{v.contrast_lo:+.4f}, {v.contrast_hi:+.4f}]; levels in order: {v.ordered}"
        )
    print(f"planted influence: {overall}")
    return 0


def _cmd_spark(cfg: config.Config, _: argparse.Namespace) -> int:
    """Not in `venmo all`: it needs the spark extra and Java 17 or 21."""
    import time

    keys = dictionary.load().keys
    with tracking.track("spark", cfg) as run:
        transactions = data.load(cfg, "main")
        run.data_sha256 = data.meta("main")["transactions_sha256"]
        classified = _classified(cfg, "main", run.data_sha256)
        saved = store.load("model-main", cfg)
        main = saved.tables["features"]
        start = time.perf_counter()
        spark = spark_engine.features(transactions, classified, keys, cfg.lifetime)
        seconds = time.perf_counter() - start
        both = main.join(spark, on=["user", "t"], suffix="_spark", how="inner")
        compared = [c for c in spark.columns if c not in {"user", "t"}]
        worst = {
            c: float(
                (both[c].cast(pl.Float64) - both[f"{c}_spark"].cast(pl.Float64)).abs().max()  # type: ignore[arg-type]
            )
            for c in compared
        }
        facts = {
            "rows_main": main.height,
            "rows_spark": spark.height,
            "rows_matched": both.height,
            "seconds": seconds,
            "max_abs_difference": worst,
        }
        path = store.save("spark", cfg, {}, facts, inputs={"main": run.data_sha256})
        run.output(path)
    biggest = max(worst.values())
    same = spark.height == main.height == both.height and biggest < 1e-9
    print(
        f"Spark: {spark.height:,} rows in {seconds:.0f} s; {len(compared)} columns, largest "
        f"difference from the main engine {biggest:.1e} -> {'parity' if same else 'MISMATCH'}"
    )
    return 0 if same else 1


def _cmd_report(cfg: config.Config, args: argparse.Namespace) -> int:
    from .report import figures, results

    out = args.out if getattr(args, "out", None) else config.DOCS_DIR
    saved = {name: store.load(name, cfg) for name in results.STAGES}
    paths = figures.draw_all(saved, out / "figures")
    (out / "results.md").write_text(results.render(saved), encoding="utf-8")
    print(f"{len(paths)} figures and results.md -> {out}")
    return 0


# Stages run by `venmo all`, in order.
PIPELINE: tuple[str, ...] = (
    "generate",
    "categorize",
    "describe",
    "network",
    "model",
    "truth",
    "report",
)


def _cmd_all(cfg: config.Config, args: argparse.Namespace) -> int:
    for name in PIPELINE:
        print(f"== {name}")
        code = STAGES[name][0](cfg, args)
        if code:
            return code
    return 0


STAGES: dict[str, tuple[Command, str]] = {
    "config": (_cmd_config, "print the resolved settings"),
    "generate": (_cmd_generate, "make the synthetic datasets and check their calibration"),
    "categorize": (_cmd_categorize, "put every payment in a category (Q1)"),
    "describe": (_cmd_describe, "categories, emojis, dictionary accuracy, profiles (Q1, Q2)"),
    "network": (_cmd_network, "the payment network: structure, communities, homophily (Q3)"),
    "model": (_cmd_model, "predict future activity; baselines, oracle, comparisons (Q4)"),
    "truth": (_cmd_truth, "does the method recover the planted influence? (Q5)"),
    "report": (_cmd_report, "figures (light and dark) and docs/results.md"),
    "spark": (_cmd_spark, "the same features in PySpark: parity with the main engine"),
    "all": (_cmd_all, "run every stage in order"),
}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="venmo", description="Venmo-style payments analysis")
    p.add_argument("--config", type=Path, default=config.CONFIG_FILE, help="settings file")
    sub = p.add_subparsers(dest="stage", required=True, metavar="stage")
    for name, (_, help_text) in STAGES.items():
        stage = sub.add_parser(name, help=help_text)
        if name in {"generate", "categorize", "model"}:
            stage.add_argument("--variant", choices=sorted(data.VARIANTS), help="only this one")
        if name in {"report", "all"}:
            stage.add_argument(
                "--out", type=Path, help="write the report here instead of docs/ (CI uses data/)"
            )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        cfg = config.load(args.config)
        return STAGES[args.stage][0](cfg, args)
    except (
        config.ConfigError,
        data.DataError,
        store.StaleResultsError,
        OSError,
        ValueError,
        spark_engine.SparkUnavailableError,
    ) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
