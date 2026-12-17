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

from . import categorize, config, data, dictionary, lifetime, store, tracking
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
        saved = store.load("categorize-main", cfg)
        if saved.inputs.get("main") != run.data_sha256:
            raise store.StaleResultsError(
                "categories were saved for other main data: run `uv run venmo categorize`"
            )
        classified = saved.tables["classified"]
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


# Stages run by `venmo all`, in order.
PIPELINE: tuple[str, ...] = ("generate", "categorize", "describe")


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
    "all": (_cmd_all, "run every stage in order"),
}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="venmo", description="Venmo-style payments analysis")
    p.add_argument("--config", type=Path, default=config.CONFIG_FILE, help="settings file")
    sub = p.add_subparsers(dest="stage", required=True, metavar="stage")
    for name, (_, help_text) in STAGES.items():
        stage = sub.add_parser(name, help=help_text)
        if name in {"generate", "categorize"}:
            stage.add_argument("--variant", choices=sorted(data.VARIANTS), help="only this one")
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
    ) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
