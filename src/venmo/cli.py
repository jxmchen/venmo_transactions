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

from . import config, data, store, tracking
from .synth import calibration

Command = Callable[[config.Config, argparse.Namespace], int]


def _cmd_config(cfg: config.Config, _: argparse.Namespace) -> int:
    print(json.dumps(cfg.as_dict(), indent=2))
    return 0


def _cmd_generate(cfg: config.Config, args: argparse.Namespace) -> int:
    variants = [args.variant] if getattr(args, "variant", None) else list(data.VARIANTS)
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


# Stages run by `venmo all`, in order.
PIPELINE: tuple[str, ...] = ("generate",)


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
    "all": (_cmd_all, "run every stage in order"),
}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="venmo", description="Venmo-style payments analysis")
    p.add_argument("--config", type=Path, default=config.CONFIG_FILE, help="settings file")
    sub = p.add_subparsers(dest="stage", required=True, metavar="stage")
    for name, (_, help_text) in STAGES.items():
        stage = sub.add_parser(name, help=help_text)
        if name == "generate":
            stage.add_argument("--variant", choices=sorted(data.VARIANTS), help="only this one")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        cfg = config.load(args.config)
        return STAGES[args.stage][0](cfg, args)
    except (config.ConfigError, data.DataError, store.StaleResultsError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
