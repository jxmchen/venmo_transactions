"""Write a small copy of configs/default.toml for a quick end-to-end run.

    uv run python scripts/smoke_config.py OUT.toml
    export VENMO_CONFIG=OUT.toml VENMO_DATA_DIR=/tmp/venmo-smoke
    uv run venmo all --out /tmp/venmo-smoke/report

Same settings, smaller: 1% of the users, fewer replicates, resamples and seeds.
"""

from __future__ import annotations

import sys
from pathlib import Path

DEFAULT = Path(__file__).resolve().parent.parent / "configs" / "default.toml"

# (section, key, default value, smoke value)
SMALLER = (
    ("synth", "scale", "0.05", "0.01"),
    ("model", "bootstrap", "500", "100"),
    ("model", "oracle_replicates", "200", "10"),
    ("model", "hgb_max_iter", "300", "50"),
    ("truth", "scale", "0.02", "0.004"),
    ("truth", "seeds", "8", "2"),
)


def smoke(text: str) -> str:
    section = ""
    lines = []
    todo = {(s, k): (old, new) for s, k, old, new in SMALLER}
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("["):
            section = stripped.strip("[]")
        key = stripped.split("=")[0].strip()
        if (section, key) in todo:
            old, new = todo.pop((section, key))
            if line.split("#")[0].split("=")[1].strip() != old:
                raise SystemExit(f"{section}.{key} is no longer {old} in {DEFAULT.name}")
            line = line.replace(f"= {old}", f"= {new}", 1)
        lines.append(line)
    if todo:
        raise SystemExit(f"not found in {DEFAULT.name}: {sorted(todo)}")
    return "".join(lines)


def main() -> None:
    out = Path(sys.argv[1])
    out.write_text(smoke(DEFAULT.read_text()), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
