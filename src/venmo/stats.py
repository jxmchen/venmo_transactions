"""Small numeric helpers shared by the stages."""

from __future__ import annotations

import polars as pl


def rate(mask: pl.Series) -> float:
    """Share of True in a boolean series, ignoring nulls (0 when there is nothing to count)."""
    value = mask.mean()
    return 0.0 if value is None else float(value)  # type: ignore[arg-type]
