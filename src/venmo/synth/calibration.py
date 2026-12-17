"""Calibration: how closely the synthetic data matches what the 2020 notebook printed.

The targets are the aggregates in the 2020 notebook's outputs (cell numbers
from original-2020/venmo_transactions_analytics.ipynb). Counts are compared
after dividing by the generator's scale.

This is matching, not validation: about twenty generator settings were tuned
by hand to about twenty targets, so passing shows the data looks like 2020's
at the level 2020 reported, nothing more. The 2020 shares also came from a
different classifier (its own dictionary, the first matching token, Spark's
whitespace tokenizer), so category and emoji shares are comparable only
roughly.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from .. import dictionary

FULL_TRANSACTIONS = 7_113_137  # cell 49
FULL_USERS = 3_018_657  # cell 124: distinct users
# cell 82: 9,995,562 distinct (user, counterpart) rows from both directions,
# so 4,997,781 distinct pairs
FIRST_PAIR_SHARE = 4_997_781 / FULL_TRANSACTIONS
EMOJI_ONLY_SHARE = 1_702_252 / FULL_TRANSACTIONS  # cell 49
# cell 56: emoji uses per transaction, top five in order
TOP_EMOJIS = {
    "🍕": 215_031 / FULL_TRANSACTIONS,
    "🍻": 145_229 / FULL_TRANSACTIONS,
    "💸": 124_726 / FULL_TRANSACTIONS,
    "🍷": 111_157 / FULL_TRANSACTIONS,
    "🎉": 94_321 / FULL_TRANSACTIONS,
}
# cell 43: dictionary categories as the 2020 notebook classified them
CATEGORY_SHARES = {
    "none": 2_887_026 / FULL_TRANSACTIONS,
    "food": 1_424_506 / FULL_TRANSACTIONS,
    "people": 714_895 / FULL_TRANSACTIONS,
    "utility": 631_916 / FULL_TRANSACTIONS,
    "activity": 545_013 / FULL_TRANSACTIONS,
    "transportation": 345_425 / FULL_TRANSACTIONS,
    "illegal_sarcasm": 228_247 / FULL_TRANSACTIONS,
    "travel": 138_496 / FULL_TRANSACTIONS,
    "event": 138_168 / FULL_TRANSACTIONS,
    "cash": 59_445 / FULL_TRANSACTIONS,
}


@dataclass(frozen=True)
class Check:
    name: str
    target: float
    synthetic: float
    tolerance: float  # relative, as a share of the target

    @property
    def ok(self) -> bool:
        return abs(self.synthetic - self.target) <= self.tolerance * self.target


def measure(transactions: pl.DataFrame) -> dict[str, float]:
    """The calibration quantities of a dataset (counts not yet rescaled)."""
    d = dictionary.load()
    n = len(transactions)
    users = pl.concat([transactions["user1"], transactions["user2"]]).n_unique()
    pairs = (
        transactions.select(
            pl.min_horizontal("user1", "user2").alias("a"),
            pl.max_horizontal("user1", "user2").alias("b"),
        )
        .unique()
        .height
    )
    emoji_counts: dict[str, int] = {}
    categories: dict[str, int] = {}
    emoji_only = 0
    for text in transactions["description"]:
        emojis, words = dictionary.tokenize(text)
        if emojis and not words:
            emoji_only += 1
        for e in emojis:
            emoji_counts[e] = emoji_counts.get(e, 0) + 1
        key = dictionary.classify(emojis + words, d)
        categories[key] = categories.get(key, 0) + 1
    out = {
        "transactions": float(n),
        "users": float(users),
        "first_pair_share": pairs / n,
        "emoji_only_share": emoji_only / n,
    }
    out |= {f"emoji {e}": emoji_counts.get(e, 0) / n for e in TOP_EMOJIS}
    top = sorted(emoji_counts, key=lambda e: -emoji_counts[e])[: len(TOP_EMOJIS)]
    out["top_emojis_in_order"] = float(top == list(TOP_EMOJIS))
    out |= {f"category {k}": categories.get(k, 0) / n for k in CATEGORY_SHARES}
    return out


def checks(measured: dict[str, float], scale: float) -> list[Check]:
    rows = [
        Check(
            "transactions (full scale)", FULL_TRANSACTIONS, measured["transactions"] / scale, 0.1
        ),
        Check("users (full scale)", FULL_USERS, measured["users"] / scale, 0.1),
        Check("first payment between a pair", FIRST_PAIR_SHARE, measured["first_pair_share"], 0.1),
        Check("emoji-only descriptions", EMOJI_ONLY_SHARE, measured["emoji_only_share"], 0.1),
        Check("top five emojis in 2020 order", 1.0, measured["top_emojis_in_order"], 0.0),
    ]
    rows += [
        Check(f"emoji {e} per payment", v, measured[f"emoji {e}"], 0.25)
        for e, v in TOP_EMOJIS.items()
    ]
    rows += [
        Check(f"category {k}", v, measured[f"category {k}"], 0.15 if v > 0.05 else 0.3)
        for k, v in CATEGORY_SHARES.items()
    ]
    return rows
