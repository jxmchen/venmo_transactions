"""Q1: put each payment in a category from its description.

Descriptions repeat a lot ("🍕", "rent", "uber"), so each distinct description
is tokenized and classified once and the result joined back, which makes the
pure-Python tokenizer fast enough for millions of payments.
"""

from __future__ import annotations

import polars as pl

from . import dictionary
from .stats import rate

CLASSIFIED_SCHEMA = {
    "story_id": pl.Int64,
    "category": pl.String,
    "emoji_only": pl.Boolean,
    "emojis": pl.List(pl.String),
    "matched_categories": pl.Int32,
}


def _classify_descriptions(descriptions: pl.Series, d: dictionary.Dictionary) -> pl.DataFrame:
    rows: dict[str, list[object]] = {
        "description": [],
        "category": [],
        "emoji_only": [],
        "emojis": [],
        "matched_categories": [],
    }
    for text in descriptions:
        emojis, words = dictionary.tokenize(text)
        tokens = emojis + words
        rows["description"].append(text)
        rows["category"].append(dictionary.classify(tokens, d))
        rows["emoji_only"].append(bool(emojis) and not words)
        rows["emojis"].append(emojis)
        rows["matched_categories"].append(len({d.lookup[t] for t in tokens if t in d.lookup}))
    return pl.DataFrame(
        rows,
        schema={
            "description": pl.String,
            "category": pl.String,
            "emoji_only": pl.Boolean,
            "emojis": pl.List(pl.String),
            "matched_categories": pl.Int32,
        },
    )


def classify(transactions: pl.DataFrame, d: dictionary.Dictionary | None = None) -> pl.DataFrame:
    """story_id, category, emoji_only, emojis (tokens) and how many categories matched."""
    d = d or dictionary.load()
    distinct = transactions["description"].unique()
    table = _classify_descriptions(distinct, d)
    return (
        transactions.select("story_id", "description")
        .join(table, on="description", how="left", nulls_equal=True)
        .select(list(CLASSIFIED_SCHEMA))
        .sort("story_id")
    )


def category_shares(classified: pl.DataFrame, labels: dict[str, str]) -> pl.DataFrame:
    """Share of payments in each category, largest first."""
    n = classified.height
    return (
        classified.group_by("category")
        .len("payments")
        .with_columns(
            (pl.col("payments") / n).alias("share"),
            pl.col("category").replace_strict(labels).alias("label"),
        )
        .sort("payments", descending=True)
    )


def top_emojis(
    classified: pl.DataFrame, k: int = 10, d: dictionary.Dictionary | None = None
) -> pl.DataFrame:
    """Emoji uses (a repeated emoji counts each time), most used first."""
    n = classified.height
    d = d or dictionary.load()
    return (
        classified.select(pl.col("emojis").explode().alias("emoji"))
        .drop_nulls()
        .group_by("emoji")
        .len("uses")
        .sort(["uses", "emoji"], descending=[True, False])
        .head(k)
        .with_columns(
            (pl.col("uses") / n).alias("per_payment"),
            pl.col("emoji")
            .replace_strict(d.lookup, default=dictionary.UNCATEGORIZED)
            .alias("category"),
        )
    )


def accuracy(
    classified: pl.DataFrame, truth: pl.DataFrame
) -> tuple[pl.DataFrame, dict[str, float]]:
    """The dictionary's results against the generator's true categories.

    Returns a confusion table (true category x found category, counts) and
    summary rates. Only possible because the data is synthetic.

    These are consistency checks of the pipeline, not a measure of how good
    the dictionary would be on real descriptions: the generator writes a
    categorized payment with dictionary tokens (or, for `unlisted_share` of
    them, with words the dictionary lacks), and the errors come only from the
    second-category token and the celebration emoji it adds. So
    found_when_categorized ~ 1 - unlisted_share, missed_unlisted_words = 1,
    uncategorized_found_as_category = 0, and right_when_found falls with
    second_category_share and celebration_share.
    """
    if truth["story_id"].n_unique() != truth.height:
        raise ValueError("the true categories repeat a payment")
    both = classified.join(truth, on="story_id", how="inner")
    if both.height != classified.height:
        raise ValueError("true categories don't cover every payment")
    confusion = (
        both.group_by("true_category", "category").len("payments").sort("true_category", "category")
    )
    has_true = both.filter(pl.col("true_category") != dictionary.UNCATEGORIZED)
    found = has_true.filter(pl.col("category") != dictionary.UNCATEGORIZED)
    summary = {
        "agreement": rate(both["category"] == both["true_category"]),
        "found_when_categorized": found.height / max(has_true.height, 1),
        "right_when_found": rate(found["category"] == found["true_category"]),
        "missed_unlisted_words": rate(
            has_true.filter(pl.col("unlisted"))["category"] == dictionary.UNCATEGORIZED
        ),
        "several_categories_matched": rate(classified["matched_categories"] > 1),
        "uncategorized_found_as_category": rate(
            both.filter(pl.col("true_category") == dictionary.UNCATEGORIZED)["category"]
            != dictionary.UNCATEGORIZED
        ),
    }
    return confusion, summary
