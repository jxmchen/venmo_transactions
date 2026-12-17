from __future__ import annotations

from datetime import datetime

import polars as pl
import pytest

from venmo import categorize, data, dictionary


def _payments(descriptions: list[str]) -> pl.DataFrame:
    n = len(descriptions)
    return pl.DataFrame(
        {
            "user1": list(range(1, n + 1)),
            "user2": list(range(2, n + 2)),
            "datetime": [datetime(2016, 1, 1)] * n,
            "description": descriptions,
            "transaction_type": ["payment"] * n,
            "is_business": [False] * n,
            "story_id": list(range(1, n + 1)),
        },
        schema=data.TRANSACTIONS_SCHEMA,
    )


def test_classify_keeps_every_payment_and_reuses_repeated_descriptions() -> None:
    t = _payments(["🍕🍕", "rent 💸", "🍕🍕", "thanks", "pizza uber"])
    c = categorize.classify(t)
    assert c["story_id"].to_list() == [1, 2, 3, 4, 5]
    assert c["category"].to_list() == ["food", "utility", "food", "none", "transportation"]
    assert c["emoji_only"].to_list() == [True, False, True, False, False]
    assert c["emojis"].to_list()[0] == ["🍕", "🍕"]
    assert c["matched_categories"].to_list() == [1, 1, 1, 0, 2]


def test_shares_and_top_emojis() -> None:
    c = categorize.classify(_payments(["🍕🍕", "🍕", "🍻", "thanks"]))
    shares = categorize.category_shares(c, dictionary.load().labels)
    assert shares.row(0, named=True)["category"] == "food"
    assert shares["share"].sum() == pytest.approx(1.0)
    top = categorize.top_emojis(c, 2)
    assert top["emoji"].to_list() == ["🍕", "🍻"]
    assert top["uses"].to_list() == [3, 1]
    assert top["per_payment"].to_list() == [0.75, 0.25]


def test_accuracy_against_the_truth() -> None:
    c = categorize.classify(_payments(["🍕", "pupusas", "thanks", "rent"]))
    truth = pl.DataFrame(
        {
            "story_id": [1, 2, 3, 4],
            "true_category": ["food", "food", "none", "food"],
            "unlisted": [False, True, False, False],
        }
    )
    confusion, s = categorize.accuracy(c, truth)
    assert confusion["payments"].sum() == 4
    assert s["agreement"] == 0.5  # 🍕 and thanks right; pupusas missed; rent wrong
    assert s["found_when_categorized"] == pytest.approx(2 / 3)
    assert s["right_when_found"] == 0.5
    assert s["missed_unlisted_words"] == 1.0
    assert s["uncategorized_found_as_category"] == 0.0
    with pytest.raises(ValueError, match="don't cover"):
        categorize.accuracy(c, truth.head(2))


def test_accuracy_catches_errors_the_generator_never_makes() -> None:
    # a joke "pizza" on an uncategorized payment is found as food
    c = categorize.classify(_payments(["pizza", "thanks"]))
    truth = pl.DataFrame(
        {"story_id": [1, 2], "true_category": ["none", "none"], "unlisted": [False, False]}
    )
    _, s = categorize.accuracy(c, truth)
    assert s["uncategorized_found_as_category"] == 0.5
    repeated = pl.concat([truth, truth.head(1)])
    with pytest.raises(ValueError, match="repeat"):
        categorize.accuracy(c, repeated)
