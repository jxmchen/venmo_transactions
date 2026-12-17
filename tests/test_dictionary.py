from __future__ import annotations

import pytest

from venmo import dictionary as d_
from venmo.synth import vocab


def test_the_dictionary_loads_in_priority_order() -> None:
    d = d_.load()
    assert d.keys[0] == "cash"
    assert d.keys[-1] == "people"
    assert len(d.keys) == 9
    assert d.labels["illegal_sarcasm"] == "Illegal/Sarcasm"
    assert d.labels[d_.UNCATEGORIZED] == "No category"


@pytest.mark.parametrize(
    ("text", "emojis", "words"),
    [
        ("Pizza night 🍕🍕", ["🍕", "🍕"], ["pizza", "night"]),
        ("✈️ to vegas!", ["✈"], ["to", "vegas"]),  # variation selector dropped
        ("👍🏽", ["👍"], []),  # skin tone dropped
        ("👨‍👩‍👧 dinner", ["👨‍👩‍👧"], ["dinner"]),  # a family is one token
        ("🇫🇷🍷", ["🇫🇷", "🍷"], []),  # a flag is one token
        ("Uber🚕home", ["🚕"], ["uber", "home"]),
        ("mom's bday", [], ["mom", "s", "bday"]),
        ("", [], []),
        (None, [], []),
    ],
)
def test_tokenize(text: str | None, emojis: list[str], words: list[str]) -> None:
    assert d_.tokenize(text) == (emojis, words)


def test_classify_takes_the_most_matched_category_then_priority() -> None:
    d = d_.load()
    assert d_.classify(["pizza", "pizza", "uber"], d) == "food"
    assert d_.classify(["pizza", "uber"], d) == "transportation"  # tie: lower priority number
    assert d_.classify(["thanks"], d) == d_.UNCATEGORIZED
    assert d_.classify([], d) == d_.UNCATEGORIZED


def test_emoji_only() -> None:
    assert d_.is_emoji_only("🍕🍻")
    assert not d_.is_emoji_only("pizza 🍕")
    assert not d_.is_emoji_only("")


def _toml(words: str = '["a"]', emojis: str = "[]", extra: str = "") -> str:
    return f'[categories.x]\nlabel = "X"\npriority = 1\nwords = {words}\nemojis = {emojis}\n{extra}'


def test_a_token_in_two_categories_is_refused() -> None:
    text = (
        _toml('["pizza"]')
        + '[categories.y]\nlabel = "Y"\npriority = 2\nwords = ["pizza"]\nemojis = []\n'
    )
    with pytest.raises(d_.DictionaryError, match="listed twice"):
        d_.parse(text)


def test_bad_entries_are_refused() -> None:
    with pytest.raises(d_.DictionaryError, match="not single words"):
        d_.parse(_toml('["two words"]'))
    with pytest.raises(d_.DictionaryError, match="not single emojis"):
        d_.parse(_toml(emojis='["🍕🍕"]'))
    with pytest.raises(d_.DictionaryError, match="missing"):
        d_.parse('[categories.x]\nlabel = "X"\n')
    with pytest.raises(d_.DictionaryError, match="reserved"):
        d_.parse(_toml().replace("categories.x", "categories.none"))
    with pytest.raises(d_.DictionaryError, match="no categories"):
        d_.parse("")


def test_the_generator_vocabulary_is_unknown_to_the_dictionary() -> None:
    d = d_.load()
    hidden = [w for words in vocab.UNLISTED.values() for w in words]
    for word in [*hidden, *vocab.FILLER]:
        assert d_.tokenize(word)[1] == [word], word  # one plain word
        assert word not in d.lookup, word
    for e in vocab.OFF_DICTIONARY_EMOJIS:
        (token,), _ = d_.tokenize(e)
        assert token not in d.lookup, e
    assert set(vocab.UNLISTED) == set(d.keys)


@pytest.mark.parametrize(
    ("text", "emojis", "words"),
    [
        ("🏋️‍♀️ gym", ["🏋"], ["gym"]),  # gendered ZWJ sequence -> its base emoji
        ("👯‍♂️", ["👯"], []),
        ("™", [], ["tm"]),  # a lone text symbol is not an emoji
        ("© 2016", [], ["2016"]),
        ("\uff50\uff49\uff5a\uff5a\uff41", [], ["pizza"]),  # fullwidth letters fold
        ("✈", ["✈"], []),
    ],
)
def test_tokenize_edge_cases(text: str, emojis: list[str], words: list[str]) -> None:
    assert d_.tokenize(text) == (emojis, words)
