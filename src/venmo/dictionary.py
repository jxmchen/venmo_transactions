"""The category dictionary (dictionary.toml) and the token rules shared by every engine.

A description is split into tokens: emojis as whole grapheme clusters (a
family emoji or a flag is one token) and words as runs of letters and digits,
lower-cased. Emoji variation selectors and skin-tone modifiers are dropped, so
"✈️" and "✈", or "👍🏽" and "👍", are the same token.
"""

from __future__ import annotations

import tomllib
import unicodedata
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import emoji
import regex

DICTIONARY_FILE = Path(__file__).with_name("dictionary.toml")
UNCATEGORIZED = "none"

# variation selector 16 and the five skin tones; then a gender sign joined by ZWJ
_MODIFIERS = regex.compile("[\ufe0f\U0001f3fb-\U0001f3ff]")
_GENDER = regex.compile("\u200d[\u2640\u2642]")
# below this code point, a lone symbol without VS16 is text (© ® ™ ‼ ↔), not an emoji
_TEXT_SYMBOLS_BELOW = 0x2300
_WORD = regex.compile(r"[\p{L}\p{N}]+")


class DictionaryError(ValueError):
    """The dictionary file is malformed or lists a token twice."""


@dataclass(frozen=True)
class Category:
    key: str
    label: str
    priority: int
    words: tuple[str, ...]
    emojis: tuple[str, ...]


@dataclass(frozen=True)
class Dictionary:
    categories: tuple[Category, ...]  # in priority order
    lookup: dict[str, str]  # token -> category key

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(c.key for c in self.categories)

    @property
    def labels(self) -> dict[str, str]:
        return {c.key: c.label for c in self.categories} | {UNCATEGORIZED: "No category"}

    def priority(self, key: str) -> int:
        return next(c.priority for c in self.categories if c.key == key)


def normalize_emoji(token: str) -> str:
    """Drops VS16, skin tones and ZWJ gender signs: 🏋️‍♀️ and 🏋 are the same token."""
    return str(_GENDER.sub("", _MODIFIERS.sub("", unicodedata.normalize("NFC", token))))


def is_emoji(cluster: str) -> bool:
    """Whether a grapheme cluster is an emoji (a lone ©, ™ or ↔ is text)."""
    if len(cluster) == 1 and ord(cluster) < _TEXT_SYMBOLS_BELOW:
        return False
    return any(emoji.is_emoji(ch) for ch in normalize_emoji(cluster)) or emoji.is_emoji(cluster)


def tokenize(text: str | None) -> tuple[list[str], list[str]]:
    """(emoji tokens, word tokens) of a description, in order of appearance."""
    if not text:
        return [], []
    text = unicodedata.normalize("NFC", text)
    emojis: list[str] = []
    rest: list[str] = []
    for cluster in regex.findall(r"\X", text):
        if is_emoji(cluster):
            token = normalize_emoji(cluster)
            if token:
                emojis.append(token)
            rest.append(" ")
        else:
            rest.append(cluster)
    # NFKC folds compatibility forms (fullwidth letters, ligatures) before matching
    words = [w.lower() for w in _WORD.findall(unicodedata.normalize("NFKC", "".join(rest)))]
    return emojis, words


def tokens(text: str | None) -> list[str]:
    """Emoji tokens then word tokens: what the classifier matches."""
    emojis, words = tokenize(text)
    return emojis + words


def is_emoji_only(text: str | None) -> bool:
    """True when a description has at least one emoji and no words."""
    emojis, words = tokenize(text)
    return bool(emojis) and not words


def classify(tokens: list[str], d: Dictionary) -> str:
    """The category matched by most tokens; ties go to the lower priority number."""
    counts: dict[str, int] = {}
    for token in tokens:
        key = d.lookup.get(token)
        if key is not None:
            counts[key] = counts.get(key, 0) + 1
    if not counts:
        return UNCATEGORIZED
    return min(counts, key=lambda k: (-counts[k], d.priority(k)))


def parse(text: str) -> Dictionary:
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise DictionaryError(f"dictionary isn't valid TOML: {e}") from e
    cats: list[Category] = []
    for key, body in raw.get("categories", {}).items():
        missing = {"label", "priority", "words", "emojis"} - set(body)
        if missing:
            raise DictionaryError(f"category {key} is missing {sorted(missing)}")
        if key == UNCATEGORIZED:
            raise DictionaryError(f"{UNCATEGORIZED!r} is reserved for uncategorized descriptions")
        words = tuple(str(w).lower() for w in body["words"])
        bad_words = [w for w in words if _WORD.fullmatch(w) is None]
        if bad_words:
            raise DictionaryError(f"{key}: not single words: {bad_words}")
        emojis = tuple(normalize_emoji(str(e)) for e in body["emojis"])
        bad_emojis = [e for e in emojis if len(regex.findall(r"\X", e)) != 1 or not is_emoji(e)]
        if bad_emojis:
            raise DictionaryError(f"{key}: not single emojis: {bad_emojis}")
        cats.append(Category(key, str(body["label"]), int(body["priority"]), words, emojis))
    if not cats:
        raise DictionaryError("dictionary has no categories")
    priorities = [c.priority for c in cats]
    if len(set(priorities)) != len(priorities):
        raise DictionaryError("category priorities must be distinct")
    lookup: dict[str, str] = {}
    duplicates: list[str] = []
    for c in cats:
        for token in (*c.words, *c.emojis):
            if token in lookup:
                duplicates.append(f"{token!r} in {lookup[token]} and {c.key}")
            lookup[token] = c.key
    if duplicates:
        raise DictionaryError("tokens listed twice: " + "; ".join(duplicates))
    return Dictionary(tuple(sorted(cats, key=lambda c: c.priority)), lookup)


@cache
def load(path: Path = DICTIONARY_FILE) -> Dictionary:
    return parse(path.read_text())
