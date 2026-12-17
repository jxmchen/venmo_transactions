"""Words the generator uses that the classifier must not know about.

`UNLISTED` holds words with a true category that the dictionary doesn't list,
so the dictionary misses some transactions, as any real dictionary does.
`FILLER` and `OFF_DICTIONARY_EMOJIS` make up descriptions with no category.
Tests check that none of these are in the dictionary.
"""

from __future__ import annotations

UNLISTED: dict[str, tuple[str, ...]] = {
    "cash": ("iou", "spot", "fronted", "covering", "reimburse"),
    "utility": ("pge", "verizon", "hydro", "sewer", "hoa", "mortgage", "storage"),
    "transportation": ("caltrain", "amtrak", "zipcar", "lime", "gasoline", "fare"),
    "travel": ("yosemite", "napa", "tulum", "cancun", "motel", "glamping"),
    "event": ("bachelorette", "housewarming", "santa", "potluck", "prom"),
    "activity": ("pickleball", "trivia", "escape", "paintball", "bouldering", "darts"),
    "food": ("pupusas", "dumplings", "poke", "falafel", "kbbq", "brisket", "gelato", "matcha"),
    "illegal_sarcasm": ("shady", "felony", "goons", "loot", "bootleg"),
    "people": ("homie", "fam", "bae", "auntie", "cuz", "pal"),
}

FILLER: tuple[str, ...] = (
    "thanks",
    "thank",
    "you",
    "for",
    "the",
    "stuff",
    "things",
    "lol",
    "ok",
    "yay",
    "last",
    "night",
    "this",
    "week",
    "here",
    "go",
    "sorry",
    "late",
    "split",
    "half",
    "my",
    "share",
    "again",
    "whatever",
    "idk",
)

OFF_DICTIONARY_EMOJIS: tuple[str, ...] = ("🙏", "❤️", "👍", "💯", "🔥", "✅", "🤝", "✨", "👀")
