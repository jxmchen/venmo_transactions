"""The synthetic payments generator.

How the data is made (every parameter is in the [synth] section of the config):

1. **Users** join over the data's time span, more of them later (adoption
   grows). Each has a hidden activity level (payments they start per active
   day) and an active lifetime; more active users tend to stay longer.
2. **Friendships**: users belong to communities of varied size. Each user gets
   a number of friendship "stubs" (more active users get more); most stubs pair
   within the community, the rest across the whole network. Some friends of a
   user then become friends of each other (triadic closure), which creates the
   triangles that clustering measures.
3. **Influence** (the planted effect): a user's activity and lifetime are
   multiplied by exp(influence x friends' z), rescaled so that their product
   averages 1 (equal expected volume with and without influence). Friends'
   z sums the hidden activity of the friends whose active periods overlap the
   user's, over sqrt(1 + their number), standardized. With influence = 0,
   friends don't change a user's behaviour, though payments still flow between
   friends.
4. **Payments**: each user starts payments at their effective rate, at uniform
   times within their active window, each to a friend who is active at that
   moment, chosen uniformly; with no active friend, the payment doesn't happen.
5. **Categories and descriptions**: each user has spending tastes drawn around
   their community's tastes (homophily). A payment's true category comes from
   the payer's tastes, or it has none. Its description is built from that
   category's dictionary words and emojis, words the dictionary doesn't know,
   filler words, and sometimes a token from another category or a 🎉.

Latent draws (users, network, tastes) use their own random streams, so the
`main` and `no-influence` variants share the same users, network and tastes and
differ only through the influence.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import polars as pl

from .. import dictionary
from ..config import SynthConfig
from . import vocab

SECONDS_PER_DAY = 86_400


@dataclass(frozen=True)
class Dataset:
    """What the generator makes: the public-looking data, and the truth behind it."""

    transactions: pl.DataFrame  # the 2020 columns
    true_categories: pl.DataFrame  # story_id, true_category, unlisted
    users: pl.DataFrame  # hidden parameters per user
    friendships: pl.DataFrame  # the network payments flow along: user_a < user_b


def _streams(seed: int) -> dict[str, np.random.Generator]:
    names = ["users", "network", "tastes", "payments", "descriptions"]
    children = np.random.SeedSequence(seed).spawn(len(names))
    return {n: np.random.default_rng(s) for n, s in zip(names, children, strict=True)}


def _join_days(rng: np.random.Generator, n: int, days: int, growth: float) -> np.ndarray:
    """Join days with density proportional to exp(growth * day / days)."""
    u = rng.random(n)
    if growth == 0:
        return u * days
    out: np.ndarray = days * np.log1p(u * np.expm1(growth)) / growth
    return out


def _communities(rng: np.random.Generator, n: int, median: float, sigma: float) -> np.ndarray:
    """A community id per user; sizes are log-normal (at least 2)."""
    sizes: list[int] = []
    total = 0
    while total < n:
        size = max(2, round(float(median * np.exp(sigma * rng.standard_normal()))))
        sizes.append(size)
        total += size
    ids = np.repeat(np.arange(len(sizes)), sizes)[:n]
    return rng.permutation(ids)


def _pair(stubs: np.ndarray) -> np.ndarray:
    """Consecutive stubs as edges (an odd one out is dropped)."""
    m = len(stubs) // 2 * 2
    return stubs[:m].reshape(-1, 2)


def _network(
    rng: np.random.Generator,
    community: np.ndarray,
    degree: np.ndarray,
    within: float,
    closure: float,
) -> np.ndarray:
    """Undirected edges (a < b), no self-loops, no duplicates; every user has a friend."""
    n = len(community)
    stubs = np.repeat(np.arange(n), degree)
    local = rng.random(len(stubs)) < within
    loc = stubs[local]
    order = np.lexsort((rng.random(len(loc)), community[loc]))
    loc = loc[order]
    m = len(loc) // 2 * 2
    pairs = loc[:m].reshape(-1, 2)
    same = community[pairs[:, 0]] == community[pairs[:, 1]]
    leftover = np.concatenate([pairs[~same].ravel(), loc[m:], stubs[~local]])
    edges = np.vstack([pairs[same], _pair(rng.permutation(leftover))])
    edges = _clean(edges)

    # triadic closure: some users introduce two of their friends to each other
    adj = _adjacency(n, edges)
    deg = np.diff(adj.indptr)
    eligible = np.flatnonzero((deg >= 2) & (rng.random(n) < closure))
    first = rng.integers(0, deg[eligible])
    second = (first + 1 + rng.integers(0, deg[eligible] - 1)) % deg[eligible]
    start = adj.indptr[eligible]
    closing = np.column_stack([adj.indices[start + first], adj.indices[start + second]])
    edges = _clean(np.vstack([edges, closing]))

    # nobody is left without a friend
    deg = np.bincount(edges.ravel(), minlength=n)
    alone = np.flatnonzero(deg == 0)
    if len(alone):
        partner = rng.integers(0, n - 1, len(alone))
        partner = partner + (partner >= alone)  # never oneself
        edges = _clean(np.vstack([edges, np.column_stack([alone, partner])]))
    return edges


def _clean(edges: np.ndarray) -> np.ndarray:
    edges = np.sort(edges, axis=1)
    edges = edges[edges[:, 0] != edges[:, 1]].astype(np.int64)
    if not len(edges):
        empty: np.ndarray = edges.reshape(0, 2)
        return empty
    m = int(edges.max()) + 1
    code = np.unique(edges[:, 0] * m + edges[:, 1])  # one int per pair: far faster than axis=0
    out: np.ndarray = np.column_stack([code // m, code % m])
    return out


@dataclass(frozen=True)
class Adjacency:
    indptr: np.ndarray
    indices: np.ndarray


def _adjacency(n: int, edges: np.ndarray) -> Adjacency:
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])
    order = np.argsort(src, kind="stable")
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(src, minlength=n), out=indptr[1:])
    return Adjacency(indptr, dst[order])


def _zipf(k: int, s: float = 1.0) -> np.ndarray:
    w: np.ndarray = 1.0 / np.arange(1, k + 1) ** s
    out: np.ndarray = w / w.sum()
    return out


class _Describer:
    """Builds descriptions; all randomness comes from one generator."""

    def __init__(self, cfg: SynthConfig, rng: np.random.Generator) -> None:
        self.cfg = cfg
        self.rng = rng
        d = dictionary.load()
        self.keys = d.keys
        self.words = [c.words for c in d.categories]
        self.emojis = [c.emojis for c in d.categories]
        self.word_p = [_zipf(len(w)) for w in self.words]
        self.emoji_p = [
            _zipf(len(e), z) if e else None
            for e, z in zip(self.emojis, cfg.emoji_zipf, strict=True)
        ]
        self.unlisted = [vocab.UNLISTED[k] for k in self.keys]
        self.weights = np.asarray(cfg.category_weights) / sum(cfg.category_weights)

    def _word(self, c: int) -> str:
        return str(self.rng.choice(self.words[c], p=self.word_p[c]))

    def _emojis(self, c: int) -> list[str]:
        e = str(self.rng.choice(self.emojis[c], p=self.emoji_p[c]))
        n = 1 + int(self.rng.random() < 0.35) + int(self.rng.random() < 0.15)
        if self.rng.random() < 0.6:
            return [e] * n
        return [e] + [str(self.rng.choice(self.emojis[c], p=self.emoji_p[c])) for _ in range(n - 1)]

    def _filler(self, k: int) -> list[str]:
        return [str(w) for w in self.rng.choice(vocab.FILLER, size=k)]

    def describe(self, category: int, unlisted: bool) -> str:
        cfg, rng = self.cfg, self.rng
        if category < 0:  # no true category
            if rng.random() < cfg.uncategorized_emoji_share:
                tokens = [str(rng.choice(vocab.OFF_DICTIONARY_EMOJIS))]
            else:
                tokens = self._filler(int(rng.integers(1, 4)))
            return self._join(tokens)
        if unlisted:
            tokens = [str(rng.choice(self.unlisted[category]))]
            tokens += self._filler(int(rng.integers(0, 3)))
            return self._join(tokens)
        has_emojis = self.emoji_p[category] is not None
        use = cfg.emoji_use[category]
        style = rng.random()
        if has_emojis and style < cfg.emoji_only_share * use:
            tokens = self._emojis(category)
        elif has_emojis and style < (cfg.emoji_only_share + cfg.mixed_share) * use:
            tokens = [self._word(category), *self._filler(int(rng.integers(0, 2)))]
            tokens += self._emojis(category)
        else:
            tokens = [self._word(category), *self._filler(int(rng.integers(0, 3)))]
            rng.shuffle(tokens)
        if rng.random() < cfg.celebration_share:
            tokens.append("🎉")
        if rng.random() < cfg.second_category_share:
            other = int(rng.choice(len(self.keys), p=self.weights))
            if other != category:
                emoji_only = all(dictionary.is_emoji(t) for t in tokens)
                if emoji_only and self.emoji_p[other] is not None:
                    tokens.append(self._emojis(other)[0])
                else:
                    tokens.append(self._word(other))
        return self._join(tokens)

    def _join(self, tokens: list[str]) -> str:
        text = "".join(
            t if dictionary.is_emoji(t) and i and dictionary.is_emoji(tokens[i - 1]) else f" {t}"
            for i, t in enumerate(tokens)
        ).strip()
        if text and self.rng.random() < 0.3:
            text = text[0].upper() + text[1:]
        return text


@dataclass(frozen=True)
class Latent:
    """The hidden state: users, network and tastes (indexes 0..n-1; `ids` are public)."""

    ids: np.ndarray
    join: np.ndarray
    activity: np.ndarray
    lifetime: np.ndarray
    friends_z: np.ndarray
    activity_eff: np.ndarray
    lifetime_eff: np.ndarray
    active_end: np.ndarray
    community: np.ndarray
    edges: np.ndarray
    adj: Adjacency
    taste: np.ndarray
    business: np.ndarray

    @property
    def n(self) -> int:
        return len(self.ids)

    @property
    def degree(self) -> np.ndarray:
        return np.diff(self.adj.indptr)


def _influence_score(
    z_activity: np.ndarray, join: np.ndarray, base_end: np.ndarray, edges: np.ndarray
) -> np.ndarray:
    """Friends' hidden activity, over friends whose base windows overlap the user's.

    Sum of the friends' z over sqrt(1 + their number): a mean shrunk toward 0
    when there are few of them, then standardized across users.
    """
    a, b = edges[:, 0], edges[:, 1]
    overlap = (join[a] < base_end[b]) & (join[b] < base_end[a])
    a, b = a[overlap], b[overlap]
    n = len(z_activity)
    total = np.bincount(a, weights=z_activity[b], minlength=n) + np.bincount(
        b, weights=z_activity[a], minlength=n
    )
    count = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    score = total / np.sqrt(1 + count)
    out: np.ndarray = (score - score.mean()) / score.std()
    return out


def latent(cfg: SynthConfig, seed: int, *, influence: float | None = None) -> Latent:
    """Users, network, influence and tastes; `influence` overrides cfg.influence."""
    beta = cfg.influence if influence is None else influence
    r = _streams(seed)
    n = round(cfg.full_users * cfg.scale)
    k = len(cfg.category_weights)

    ru = r["users"]
    join = _join_days(ru, n, cfg.days, cfg.adoption_growth)
    z_activity = ru.standard_normal(n)
    activity = cfg.activity_median * np.exp(cfg.activity_sigma * z_activity)
    rho = cfg.lifetime_activity_link
    z_life = rho * z_activity + np.sqrt(1 - rho**2) * ru.standard_normal(n)
    lifetime = cfg.lifetime_median_days * np.exp(cfg.lifetime_sigma * z_life)
    rho_k = cfg.degree_activity_link
    z_deg = rho_k * z_activity + np.sqrt(1 - rho_k**2) * ru.standard_normal(n)
    degree_target = np.maximum(
        1, np.round(cfg.degree_median * np.exp(cfg.degree_sigma * z_deg))
    ).astype(np.int64)
    ids = ru.permutation(n) + 1  # public ids don't reveal join order
    business = ru.random(n) < cfg.business_share

    rn = r["network"]
    community = _communities(rn, n, cfg.community_size_median, cfg.community_size_sigma)
    edges = _network(rn, community, degree_target, cfg.within_community, cfg.triadic_closure)
    adj = _adjacency(n, edges)

    # influence on rate and lifetime; scaled so their product averages 1, which keeps
    # the expected volume of both variants about the same
    base_end = np.minimum(join + lifetime, cfg.days)
    friends_z = _influence_score(z_activity, join, base_end, edges)
    lift = np.exp(beta * friends_z)
    lift = lift / np.sqrt(np.mean(lift**2))
    lifetime_eff = lifetime * lift
    active_end = np.minimum(join + lifetime_eff, cfg.days)
    # rescale rates so the expected number of payments started is the same as without
    # influence (lifetimes are capped by the end of the data, so lift alone isn't enough)
    activity_eff = activity * lift
    activity_eff *= np.sum(activity * (base_end - join)) / np.sum(
        activity_eff * (active_end - join)
    )

    rt = r["tastes"]
    w = np.asarray(cfg.category_weights) / sum(cfg.category_weights)
    n_comm = int(community.max()) + 1
    comm_taste = rt.dirichlet(cfg.community_taste_concentration * k * w, n_comm)
    mix = cfg.homophily * comm_taste[community] + (1 - cfg.homophily) * w
    taste = np.vstack([rt.dirichlet(cfg.user_taste_concentration * k * row) for row in mix])

    return Latent(
        ids=ids,
        join=join,
        activity=activity,
        lifetime=lifetime,
        friends_z=friends_z,
        activity_eff=activity_eff,
        lifetime_eff=lifetime_eff,
        active_end=active_end,
        community=community,
        edges=edges,
        adj=adj,
        taste=taste,
        business=business,
    )


REJECTION_TRIES = 32


def payments(lat: Latent, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(payer, payee, day) sorted by day: who pays whom, and when.

    Each user starts payments at their effective rate, at uniform times in their
    active window. The payee is a friend active at that moment, chosen uniformly
    among them; a payment with no active friend doesn't happen.
    """
    join, end, adj = lat.join, lat.active_end, lat.adj
    deg = lat.degree
    count = rng.poisson(lat.activity_eff * (end - join))
    payer = np.repeat(np.arange(lat.n), count)
    day = join[payer] + rng.random(len(payer)) * (end - join)[payer]
    payee = np.full(len(payer), -1, dtype=np.int64)

    # rejection sampling: draw a friend, keep it if active at that time
    todo = np.arange(len(payer))
    for _ in range(REJECTION_TRIES):
        if not len(todo):
            break
        p = payer[todo]
        f = adj.indices[adj.indptr[p] + (rng.random(len(todo)) * deg[p]).astype(np.int64)]
        ok = (join[f] <= day[todo]) & (day[todo] < end[f])
        payee[todo[ok]] = f[ok]
        todo = todo[~ok]
    # the rest: draw exactly among the active friends, if there are any
    for i in todo:
        friends = adj.indices[adj.indptr[payer[i]] : adj.indptr[payer[i] + 1]]
        active = friends[(join[friends] <= day[i]) & (day[i] < end[friends])]
        if len(active):
            payee[i] = active[int(rng.integers(len(active)))]
    kept = payee >= 0
    payer, payee, day = payer[kept], payee[kept], day[kept]
    order = np.argsort(day, kind="stable")
    return payer[order], payee[order], day[order]


def generate(cfg: SynthConfig, seed: int, *, influence: float | None = None) -> Dataset:
    """Generates a dataset; `influence` overrides cfg.influence (for the no-influence variant)."""
    lat = latent(cfg, seed, influence=influence)
    r = _streams(seed)
    k = len(cfg.category_weights)
    rp = r["payments"]
    payer, payee, day = payments(lat, rp)

    # true categories from the payer's tastes
    n_paid = np.bincount(payer, minlength=lat.n)
    per_user = rp.multinomial(n_paid, lat.taste)
    by_payer = (
        np.concatenate([np.repeat(np.arange(k), row) for row in per_user])
        if len(payer)
        else np.zeros(0, dtype=np.int64)
    )
    # deal each payer's categories out in random order: payments are sorted by time,
    # so a fixed order would make categories drift over a user's lifetime
    rank = np.lexsort((rp.random(len(payer)), payer))
    category = np.empty(len(payer), dtype=np.int64)
    category[rank] = by_payer
    uncategorized = rp.random(len(payer)) < cfg.uncategorized_share
    category = np.where(uncategorized, -1, category)
    unlisted = (~uncategorized) & (rp.random(len(payer)) < cfg.unlisted_share)
    charge = rp.random(len(payer)) < cfg.charge_share

    describer = _Describer(cfg, r["descriptions"])
    descriptions = [
        describer.describe(int(c), bool(u)) for c, u in zip(category, unlisted, strict=True)
    ]

    ids, business = lat.ids, lat.business
    start = datetime.fromisoformat(cfg.start)
    seconds = np.floor(day * SECONDS_PER_DAY).astype(np.int64)
    story_id = np.arange(1, len(payer) + 1, dtype=np.int64)
    transactions = pl.DataFrame(
        {
            "user1": ids[payer],
            "user2": ids[payee],
            "seconds": seconds,
            "description": pl.Series(descriptions, dtype=pl.String),
            "transaction_type": np.where(charge, "charge", "payment"),
            "is_business": business[payer] | business[payee],
            "story_id": story_id,
        }
    ).select(
        "user1",
        "user2",
        (pl.lit(start) + pl.duration(seconds=pl.col("seconds"))).alias("datetime"),
        "description",
        "transaction_type",
        "is_business",
        "story_id",
    )
    keys = dictionary.load().keys
    true_categories = pl.DataFrame(
        {
            "story_id": story_id,
            "true_category": [keys[c] if c >= 0 else dictionary.UNCATEGORIZED for c in category],
            "unlisted": unlisted,
        }
    )
    users = pl.DataFrame(
        {
            "user": ids,
            "community": lat.community,
            "join_day": lat.join,
            "activity": lat.activity,
            "activity_eff": lat.activity_eff,
            "lifetime_days": lat.lifetime,
            "lifetime_eff": lat.lifetime_eff,
            "active_end_day": lat.active_end,
            "friends_z": lat.friends_z,
            "degree": lat.degree,
            "is_business": business,
            **{f"taste_{key}": lat.taste[:, i] for i, key in enumerate(keys)},
        }
    )
    friendships = pl.DataFrame(
        {"user_a": ids[lat.edges[:, 0]], "user_b": ids[lat.edges[:, 1]]}
    ).select(
        pl.min_horizontal("user_a", "user_b").alias("user_a"),
        pl.max_horizontal("user_a", "user_b").alias("user_b"),
    )
    return Dataset(transactions, true_categories, users, friendships)
