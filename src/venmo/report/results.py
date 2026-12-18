"""docs/results.md: every number the README and the charts quote, from the saved results."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import polars as pl

from ..store import Results

STAGES = ("calibrate", "describe", "network", "model-main", "model-no-influence", "truth")
SET_ORDER = ("rf", "spending", "network", "friends")


def _table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _pct(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}%}"


NONE = "n/a"


def _num(x: float | None) -> str:
    return NONE if x is None else f"{x:.3f}"


def _value(x: float) -> str:
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.4g}"


def _column_mean(df: pl.DataFrame, column: str) -> float:
    return float(df.select(pl.col(column).mean()).item())


def _interval(est: float, lo: float, hi: float) -> str:
    return f"{est:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def _calibration(r: Results) -> str:
    checks = r.tables["checks"]
    ok = int(checks["ok"].sum())
    return (
        "## Calibration\n\n"
        f"{ok} of {checks.height} checks are within tolerance. Calibration makes the synthetic "
        "data *look like* the 2020 summaries; it is matching, not validation.\n\n"
        + _table(
            ("Check", "2020", "Synthetic", "Tolerance (relative)", "OK"),
            (
                (c, _value(a), _value(b), f"\u00b1{t:.0%}", "yes" if ok else "no")
                for c, a, b, t, ok in checks.select(
                    "check", "target_2020", "synthetic", "tolerance", "ok"
                ).iter_rows()
            ),
        )
    )


def _describe(r: Results) -> str:
    f = r.facts
    acc = f["accuracy"]
    shares = r.tables["category_shares"].sort("share", descending=True)
    act = r.tables["activity_by_month"].sort("month")
    food = (
        r.tables["profile_by_month"]
        .filter(pl.col("category") == "food")
        .pivot(on="average", index="month", values="share")
        .sort("month")
    )
    return "\n\n".join(
        [
            "## Q1. What are payments for?",
            f"{f['payments']:,} payments by {f['users']:,} users ({f['eligible_users']:,} "
            f"followed for a full year). {_pct(f['emoji_only_share'])} of descriptions are only "
            f"emoji; {_pct(f['uncategorized_share'])} match no category.",
            _table(
                ("Category", "Payments", "Share"),
                (
                    (lbl, f"{n:,}", _pct(s))
                    for lbl, n, s in shares.select("label", "payments", "share").iter_rows()
                ),
            ),
            "Dictionary against the generator's true categories (a consistency check: the "
            "generator writes descriptions from the same vocabulary): right "
            f"{_pct(acc['right_when_found'])} of the time it finds a category; finds one for "
            f"{_pct(acc['found_when_categorized'])} of categorized payments.",
            "## Q2. How does activity change over the first year?",
            "A user is active in a month if they make or receive a payment; months count "
            "from each user's first payment.",
            _table(
                ("Month", "Active", "Categorized share", "Mean payments"),
                (
                    (m, _pct(a), _pct(c), f"{p:.2f}")
                    for m, a, c, p in act.select(
                        "month", "active_share", "categorized_share", "mean_payments"
                    ).iter_rows()
                ),
            ),
            "Food share of payments by month: averaged over users active that month, and "
            "2020-style over all users (users who stopped count as zero):",
            _table(
                ("Month", "Active users", "All users"),
                (
                    (m, _pct(a), _pct(e))
                    for m, a, e in food.select("month", "active", "all users").iter_rows()
                ),
            ),
        ]
    )


def _network(r: Results) -> str:
    f = r.facts
    ca = f["community_agreement"]
    h = r.tables["homophily"].sort("category")
    th = r.tables["homophily_by_threshold"]
    deg = r.tables["degree_distribution"]
    single = int(deg.filter(pl.col("degree") == 1)["users"].sum()) / int(deg["users"].sum())
    means = {c: _column_mean(h, c) for c in ("observed", "shuffled_mean", "true_tastes")}
    return "\n\n".join(
        [
            "## Q3. The network",
            f"{f['users']:,} users, {f['friendships']:,} friendships (mean "
            f"{f['mean_degree']:.1f} friends, max {f['max_degree']}); average clustering "
            f"{f['average_clustering']:.3f}; {_pct(f['largest_component_share'])} in the largest "
            f"component; {_pct(single)} have a single friend.",
            f"Leiden finds {f['communities']:,} communities (modularity {f['modularity']:.2f}); "
            f"the generator planted {ca['planted']:,}. Agreement: ARI {ca['ari']:.2f}, purity "
            f"{ca['purity']:.2f}, completeness {ca['completeness']:.2f}, NMI {ca['nmi']:.2f}. "
            f"NMI is a poor headline here: putting everyone alone scores "
            f"{ca['nmi_everyone_alone']:.2f}.",
            "Homophily: assortativity of each category's share across friendships, for users "
            f"with {f['mix_min_payments']}+ categorized payments, against 100 shuffled networks "
            "and against the generator's true tastes.",
            _table(
                ("Category", "Observed", "Shuffled (mean ± sd)", "True tastes"),
                (
                    (c, f"{o:.3f}", f"{m:+.3f} ± {s:.3f}", f"{t:.3f}")
                    for c, o, m, s, t in h.select(
                        "category", "observed", "shuffled_mean", "shuffled_sd", "true_tastes"
                    ).iter_rows()
                ),
            ),
            f"Means over categories: observed {means['observed']:.3f}, shuffled "
            f"{means['shuffled_mean']:+.3f}, true tastes {means['true_tastes']:.3f}.",
            "Observed mixes are noisy estimates of tastes, so homophily grows with the payments "
            "required:",
            _table(
                ("Min. payments", "Users", "Mean assortativity"),
                (
                    (m, f"{u:,}", f"{a:.3f}")
                    for m, u, a in th.select("min_payments", "users", "assortativity").iter_rows()
                ),
            ),
        ]
    )


def _model(r: Results, variant: str) -> str:
    gap = r.tables["gap_closed"]
    metrics = r.tables["metrics"]
    comp = r.tables["comparisons"].filter(pl.col("model") == "hgb")
    rows = []
    for scheme in ("cv", "cohort"):
        base = metrics.filter((pl.col("scheme") == scheme) & (pl.col("set") == "-"))
        for model_name in ("zero", "mean", "pace", "oracle"):
            row = base.filter(pl.col("model") == model_name)
            if row.height:
                dev = row["deviance"].item()
                rows.append(
                    (scheme, model_name, NONE, _num(dev), f"{row['mae'].item():.3f}", "", "")
                )
        for model_name in ("glm", "hgb"):
            for s in SET_ORDER:
                g = gap.filter(
                    (pl.col("scheme") == scheme)
                    & (pl.col("model") == model_name)
                    & (pl.col("set") == s)
                ).row(0, named=True)
                m = metrics.filter(
                    (pl.col("scheme") == scheme)
                    & (pl.col("model") == model_name)
                    & (pl.col("set") == s)
                ).row(0, named=True)
                rows.append(
                    (
                        scheme,
                        model_name,
                        s,
                        _num(m["deviance"]),
                        f"{m['mae']:.3f}",
                        _pct(g["gap_closed"], 0),
                        _pct(g["gap_closed_from_mean"], 0),
                    )
                )
    by_t = (
        r.tables["metrics_by_t"]
        .filter(
            (pl.col("scheme") == "cv")
            & (
                pl.col("model").is_in(["pace", "mean", "oracle"])
                | ((pl.col("model") == "hgb") & (pl.col("set") == "friends"))
            )
        )
        .pivot(on="model", index="t", values="deviance")
        .sort("t")
    )
    title = "planted influence" if variant == "main" else "no influence planted"
    return "\n\n".join(
        [
            f"## Q4. Predicting the rest of the first year ({variant}: {title})",
            "Mean Poisson deviance and MAE over all users and prediction points. Gap closed = "
            "how much of the distance from a baseline to the oracle (which knows each user's "
            "hidden state) a model covers.",
            _table(
                (
                    "Validation",
                    "Model",
                    "Features",
                    "Deviance",
                    "MAE",
                    "Gap closed (pace)",
                    "Gap closed (mean)",
                ),
                rows,
            ),
            "Mean deviance by prediction point (cross-validation; boosted trees with all "
            "features):",
            _table(
                ("t", "Pace", "Mean", "Boosted trees", "Oracle"),
                (
                    (t, f"{p:.2f}", f"{m:.2f}", f"{h:.2f}", f"{o:.2f}")
                    for t, p, m, h, o in by_t.select(
                        "t", "pace", "mean", "hgb", "oracle"
                    ).iter_rows()
                ),
            ),
            "Paired comparisons, boosted trees: drop in deviance when a feature set is added "
            "(95% bootstrap interval over users). Early = prediction points t < 6.",
            _table(
                ("Validation", "Points", "Without", "With", "Gain"),
                (
                    (sc, p, a, b, _interval(g, lo, hi))
                    for sc, p, a, b, g, lo, hi in comp.sort("scheme", "points", "without")
                    .select("scheme", "points", "without", "with", "gain", "lo", "hi")
                    .iter_rows()
                ),
            ),
        ]
    )


def _truth(r: Results) -> str:
    v = r.tables["verdicts"]
    levels = r.tables["levels"]
    return "\n\n".join(
        [
            "## Q5. Does the method recover the planted influence?",
            f"Overall: **{r.facts['recovered']}**. Per validation scheme: "
            + ", ".join(f"{k} {'yes' if ok else 'no'}" for k, ok in r.facts["by_scheme"].items())
            + ". The pre-registered test is the social gain (spending → friends); it counts as "
            "recovered when the gain at full influence beats no influence (interval above 0) "
            "and the levels are in order, in both schemes.",
            _table(
                (
                    "Part",
                    "Validation",
                    "Full minus none",
                    "Seed t-interval",
                    "Ordered",
                    "Recovered",
                ),
                (
                    (
                        p,
                        sc,
                        _interval(c, lo, hi),
                        f"[{tl:+.4f}, {th:+.4f}]",
                        "yes" if o else "no",
                        "yes" if rec else "no",
                    )
                    for p, sc, c, lo, hi, tl, th, o, rec in v.select(
                        "part",
                        "scheme",
                        "contrast",
                        "lo",
                        "hi",
                        "seed_t_lo",
                        "seed_t_hi",
                        "ordered",
                        "recovered",
                    ).iter_rows()
                ),
            ),
            "Gain by influence level (relative = the gain as a share of the base set's deviance):",
            _table(
                ("Part", "Validation", "Level", "Gain", "Relative"),
                (
                    (p, sc, lvl, _interval(g, lo, hi), _pct(rel, 2))
                    for p, sc, lvl, g, lo, hi, rel in levels.sort("part", "scheme", "level")
                    .select("part", "scheme", "level", "gain", "lo", "hi", "relative")
                    .iter_rows()
                ),
            ),
        ]
    )


def render(results: dict[str, Results]) -> str:
    parts = [
        "# Results\n\nAll numbers come from synthetic data and are illustrative. This file is "
        "written by `uv run venmo report`; don't edit it by hand.",
        _calibration(results["calibrate"]),
        _describe(results["describe"]),
        _network(results["network"]),
        _model(results["model-main"], "main"),
        _model(results["model-no-influence"], "no-influence"),
        _truth(results["truth"]),
    ]
    return "\n\n".join(parts) + "\n"
