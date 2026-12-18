"""Charts for the README and the notebook, each drawn for light and dark GitHub themes.

Design rules, the same in every chart:
- Color follows meaning: blue for the main measurement, orange for a second
  one compared with it, aqua for a third; gray for references (baselines,
  shuffled networks, the 2020-style average). The palette is the IceCream
  project's, checked for color-vision deficiency in both themes; marks are
  labeled directly and every number is also in docs/results.md.
- One x- and one y-axis per panel, 2px lines, >= 8px markers, a recessive
  grid, and intervals wherever the analysis has them.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")  # files only, no window
import igraph as ig
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
import numpy as np
import polars as pl
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MultipleLocator, PercentFormatter

from ..store import Results


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    text: str
    text_secondary: str
    grid: str
    baseline: str
    blue: str
    orange: str
    aqua: str
    reference: str


LIGHT = Theme(
    "light",
    "#ffffff",
    "#191919",
    "#666666",
    "#e7e7e7",
    "#c2c2c2",
    "#257de0",
    "#f47230",
    "#00b894",
    "#9c9c9c",
)
DARK = Theme(
    "dark",
    "#191919",
    "#efefef",
    "#9c9c9c",
    "#303030",
    "#474747",
    "#338ced",
    "#e76624",
    "#00a888",
    "#7a7a7a",
)
THEMES = (LIGHT, DARK)
DPI = 200  # the notebook lowers this to keep its file small

SET_NAMES = {
    "rf": "Recency & frequency",
    "spending": "+ spending",
    "network": "+ network",
    "friends": "+ friends' activity",
}


def minus(text: str) -> str:
    """Typographic minus signs before numbers; hyphens in words and ranges stay."""
    return re.sub(r"(?<![\w])-(?=\d)", "\u2212", text)


@contextmanager
def _figure(
    theme: Theme, width: float = 8.0, height: float = 4.2, ncols: int = 1
) -> Iterator[tuple[Figure, Any]]:
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": theme.text,
            "axes.labelcolor": theme.text_secondary,
            "xtick.color": theme.text_secondary,
            "ytick.color": theme.text_secondary,
            "axes.edgecolor": theme.baseline,
            "figure.facecolor": theme.surface,
            "axes.facecolor": theme.surface,
            "savefig.facecolor": theme.surface,
            "text.parse_math": False,
        }
    ):
        fig, axes = plt.subplots(1, ncols, figsize=(width, height), layout="constrained")
        for ax in np.atleast_1d(axes):
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(length=0)
        try:
            yield fig, axes
        finally:
            plt.close(fig)


def _title(fig: Figure, ax: Axes, theme: Theme, title: str, subtitle: str) -> None:
    """Title and subtitle at the figure's left edge, a fixed distance above the plot."""
    ax.set_title(" ", pad=34)
    anchor = transforms.blended_transform_factory(fig.transFigure, ax.transAxes)
    styles: tuple[tuple[str, int, dict[str, Any]], ...] = (
        (title, 27, {"fontsize": 12.5, "fontweight": "bold", "color": theme.text}),
        (subtitle, 9, {"fontsize": 9.5, "color": theme.text_secondary}),
    )
    for text, offset, style in styles:
        note = ax.annotate(
            text,
            xy=(0.012, 1),
            xycoords=anchor,
            xytext=(0, offset),
            textcoords="offset points",
            va="bottom",
            ha="left",
            annotation_clip=False,
            **style,
        )
        note.set_in_layout(False)


def _label(ax: Axes, theme: Theme, text: str, xy: tuple[float, float], **kw: Any) -> None:
    style: dict[str, Any] = {
        "xytext": (6, 0),
        "textcoords": "offset points",
        "va": "center",
        "fontsize": 9,
        "color": theme.text,
    }
    ax.annotate(minus(text), xy, **(style | kw))


def _dot(ax: Axes, theme: Theme, x: float, y: float, color: str, **kw: Any) -> None:
    ax.plot(
        x,
        y,
        "o",
        markersize=8,
        color=color,
        markeredgecolor=theme.surface,
        markeredgewidth=2,
        zorder=3,
        **kw,
    )


def _save(fig: Figure, out_dir: Path, stem: str, theme: Theme) -> Path:
    path = out_dir / (f"{stem}.png" if theme.name == "light" else f"{stem}-dark.png")
    fig.savefig(path, dpi=DPI)
    return path


# --- Q1 ------------------------------------------------------------------------


def categories_chart(describe: Results, out_dir: Path, theme: Theme) -> Path:
    shares = describe.tables["category_shares"].sort("share")
    labels = [
        "Uncategorized" if c == "none" else str(lbl)
        for c, lbl in zip(shares["category"], shares["label"], strict=True)
    ]
    values = shares["share"].to_numpy()
    colors = [theme.reference if c == "none" else theme.blue for c in shares["category"].to_list()]
    with _figure(theme, height=4.6) as (fig, ax):
        y = np.arange(len(labels))
        ax.barh(y, values, height=0.62, color=colors)
        for yi, v in zip(y, values, strict=True):
            _label(ax, theme, f"{v:.1%}", (float(v), float(yi)))
        ax.set_yticks(y, labels)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlim(0, values.max() * 1.15)
        ax.grid(axis="x", color=theme.grid, linewidth=0.8)
        ax.spines["left"].set_visible(False)
        _title(
            fig,
            ax,
            theme,
            "Q1. What are payments for?",
            "Share of payments by the dictionary's category (synthetic data)",
        )
        return _save(fig, out_dir, "categories", theme)


# --- Q2 ------------------------------------------------------------------------


def churn_chart(describe: Results, out_dir: Path, theme: Theme) -> Path:
    act = describe.tables["activity_by_month"].sort("month")
    month = act["month"].to_numpy()
    share = act["active_share"].to_numpy()
    with _figure(theme) as (fig, ax):
        ax.plot(month, share, color=theme.blue, linewidth=2)
        for m, s in zip(month, share, strict=True):
            _dot(ax, theme, m, s, theme.blue)
        _label(ax, theme, f"{share[1]:.0%} still pay in month 1", (1, share[1]), xytext=(8, 10))
        _label(
            ax,
            theme,
            f"{share[-1]:.0%} in month 11",
            (month[-1], share[-1]),
            xytext=(-4, 14),
            ha="right",
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_ylim(0, 1.05)
        ax.set_xticks(month)
        ax.set_xlabel("Lifetime month (30 days from the first payment)")
        ax.grid(axis="y", color=theme.grid, linewidth=0.8)
        _title(
            fig,
            ax,
            theme,
            "Q2. Most users pay once and stop",
            "Share of users making or receiving a payment in each month of their first year",
        )
        return _save(fig, out_dir, "churn", theme)


def profile_chart(describe: Results, out_dir: Path, theme: Theme, category: str = "food") -> Path:
    p = describe.tables["profile_by_month"].filter(pl.col("category") == category).sort("month")
    active = p.filter(pl.col("average") == "active")
    everyone = p.filter(pl.col("average") == "all users")
    with _figure(theme) as (fig, ax):
        for part, color, text in (
            (active, theme.blue, "Users active that month: flat"),
            (everyone, theme.reference, "2020-style average over all users: falls with churn"),
        ):
            m, s = part["month"].to_numpy(), part["share"].to_numpy()
            ax.plot(m, s, color=color, linewidth=2)
            for mi, si in zip(m, s, strict=True):
                _dot(ax, theme, mi, si, color)
            below = color == theme.reference
            _label(ax, theme, text, (m[-1], s[-1]), xytext=(-4, -14 if below else 12), ha="right")
        ax.yaxis.set_major_locator(MultipleLocator(0.05))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_ylim(0, None)
        ax.set_xticks(active["month"].to_numpy())
        ax.set_xlabel("Lifetime month")
        ax.grid(axis="y", color=theme.grid, linewidth=0.8)
        _title(
            fig,
            ax,
            theme,
            "Q2. Spending profiles don't change; the 2020 average did",
            f"Average share of a user's payments that are {category}, by lifetime month",
        )
        return _save(fig, out_dir, "profile", theme)


# --- Q3 ------------------------------------------------------------------------


def degree_chart(network: Results, out_dir: Path, theme: Theme) -> Path:
    d = network.tables["degree_distribution"]
    x, n = d["degree"].to_numpy(), d["users"].to_numpy()
    share = n / n.sum()
    with _figure(theme) as (fig, ax):
        ax.plot(
            x,
            share,
            "o",
            markersize=8,
            color=theme.blue,
            markeredgecolor=theme.surface,
            markeredgewidth=1.5,
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:g}%"))
        _label(ax, theme, f"{share[0]:.0%} have a single friend", (x[0], share[0]), xytext=(10, 0))
        ax.set_xlabel("Friends (people paid or paid by), log scale")
        ax.set_ylabel("Share of users, log scale")
        ax.grid(color=theme.grid, linewidth=0.8)
        facts = network.facts
        _title(
            fig,
            ax,
            theme,
            "Q3. A sparse network with a long tail",
            f"{facts['users']:,} users, {facts['friendships']:,} friendships, "
            f"{facts['largest_component_share']:.0%} in one connected piece",
        )
        return _save(fig, out_dir, "degree", theme)


def homophily_chart(network: Results, out_dir: Path, theme: Theme) -> Path:
    h = network.tables["homophily"].sort("true_tastes")
    labels = h["category"].str.replace("_", " ").str.to_titlecase().to_list()
    y = np.arange(len(labels))
    with _figure(theme, height=4.8) as (fig, ax):
        for col, color, name in (
            ("shuffled_mean", theme.reference, "Shuffled network"),
            ("observed", theme.blue, "Observed spending"),
            ("true_tastes", theme.orange, "True tastes (generator)"),
        ):
            vals = h[col].to_numpy()
            for i, (yi, v) in enumerate(zip(y, vals, strict=True)):
                _dot(ax, theme, float(v), float(yi), color, label=name if i == 0 else None)
        ax.legend(
            loc="center",
            bbox_to_anchor=(0.55, 0.5),
            frameon=False,
            labelcolor=theme.text,
            handletextpad=0.3,
        )
        ax.axvline(0, color=theme.baseline, linewidth=1, zorder=1)
        ax.set_yticks(y, labels)
        ax.set_ylim(-0.7, len(labels) - 0.3)
        ax.set_xlabel("Assortativity of the category's share across friendships")
        ax.grid(axis="x", color=theme.grid, linewidth=0.8)
        ax.spines["left"].set_visible(False)
        n = int(h["users"][0])
        _title(
            fig,
            ax,
            theme,
            "Q3. Friends spend alike, more than chance, less than their tastes",
            f"{n:,} users with {network.facts['mix_min_payments']}+ categorized payments; "
            "observed mixes are noisy estimates "
            "of tastes",
        )
        return _save(fig, out_dir, "homophily", theme)


def ego_chart(network: Results, out_dir: Path, theme: Theme) -> Path:
    nodes = network.tables["ego_nodes"]
    edges = network.tables["ego_edges"]
    index = {int(u): i for i, u in enumerate(nodes["user"].to_list())}
    g = ig.Graph(
        n=nodes.height,
        edges=[(index[int(a)], index[int(b)]) for a, b in edges.select("a", "b").iter_rows()],
    )
    import random

    state = random.getstate()
    random.seed(int(network.facts["ego_user"]))
    try:
        xy = np.asarray(g.layout_kamada_kawai().coords)
    finally:
        random.setstate(state)
    distance = nodes["distance"].to_numpy()
    with _figure(theme, width=7.0, height=6.0) as (fig, ax):
        for a, b in g.get_edgelist():
            ax.plot(*xy[[a, b]].T, color=theme.baseline, linewidth=1, zorder=1)
        for d, color, size, name in (
            (2, theme.reference, 6, "Friends of friends"),
            (1, theme.orange, 9, "Friends"),
            (0, theme.blue, 14, "The user"),
        ):
            pick = distance == d
            ax.plot(
                xy[pick, 0],
                xy[pick, 1],
                "o",
                markersize=size,
                color=color,
                markeredgecolor=theme.surface,
                markeredgewidth=1.5,
                zorder=3,
                label=name,
                linestyle="none",
            )
        fig.legend(loc="outside lower center", ncols=3, frameon=False, labelcolor=theme.text)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_aspect("equal")
        _title(
            fig,
            ax,
            theme,
            "Q3. One user's neighbourhood",
            f"{int((distance == 1).sum())} friends and {int((distance == 2).sum())} friends of "
            "friends, from payments in the synthetic data",
        )
        return _save(fig, out_dir, "ego", theme)


# --- Q4 ------------------------------------------------------------------------


def deviance_chart(model: Results, out_dir: Path, theme: Theme) -> Path:
    by_t = model.tables["metrics_by_t"].filter(pl.col("scheme") == "cv")
    lines = (
        ("pace", "-", theme.reference, "Pace so far (baseline)", (0, (4, 3))),
        ("mean", "-", theme.reference, "Average user (baseline)", "solid"),
        ("hgb", "friends", theme.blue, "Boosted trees (any feature set)", "solid"),
        ("oracle", "-", theme.aqua, "Oracle: knows the hidden state", "solid"),
    )
    with _figure(theme, height=4.6) as (fig, ax):
        for model_name, set_name, color, name, style in lines:
            part = by_t.filter((pl.col("model") == model_name) & (pl.col("set") == set_name)).sort(
                "t"
            )
            t, dev = part["t"].to_numpy(), part["deviance"].to_numpy()
            ax.plot(t, dev, color=color, linewidth=2, linestyle=style)
            _label(ax, theme, name, (t[0], dev[0]), xytext=(-8, 0), ha="right", fontsize=8.5)
        ax.set_xlim(-6.5, 10.4)
        ax.set_xticks(range(11))
        ax.set_ylim(0, None)
        ax.set_xlabel("Prediction point: end of lifetime month t")
        ax.set_ylabel("Mean Poisson deviance (lower is better)")
        ax.grid(axis="y", color=theme.grid, linewidth=0.8)
        _title(
            fig,
            ax,
            theme,
            "Q4. Models beat the baselines; much of the hidden state stays hidden",
            "Predicting payments in the rest of the first year; cross-validated by user",
        )
        return _save(fig, out_dir, "deviance", theme)


def gains_chart(model: Results, out_dir: Path, theme: Theme) -> Path:
    c = model.tables["comparisons"].filter(
        (pl.col("model") == "hgb") & (pl.col("points") == "early")
    )
    steps = [("rf", "spending"), ("spending", "network"), ("network", "friends")]
    names = ["Add spending", "Add network", "Add friends' activity"]
    with _figure(theme, height=3.8) as (fig, ax):
        y = np.arange(len(steps))[::-1]
        for offset, scheme, color, label in (
            (0.14, "cv", theme.blue, "Cross-validation"),
            (-0.14, "cohort", theme.orange, "Later joiners"),
        ):
            for yi, (a, b) in zip(y, steps, strict=True):
                row = c.filter(
                    (pl.col("scheme") == scheme) & (pl.col("without") == a) & (pl.col("with") == b)
                ).row(0, named=True)
                ax.plot([row["lo"], row["hi"]], [yi + offset] * 2, color=color, linewidth=2)
                _dot(ax, theme, row["gain"], yi + offset, color)
                if yi == y[0]:
                    _label(ax, theme, label, (row["hi"], yi + offset), color=theme.text_secondary)
        ax.axvline(0, color=theme.baseline, linewidth=1)
        ax.set_yticks(y, names)
        ax.set_xlabel("Drop in mean deviance, prediction points 0-5 (95% interval)")
        ax.grid(axis="x", color=theme.grid, linewidth=0.8)
        ax.spines["left"].set_visible(False)
        _title(
            fig,
            ax,
            theme,
            "Q4. The network helps; friends' activity adds little more",
            "Each feature set against the one before it, boosted trees, paired over users",
        )
        return _save(fig, out_dir, "gains", theme)


# --- Q5 ------------------------------------------------------------------------


def truth_chart(truth: Results, out_dir: Path, theme: Theme) -> Path:
    levels = truth.tables["levels"]
    parts = (
        ("social", "Social gain (pre-registered)"),
        ("network", "Network half"),
        ("friends", "Friends' activity half"),
    )
    with _figure(theme, width=10.0, height=4.2, ncols=3) as (fig, axes):
        for ax, (part, name) in zip(axes, parts, strict=True):
            for offset, scheme, color in (
                (-0.04, "cv", theme.blue),
                (0.04, "cohort", theme.orange),
            ):
                rows = levels.filter((pl.col("part") == part) & (pl.col("scheme") == scheme)).sort(
                    "level"
                )
                x = rows["level"].to_numpy() + offset
                ax.plot(x, rows["gain"].to_numpy(), color=color, linewidth=1.5, alpha=0.6)
                for xi, g, lo, hi in rows.select("level", "gain", "lo", "hi").iter_rows():
                    ax.plot([xi + offset] * 2, [lo, hi], color=color, linewidth=2)
                    _dot(ax, theme, xi + offset, g, color)
            ax.axhline(0, color=theme.baseline, linewidth=1)
            ax.set_xticks([0, 0.5, 1], ["None", "Half", "Full"])
            ax.set_xlabel("Planted influence")
            ax.grid(axis="y", color=theme.grid, linewidth=0.8)
            ax.set_title(name, fontsize=10, color=theme.text, loc="left")
        axes[0].set_ylabel("Drop in deviance, t = 0-5")
        verdict = truth.facts["recovered"]
        by = truth.facts["by_scheme"]
        handles = [
            mpl.lines.Line2D(
                [],
                [],
                color=c,
                marker="o",
                markersize=8,
                linewidth=2,
                markeredgecolor=theme.surface,
                label=f"{n}: pre-registered test {'passes' if by[k] else 'fails'}",
            )
            for k, c, n in (
                ("cv", theme.blue, "Cross-validation"),
                ("cohort", theme.orange, "Later joiners"),
            )
        ]
        fig.legend(
            handles=handles,
            loc="outside lower center",
            ncols=2,
            frameon=False,
            labelcolor=theme.text,
        )
        fig.suptitle(
            f"Q5. Is the planted influence recovered? {verdict.capitalize()}",
            x=0.01,
            ha="left",
            fontsize=12.5,
            fontweight="bold",
            color=theme.text,
        )
        return _save(fig, out_dir, "truth", theme)


Chart = Callable[[Results, Path, Theme], Path]

CHARTS: dict[str, tuple[Chart, ...]] = {
    "describe": (categories_chart, churn_chart, profile_chart),
    "network": (degree_chart, homophily_chart, ego_chart),
    "model-main": (deviance_chart, gains_chart),
    "truth": (truth_chart,),
}


def draw_all(results: dict[str, Results], out_dir: Path) -> list[Path]:
    """Every chart in both themes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for stage, charts in CHARTS.items():
        for chart in charts:
            for theme in THEMES:
                paths.append(chart(results[stage], out_dir, theme))
    return paths
