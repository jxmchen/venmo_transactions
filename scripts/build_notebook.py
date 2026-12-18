"""Write notebooks/venmo_report.ipynb from the cells below (unexecuted).

uv run python scripts/build_notebook.py && uv run python scripts/run_notebook.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NOTEBOOK = Path(__file__).resolve().parent.parent / "notebooks" / "venmo_report.ipynb"

CELLS: list[tuple[str, str]] = [
    (
        "md",
        """# Venmo payments: analysis report

All data here is **synthetic** and every number is illustrative (see the README). The notebook
reads the results that `uv run venmo all` saved; it recomputes nothing expensive, so it runs in
seconds. The same charts and numbers are in `docs/results.md`.""",
    ),
    (
        "code",
        """import polars as pl
from IPython.display import Image, display

from venmo import config, store
from venmo.report import figures, results

pl.Config.set_tbl_rows(30)
pl.Config.set_tbl_hide_dataframe_shape(True)
figures.DPI = 110  # keeps the notebook small
cfg = config.load()
saved = {name: store.load(name, cfg) for name in results.STAGES}
out = config.DATA_DIR / "notebook-figures"
out.mkdir(parents=True, exist_ok=True)


def show(chart, stage):
    display(Image(filename=chart(saved[stage], out, figures.LIGHT)))""",
    ),
    (
        "md",
        """## Calibration

The generator is tuned to 20 summaries from the 2020 notebook. Passing means the synthetic data
*looks like* the 2020 data in these respects; it doesn't validate anything else.""",
    ),
    ("code", """saved["calibrate"].tables["checks"]"""),
    ("md", """## Q1. What are payments for?"""),
    (
        "code",
        """show(figures.categories_chart, "describe")
d = saved["describe"]
print({k: v for k, v in d.facts.items() if k != "accuracy"})
d.tables["top_emojis"]""",
    ),
    (
        "md",
        """The dictionary against the generator's true categories. This is a consistency check:
the generator writes descriptions from the same vocabulary. Rows are the true category, columns
the dictionary's.""",
    ),
    (
        "code",
        """print(d.facts["accuracy"])
(d.tables["confusion"]
 .pivot(on="category", index="true_category", values="payments")
 .fill_null(0))""",
    ),
    (
        "md",
        """## Q2. Activity over the first year

Months are counted from each user's first payment. Only users the data follows for a full year
are included.""",
    ),
    (
        "code",
        """show(figures.churn_chart, "describe")
show(figures.profile_chart, "describe")""",
    ),
    (
        "md",
        """The 2020-style average (over all users, churned ones counting as zero) falls for every
category; the average over users active that month is flat. The full table:""",
    ),
    (
        "code",
        """(d.tables["profile_by_month"]
 .pivot(on="month", index=["average", "category"], values="share")
 .sort("average", "category"))""",
    ),
    ("md", """## Q3. The payment network"""),
    (
        "code",
        """n = saved["network"]
show(figures.degree_chart, "network")
show(figures.ego_chart, "network")
{k: v for k, v in n.facts.items() if k != "community_agreement"}""",
    ),
    (
        "md",
        """Leiden communities against the planted ones. NMI looks respectable but isn't a good
headline here: a partition that puts every user alone scores higher.""",
    ),
    ("code", """n.facts["community_agreement"]"""),
    (
        "code",
        """show(figures.homophily_chart, "network")
n.tables["homophily_by_threshold"]""",
    ),
    (
        "md",
        """## Q4. Predicting the rest of the first year

Poisson deviance by model and feature set (cross-validation by user, and training on earlier
joiners to test on later ones), then the paired comparisons between feature sets.""",
    ),
    (
        "code",
        """show(figures.deviance_chart, "model-main")
m = saved["model-main"]
m.tables["metrics"].sort("scheme", "model", "set")""",
    ),
    ("code", """m.tables["gap_closed"].sort("scheme", "model", "set")"""),
    (
        "code",
        """show(figures.gains_chart, "model-main")
m.tables["comparisons"].filter(pl.col("model") == "hgb").sort("scheme", "points", "without")""",
    ),
    (
        "md",
        """The same comparisons in data with **no influence planted**. The network still helps
almost as much: friend counts are tied to a user's own activity, both by the generator's design
and because friendships are found through payments.""",
    ),
    (
        "code",
        """(saved["model-no-influence"].tables["comparisons"]
 .filter(pl.col("model") == "hgb")
 .sort("scheme", "points", "without"))""",
    ),
    (
        "md",
        """Deviance by prediction point: everything converges as the remaining horizon shrinks.""",
    ),
    (
        "code",
        """(m.tables["metrics_by_t"]
 .filter((pl.col("scheme") == "cv")
         & (pl.col("model").is_in(["pace", "mean", "oracle"])
            | ((pl.col("model") == "hgb") & (pl.col("set") == "friends"))))
 .pivot(on="t", index="model", values="deviance"))""",
    ),
    (
        "md",
        """## Q5. Does the method recover the planted influence?

8 seeds by 3 influence levels at a smaller scale. The pre-registered test is the social gain;
it must pass under both validation schemes.""",
    ),
    (
        "code",
        """show(figures.truth_chart, "truth")
t = saved["truth"]
print(t.facts)
t.tables["verdicts"]""",
    ),
    ("code", """t.tables["levels"].sort("part", "scheme", "level")"""),
    ("md", """Per-seed gains show how much the result moves between synthetic worlds:"""),
    (
        "code",
        """(t.tables["gains"]
 .filter(pl.col("part") == "social")
 .group_by("scheme", "level", "seed")
 .agg(pl.col("gain").mean())
 .pivot(on="seed", index=["scheme", "level"], values="gain")
 .sort("scheme", "level"))""",
    ),
    (
        "md",
        """## Summary

See the README for the write-up. In short: activity collapses after the first month; spending
profiles of active users don't drift; friends spend alike but far less than their tastes; models
close about two-thirds of the gap to an oracle; network features help prediction, but mostly
because they measure a user's own activity; and the planted influence is recovered under
cross-validation only, so the verdict is mixed.""",
    ),
]


def main() -> None:
    nb = new_notebook()  # type: ignore[no-untyped-call]
    nb.cells = [
        new_markdown_cell(src) if kind == "md" else new_code_cell(src)  # type: ignore[no-untyped-call]
        for kind, src in CELLS
    ]
    nb.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, NOTEBOOK)  # type: ignore[no-untyped-call]
    # the cells above are written by hand; CI checks the notebook's format too
    subprocess.run([sys.executable, "-m", "ruff", "format", "-q", str(NOTEBOOK)], check=True)  # noqa: S603
    print(f"wrote {NOTEBOOK}")


if __name__ == "__main__":
    main()
