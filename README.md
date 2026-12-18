# Venmo payments: what they're for, who keeps paying, and whether friends matter

A 2020 class project, rebuilt in Python. It asks how early in a user's first year we can predict how active they will be, and whether the people they pay help predict it.

**All data here is synthetic.** The real payments can't be published, so a seeded generator makes data with the same columns and roughly the same summaries as the 2020 data. The numbers below are illustrative: they show the method working, not facts about Venmo users. The synthetic data gives one thing the real data never could: **a known right answer.** The generator plants the effects, so we can check whether the method finds them, and that it finds nothing when nothing is planted.

- The original notebook, with a list of what the rebuild fixes, is in [`original-2020/`](original-2020/).
- The analysis plan was written before the results: [`docs/analysis_plan.md`](docs/analysis_plan.md). Every later change is listed at its end.
- Every result below is generated into [`docs/results.md`](docs/results.md); the Spark parity figures come from its tests.
- The full working, with more charts, is in the notebook: [`notebooks/venmo_report.ipynb`](notebooks/venmo_report.ipynb).

## The short version

1. **Most users are active only in their first month.** 27% make or receive a payment in their second month, and 16% in their twelfth. This comes from the generator's lifetimes, which aren't among its calibration checks.
2. **An average over all users can't tell churn from changing tastes.** The 2020 notebook averaged spending shares over everyone, so users who had stopped counted as zeros. In this generator tastes are fixed, and the same chart still "falls" from 20% to 3% food, while the share among active users stays flat. The 2020 chart may have been showing churn, not a change in spending.
3. **Friends spend alike, but less than their tastes would say.** Friends' category mixes correlate at about 0.07, against 0 in shuffled networks. Their true tastes, known from the generator, correlate at about 0.36. A handful of payments is a noisy reading of a taste.
4. **Models beat the baselines, but much of each user's hidden state stays hidden.** Boosted trees close 63–64% of the gap between a naive "same pace" forecast and an oracle that knows each user's hidden state.
5. **The network helps prediction, but that isn't evidence of influence.** Adding network features cuts error clearly. Under cross-validation they help almost as much in data with no influence planted: the generator gives active users more friends, and friendships are found through payments. Friends' activity adds little beyond that.
6. **The method doesn't cleanly recover the planted influence.** The pre-registered test passes under cross-validation and fails when the model is tested on later joiners. The verdict is **mixed**.

## Data

The generator ([`src/venmo/synth/`](src/venmo/synth/)) makes users with hidden tastes, activity levels and lifetimes. It builds a friendship network with communities and taste homophily. Then it writes payments with text descriptions (words and emoji) from a category dictionary. Influence is a dial: in the `main` dataset, users whose friends are hidden-active pay more often and stay longer; in `no-influence` they don't. The two datasets share the same users, network and tastes. The generator is calibrated to 20 summaries from the 2020 notebook. All 20 are within tolerance, but calibration is matching, not validation ([results](docs/results.md#calibration)).

The `main` dataset has 351,738 payments by 153,575 users. 67,078 of them joined early enough to be followed for a full year.

## Q1. What are payments for?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/categories-dark.png">
  <img alt="Share of payments by category: uncategorized 40.5%, food 19.8%, people 9.6%, utility 9.3%, the rest under 8% each" src="docs/figures/categories.png">
</picture>

The 2020 dictionary maps words and emoji to nine categories. Ties go to the most specific match, and collisions are reported when the dictionary loads. 23% of descriptions are only emoji. 40.5% match nothing. Against the generator's true categories, the dictionary is right 97% of the time it finds a category. That is a consistency check, not an accuracy estimate: the generator writes descriptions from the same vocabulary.

## Q2. How does activity change over the first year?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/churn-dark.png">
  <img alt="Share of users paying in each month of their first year: 100% in month 0, 27% in month 1, falling slowly to 16% in month 11" src="docs/figures/churn.png">
</picture>

Months are counted on each user's own clock, from their first payment made or received. A user is active in a month if they make or receive a payment. Most of the drop happens at once. The shape comes from the generator's lifetime settings, so it illustrates the method rather than measuring anything.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/profile-dark.png">
  <img alt="Food share by lifetime month: flat near 20% among active users; the average over all users falls from 20% to about 3%" src="docs/figures/profile.png">
</picture>

The 2020 notebook's version of this chart showed spending shares falling toward zero. Here every user's tastes are fixed by construction, yet the 2020-style average over all users still falls, because users who stopped paying count as zeros. Averaging only over users active that month, the share is flat, as it should be. The point is about the method: on the real data, the 2020 average couldn't separate churn from changing tastes.

## Q3. The payment network

Two users are friends if either paid the other. The result has 242,300 friendships, a mean of 3.2 friends and a long tail. 42% of users have a single friend, and 92% sit in one connected piece.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/degree-dark.png">
  <img alt="Degree distribution on log-log axes, falling steadily from 42% with one friend to a few users with 80 or more" src="docs/figures/degree.png">
</picture>

Leiden finds 5,434 communities (modularity 0.86). Against the 10,092 the generator planted, the agreement is weak (adjusted Rand 0.09): with three friends each, most planted communities are barely visible in payments.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/homophily-dark.png">
  <img alt="For each category, friends' spending mixes correlate about 0.07, shuffled networks about 0, true tastes about 0.35 to 0.39" src="docs/figures/homophily.png">
</picture>

Friends' spending is more alike than chance in every category. It is far less alike than their tastes, because three or four payments are a noisy reading of a taste. Requiring more payments brings the observed figure up: 0.03 at one or more, 0.07 at three or more, 0.14 at ten or more.

## Q4. Predicting the rest of the first year

At the end of each lifetime month *t* (0 to 10), predict how many payments a user will make in the rest of their first year. Users are followed only if the data covers their full year. Four nested feature sets:

| Set | Adds |
|---|---|
| Recency & frequency | payments so far, active days, days since the last one, pace |
| + spending | the user's category shares so far (food as the reference) |
| + network | friends, friends of friends, clustering, PageRank, community size (weekly snapshots, so nothing from the future leaks in) |
| + friends' activity | friends' payments so far and their category mix |

The models are a Poisson GLM and boosted trees with a Poisson loss, one per *t*. Validation is cross-validation by user, plus a second scheme that trains on earlier joiners and tests on later ones. The baselines are zero, the user's pace so far, and the average user. The ceiling is an oracle that re-simulates each user 200 times from the generator's hidden state.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/deviance-dark.png">
  <img alt="Mean Poisson deviance by prediction point: pace 19 at t=0, average user 5.8, boosted trees 4.6, oracle 0.9; all converge by t=10" src="docs/figures/deviance.png">
</picture>

Mean Poisson deviance over all users and points: pace 4.94, average user 3.67, boosted trees 2.18, oracle 0.60. Under cross-validation the trees close 63–64% of the pace-to-oracle gap with any feature set, and so do they on later joiners. The oracle's deviance (0.60) is pure chance: no feature could remove it, since the oracle knows everything the generator knows. The rest of the trees' 2.18 is each user's hidden activity and lifetime, which a few weeks of history only partly reveal.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/gains-dark.png">
  <img alt="Drop in deviance from adding each feature set: spending slightly negative, network +0.054 under cross-validation and +0.021 on later joiners, friends' activity near zero" src="docs/figures/gains.png">
</picture>

Over the first six prediction points, paired over users with 95% bootstrap intervals:

- **Spending shares** slightly *hurt* (−0.005). In this generator a user's mix carries nothing about how much they'll pay, so the extra features only add variance.
- **The network** helps: +0.054 [+0.048, +0.060] under cross-validation, +0.021 [+0.015, +0.029] on later joiners.
- **Friends' activity** adds +0.001 [−0.001, +0.002] under cross-validation, +0.005 [+0.001, +0.008] on later joiners.

**This is not evidence that friends influence each other.** Under cross-validation, the same social step (spending → all features) gains +0.054 [+0.049, +0.060] in the `main` data and still +0.041 [+0.037, +0.045] in the `no-influence` data. There are two reasons. The generator gives more active users more friends, by design (`degree_activity_link = 0.8`). And friendships are found through payments, so a user's friend count, the number of distinct people they have paid or been paid by, is partly a second count of their own activity. On later joiners the picture is less one-sided: +0.026 [+0.020, +0.033] with influence against +0.010 [+0.004, +0.015] without (see [results](docs/results.md)).

## Q5. Does the method recover the planted influence?

The test was fixed in the plan before any of its results were seen. Two parts were added later but still before any truth result: requiring both validation schemes, and 8 seeds instead of 3 (deviation 9 in the plan). Re-generate the data at three influence levels (none, half, full) with 8 seeds each, smaller than the main data. Measure the social gain (spending → spending + network + friends' activity) at each level. Influence counts as recovered if the full-minus-none contrast is above zero (two-stage bootstrap, seeds paired across levels) and the levels are in order, **under both validation schemes**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/truth-dark.png">
  <img alt="Gain by planted influence in three panels. Social gain: cross-validation rises from 0.037 to 0.052; later joiners noisy around 0 to 0.015. Network half: the same pattern. Friends' activity half: flat near zero" src="docs/figures/truth.png">
</picture>

| | Cross-validation | Later joiners |
|---|---|---|
| Social gain (pre-registered), full minus none | +0.015 [+0.009, +0.020], in order: **passes** | +0.009 [−0.010, +0.024], not in order: **fails** |
| Network half | +0.015 [+0.010, +0.020], in order | −0.001 [−0.030, +0.021], not in order |
| Friends' activity half | −0.001 [−0.003, +0.001], not in order | +0.010 [−0.003, +0.024], not in order |

The verdict is **mixed**. Three things stand out:

- **The gain grows with influence under cross-validation, but it starts high.** With no influence at all it is already 0.037, which is the confounding from Q4. On later joiners it starts near zero (−0.002), peaks at half influence (+0.015) and falls back at full (+0.008). The influence signal is the 0.015 rise on top of that.
- **It rises in the network half, not in friends' activity.** The generator's influence score sums friends' hidden activity over √(1 + number of friends), so it grows with the number of friends, and the number of friends is tied to activity. That is the network set's territory. Friends' payments so far add nothing once it is in.
- **On later joiners the test is too noisy to say.** The intervals are much wider and cover zero.

An honest reading: on these data, prediction gains from the network can't be read as social influence without a design that separates influence from selection and activity. That would need, for example, timing of adoption, or exogenous changes to the network.

## Engines

The main engine is Polars + DuckDB + igraph. A second engine in PySpark + GraphFrames ([`src/venmo/spark_engine.py`](src/venmo/spark_engine.py)) computes the same features. The parity tests require it to match the main engine on every shared column (29 of them, to 1e-12), and GraphFrames degrees and clustering to match igraph exactly. The weekly snapshot metrics (clustering, weighted PageRank, community size) are only in the main engine. Writing the parity test found a real bug: the main engine's mean friend payments were being rounded by DuckDB's decimal division.

## Limitations

- **Synthetic data.** The data is calibrated to 2020 summaries, but its structure is whatever the generator assumes. Real users may churn, connect and spend differently.
- **Shapes come from the generator.** Churn, fixed tastes and the degree–activity link are its assumptions, so the charts illustrate the method on known ground; they don't measure Venmo users.
- **Friendships come from payments.** There is no separate friend list, so the network and activity are tangled by construction (Q4, Q5).
- **The dictionary is checked only against itself.** The generator writes descriptions from the same vocabulary the dictionary reads.
- **One planted mechanism.** Influence here raises activity and lifetime. A different mechanism, such as friends shifting each other's spending mix, might be easier or harder to find.

## Reproduce

Needs [uv](https://docs.astral.sh/uv/). The full pipeline takes about 25 minutes on a laptop, most of it the truth study.

```bash
uv sync
uv run venmo all      # generate, categorize, describe, network, model, truth, report
uv run pytest
```

The Spark engine is optional and needs Java 17 or 21. GraphFrames downloads its Java library from Maven Central the first time it runs.

```bash
uv sync --extra spark
uv run venmo spark    # recompute features in Spark and check them against the main engine
uv run pytest -m spark
```

Settings are in [`configs/default.toml`](configs/default.toml). Every stage saves its results with a fingerprint of the settings, code and library versions, and refuses to build on stale ones.

### Layout

```
src/venmo/
  synth/          generator, calibration
  dictionary.py   categories from words and emoji
  categorize.py   Q1      lifetime.py   Q2
  network.py      Q3      social.py     exact friend features (DuckDB)
  features.py, model.py, oracle.py   Q4
  truth.py        Q5      spark_engine.py   the PySpark + GraphFrames engine
  report/         figures (light and dark), results.md
configs/  tests/  notebooks/  docs/  original-2020/
```

## Credit

The 2020 version was a group project for a graduate course in data analytics.

## License

[MIT](LICENSE)
