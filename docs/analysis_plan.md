# Analysis plan

Written before any results existed, so the questions, definitions and tests could not be chosen to fit the answers. Changes made after results came in are listed under [Deviations](#deviations).

## The data, and why it is synthetic

The 2020 project used a sample of about 7.1 million Venmo payments from a course. That data can't be published, so this project generates **synthetic data** with the same columns:

| column | meaning |
|---|---|
| `user1`, `user2` | payer and payee ids (integers) |
| `datetime` | when the payment happened |
| `description` | the free-text note, often only emojis |
| `transaction_type` | `payment` or `charge` |
| `is_business` | whether a party is a business |
| `story_id` | the payment's id |

The generator is calibrated to the aggregates the 2020 notebook printed (transaction and user counts, category shares, emoji-only share, top emojis), so the data looks like the original at the level the original reported. **Every result is illustrative.** It shows what the method finds on data built a known way, not facts about Venmo users.

Because the generator is ours, every user's **true** parameters are known: their activity level, how long they stay, their spending tastes, and how much their friends' activity raises their own. The project uses this to check its own methods. That is something the 2020 analysis could not do.

## Questions

1. **What do people pay for?** Classify each description into one of nine categories with a word and emoji dictionary. Report category shares, the share of emoji-only descriptions, the top emojis, and how often the dictionary is wrong or silent, measured against the generator's true categories.
2. **How do spending profiles change over a user's first year?** For each lifetime month, the average category shares among users **active that month** (any payment), next to the 2020-style average over all users, in which a user with no payment that month counts as zero. As in 2020, uncategorized payments are a category of their own, so an active user's shares add up to 1 and the all-users shares add up to the share of users active that month. The 2020 notebook correctly said its fall was churn but only plotted the all-user average, so the behaviour of users who stay was never shown.
3. **What does the payment network look like?** Degree distribution, clustering, communities, PageRank, and homophily: do friends spend alike, compared with the same network with categories shuffled?
4. **How early can a user's future activity be predicted?** At the end of lifetime month *t*, predict the number of transactions in months *t*+1 to 11, from four nested feature sets:
   1. recency and frequency;
   2. plus the spending profile;
   3. plus the user's network;
   4. plus the friends' spending and activity.
5. **Does the method recover the truth?** The generator plants a known influence of friends' activity on a user's activity. On data with that influence and on data without it, how much do the network features add?

## Definitions

- **Lifetime.** A user's lifetime starts on their first transaction as payer or payee. Lifetime month *m* is days 30*m* to 30*m* + 29 (`[lifetime] month_days`). The horizon is months 0 to 11 (`[lifetime] months = 12`), days 0 to 359 (`months × month_days − 1`).
  - The 2020 notebook used `ceil(days / 30)`, which made month 0 the first day only.
- **Eligible users.** Only users whose first `months × month_days` days (the first day included) all fall on or before the last day of the data. Users who joined later can't be followed for a full year (right-censoring); including them would make late joiners look like churners. The 2020 notebook included them.
  - **Left-censoring.** Real data has users who were active before the sample starts and look like new joiners. The generator has no activity before its first day, so there is none here; on real data, users first seen in an initial burn-in period would be dropped.
- **A user's transactions** are those where they are payer or payee, as in 2020.
- **Friends** at a date: users with at least one transaction with the user on or before that date, in either direction. **Friends of friends:** friends of friends, excluding the user and their friends.
- **Prediction point.** The end of lifetime month *t*, for *t* = 0 to 10. Every feature uses only transactions on or before that day, for the user, their friends and the whole network.
- **Target.** Transactions in lifetime months *t*+1 to 11. The 2020 target counted months 0 to 12, so it included the past the features were built from.

## Features at a prediction point

| set | features |
|---|---|
| RF | transactions so far; active days; days since the last transaction; transactions per day so far; transactions in month *t* |
| + spending | the share of the user's categorized transactions in each category (one category left out as the reference); share uncategorized |
| + network | number of friends; friends of friends; local clustering coefficient; PageRank; size of the user's community |
| + friends | friends' activity in the user's month *t*: mean and total; the friends' average spending profile |

- **Friends' activity** is measured on the **user's** clock: the calendar days of the user's lifetime month *t*, for every friend, not each friend's own month *t* (mixing clocks was a 2020 bug). It counts the friends' transactions **with others**, not with the user, so it doesn't re-count the user's own activity.
- **Users with no categorized transactions** get shares of 0 and an indicator, `share_uncategorized = 1`, rather than undefined shares.
- **Exact features.** Friends, friends of friends and friends' activity are computed exactly as of the prediction day.
- **Snapshot features.** PageRank, clustering and communities are computed on **weekly** calendar snapshots of the network: all transactions up to the end of a week. Each prediction point uses the latest snapshot on or before its date, so these never see the future, but can be up to 6 days stale.
  - A user not yet in the latest snapshot would get an indicator and zeros. With 30-day months and weekly snapshots this can't happen (the first prediction point is 29 days after a user's first payment), so the code checks it instead of carrying a constant feature.
  - PageRank sums to 1 over the whole network, so it shrinks as the network grows. It is reported as N × PageRank (1 = average), which is comparable across snapshots.

## Models and evaluation

- **Baselines.** Two baselines:
  - **zero**: the user makes no more transactions;
  - **pace**: the user keeps their rate so far for the remaining days.
- **Models.** Poisson regression on standardized features, and gradient-boosted trees with a Poisson loss. Both suit counts.
- **One model per prediction point** *t*, so the features' weights can change as a user's history grows.
- **Validation.** Cross-validation with folds by user, so a user is never in both training and test. Every model and feature set uses the same folds, so their errors are compared on the same users.
  - Folds by user are still slightly optimistic: a payment between two users counts in both of their targets, and they may sit in different folds.
  - The honest check is therefore the second one: train on users who joined in the first half of the eligible period, test on those who joined later.
- **Metrics:**
  - mean Poisson deviance (the main metric);
  - mean absolute error;
  - root mean squared error (for comparison with 2020's MSE).

  The zero baseline is reported on MAE and RMSE only: its Poisson deviance is infinite whenever the user does make another transaction.

  Differences between feature sets come with bootstrap intervals over users, paired on the same users.
- **Oracle.** Given the generator's hidden state (every user's rates, active windows and network), a user's future count is Poisson with a known mean, and the history adds nothing. That mean is the oracle prediction. Its error is the floor **in expectation**; on a finite sample a model can occasionally beat it. The report gives the share of the gap between the pace baseline and the oracle that each feature set closes.

## Truth recovery (Q5)

**The quantity.** The *social gain*: the Poisson deviance of feature set 2 (RF + spending) minus that of set 4 (everything, network and friends included), for the boosted model, at each prediction point.

**Why a contrast.** Payments are shared between two users, so friends' activity predicts a user's incoming payments even with no influence. The social gain is positive either way; the test is whether it **grows with the planted influence**.

**The design.**
- Influence levels 0, ½ and 1 times the configured value, crossed with several seeds (`[truth]` settings), at a smaller scale to keep it affordable.
- Within a seed, every level shares the same latent users, network and tastes (separate random streams). Payment draws differ, since their counts depend on the influence; replicating over seeds covers that randomness. The users who appear in the data, and so the eligible cohort, differ a little between levels (a user with a low lift may never pay), and the cohort's volume with them; the gain relative to the base set's deviance is reported as a check.
- Both validation schemes as above; the gain is averaged over prediction points 0 to 5, where the history is short and friends matter most.

**Pre-registered reading.** The method "sees" the planted effect if the mean social gain at the full level exceeds the gain at level 0, with a 95% interval (over seeds and users) that excludes 0, and the gain at ½ falls between them. Anything else is reported as a failure to recover it.

**Not tested directly.** The influence coefficient itself acts on hidden quantities (true rates and lifetimes) and is not estimated: the question here is whether its predictive consequence is visible.

## Engines

- **Main engine: Polars + DuckDB.** Polars for dataframes; DuckDB SQL where windows and as-of joins read more clearly.
- **Showcase engine: PySpark + GraphFrames.** The same features, and a parity test requiring the Spark features to equal the main engine's on the same data.
- **Leiden communities** are computed only in the main engine (igraph). Spark has no equivalent, so the parity test excludes them.
- **The other snapshot metrics** (clustering, weighted PageRank and community size in weekly snapshots) are also main-engine only; see deviation 11.

## What would change the plan

Nothing in the results. Bugs, and settings that turn out to be impossible to run, are fixed and listed below with the reason.

## Deviations

Each change from the plan above, and why. None was made after seeing a model result.

1. **Homophily: shuffled network, not shuffled categories.** The comparison network rewires the friendships at random while keeping every user's number of friends (degree-preserving), instead of shuffling categories between users. Both have an expected assortativity near 0; rewiring also keeps the degree sequence, so the gap is what the network's structure adds. *Why:* a stricter null for the same question.
2. **Homophily: payer-side mixes, users with 3 or more categorized payments.** A payment between two friends counts in both of their transactions, so mixes built from both sides make friends look alike by construction (on the main data: 0.23 with both sides, 0.07 with payer side only). Users with fewer than 3 payments have no meaningful mix. *Why:* the first version measured the double counting, not homophily.
3. **Leiden: 5 passes, not run to convergence.** Same modularity (0.908 on the main data) in a fifth of the time, over ~150 weekly snapshots. *Why:* run time.
4. **Oracle by simulation.** The expected count is the average over `[model] oracle_replicates` re-simulations of the payments from the hidden state, not a closed form. It reuses the generator's own rules (a payee must be an active friend; a payment with none is dropped), so it can't drift from them. Simulation noise adds at most 1 / replicates to its mean deviance (about 0.003 with 200 on the main data, where 41% of rows have an expected count of 0). *Why:* a closed form would re-implement the generator, a second place for bugs.
5. **Friends' spending profile: pooled, payer side.** The friends' mix pools the payments they made (summed over friends, so busier friends weigh more), rather than averaging each friend's mix. Payer side only, as in deviation 2. *Why:* a friend with one payment would otherwise weigh as much as one with fifty; and received payments describe a third party's spending.
6. **Communities: ARI as the headline, with baselines.** NMI rewards many small communities (every user alone scores 0.84 against the planted communities, above Leiden's 0.68), so the report leads with ARI and gives purity, completeness and NMI's baselines. *Why:* NMI alone overstated the agreement.
7. **Homophily is reported as a test, next to the truth.** Observed mixes are noisy estimates of tastes, so their assortativity understates homophily, and its size depends on the minimum number of payments. The report gives the true tastes' assortativity on the same users and the value at three thresholds.
8. **Generator fixes before any model was fitted** (found in review): payees are now friends active at the time of payment (before, 45% of payments reached users who hadn't joined yet); the influence averages over friends whose active periods overlap the user's and keeps the expected volume equal with and without it; categories are dealt in random order within a payer (before, they drifted over a user's lifetime). Calibration was re-tuned after each.
9. **Truth recovery: the gain split in two, 8 seeds, both schemes must agree.** Made after reviewing the first model results on the main data, and before any truth-recovery result was seen:
   - **Split.** On the main data, all of the social gain came from the network set (spending → network), none from friends' activity (network → friends); the user's own number of friends carries most of it. That fits the generator: its influence score grows with the number of friends, because friends are biased toward active users. The split is reported next to the pre-registered verdict, which is unchanged; a "recovered" verdict does not by itself mean friends' activity reveals the influence.
   - **Seeds 3 → 8.** With 3 seeds a bootstrap resample is one seed three times with probability 1/9, so the interval rests on very few draws. A t-interval over the per-seed contrasts is reported as a check.
   - **Which scheme decides.** The plan didn't say. Both validation schemes must pass for "recovered"; one passing is "mixed".
   - **Levels.** At least three levels are required, so the "middle level in order" part of the rule can't pass vacuously.
10. **A mean baseline.** The pace baseline does worse than predicting the average target, so the share of the gap to the oracle closed is also reported from a mean baseline (the training users' mean at each *t*). Pace remains the pre-registered reference.
11. **Spark parity covers every feature except the weekly snapshot metrics** (clustering, weighted PageRank, community size). The Spark engine computes the target, recency and frequency, spending and all exact friend features, which must equal the main engine's to 1e-12. On the graph side it checks GraphFrames degrees and clustering against igraph on the full network instead of re-running the snapshots. Made while building step 6, after the results were seen; it changes no result.
