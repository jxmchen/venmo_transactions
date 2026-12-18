# Results

All numbers come from synthetic data and are illustrative. This file is written by `uv run venmo report`; don't edit it by hand.

## Calibration

20 of 20 checks are within tolerance. Calibration makes the synthetic data *look like* the 2020 summaries; it is matching, not validation.

| Check | 2020 | Synthetic | Tolerance (relative) | OK |
|---|---|---|---|---|
| transactions (full scale) | 7,113,137 | 7,034,760 | ±10% | yes |
| users (full scale) | 3,018,657 | 3,071,500 | ±10% | yes |
| first payment between a pair | 0.7026 | 0.6889 | ±10% | yes |
| emoji-only descriptions | 0.2393 | 0.2317 | ±10% | yes |
| top five emojis in 2020 order | 1 | 1 | ±0% | yes |
| emoji 🍕 per payment | 0.03023 | 0.03387 | ±25% | yes |
| emoji 🍻 per payment | 0.02042 | 0.02022 | ±25% | yes |
| emoji 💸 per payment | 0.01753 | 0.0178 | ±25% | yes |
| emoji 🍷 per payment | 0.01563 | 0.0152 | ±25% | yes |
| emoji 🎉 per payment | 0.01326 | 0.01327 | ±25% | yes |
| category none | 0.4059 | 0.4055 | ±15% | yes |
| category food | 0.2003 | 0.1976 | ±15% | yes |
| category people | 0.1005 | 0.09604 | ±15% | yes |
| category utility | 0.08884 | 0.09335 | ±15% | yes |
| category activity | 0.07662 | 0.07636 | ±15% | yes |
| category transportation | 0.04856 | 0.05126 | ±30% | yes |
| category illegal_sarcasm | 0.03209 | 0.03046 | ±30% | yes |
| category travel | 0.01947 | 0.0201 | ±30% | yes |
| category event | 0.01942 | 0.02054 | ±30% | yes |
| category cash | 0.008357 | 0.008884 | ±30% | yes |

## Q1. What are payments for?

351,738 payments by 153,575 users (67,078 followed for a full year). 23.2% of descriptions are only emoji; 40.5% match no category.

| Category | Payments | Share |
|---|---|---|
| No category | 142,613 | 40.5% |
| Food | 69,491 | 19.8% |
| People | 33,781 | 9.6% |
| Utility | 32,834 | 9.3% |
| Activity | 26,857 | 7.6% |
| Transportation | 18,030 | 5.1% |
| Illegal/Sarcasm | 10,715 | 3.0% |
| Event | 7,223 | 2.1% |
| Travel | 7,069 | 2.0% |
| Cash | 3,125 | 0.9% |

Dictionary against the generator's true categories (a consistency check: the generator writes descriptions from the same vocabulary): right 97.0% of the time it finds a category; finds one for 90.0% of categorized payments.

## Q2. How does activity change over the first year?

A user is active in a month if they make or receive a payment; months count from each user's first payment.

| Month | Active | Categorized share | Mean payments |
|---|---|---|---|
| 0 | 100.0% | 67.7% | 1.43 |
| 1 | 27.5% | 18.4% | 0.39 |
| 2 | 25.6% | 17.2% | 0.37 |
| 3 | 24.0% | 16.1% | 0.35 |
| 4 | 22.4% | 15.1% | 0.33 |
| 5 | 21.3% | 14.7% | 0.31 |
| 6 | 20.3% | 13.8% | 0.30 |
| 7 | 19.1% | 13.2% | 0.29 |
| 8 | 18.4% | 12.6% | 0.28 |
| 9 | 17.7% | 12.0% | 0.27 |
| 10 | 16.9% | 11.6% | 0.26 |
| 11 | 16.3% | 11.1% | 0.25 |

Food share of payments by month: averaged over users active that month, and 2020-style over all users (users who stopped count as zero):

| Month | Active users | All users |
|---|---|---|
| 0 | 19.8% | 19.8% |
| 1 | 19.9% | 5.5% |
| 2 | 19.6% | 5.0% |
| 3 | 19.6% | 4.7% |
| 4 | 19.6% | 4.4% |
| 5 | 20.4% | 4.3% |
| 6 | 20.0% | 4.1% |
| 7 | 20.0% | 3.8% |
| 8 | 20.0% | 3.7% |
| 9 | 19.3% | 3.4% |
| 10 | 19.8% | 3.3% |
| 11 | 20.2% | 3.3% |

## Q3. The network

153,575 users, 242,300 friendships (mean 3.2 friends, max 88); average clustering 0.071; 92.2% in the largest component; 42.1% have a single friend.

Leiden finds 5,434 communities (modularity 0.86); the generator planted 10,092. Agreement: ARI 0.09, purity 0.21, completeness 0.70, NMI 0.68. NMI is a poor headline here: putting everyone alone scores 0.84.

Homophily: assortativity of each category's share across friendships, for users with 3+ categorized payments, against 100 shuffled networks and against the generator's true tastes.

| Category | Observed | Shuffled (mean ± sd) | True tastes |
|---|---|---|---|
| activity | 0.066 | +0.002 ± 0.007 | 0.350 |
| cash | 0.063 | -0.002 ± 0.005 | 0.359 |
| event | 0.066 | -0.002 ± 0.005 | 0.390 |
| food | 0.066 | -0.000 ± 0.004 | 0.364 |
| illegal_sarcasm | 0.069 | -0.002 ± 0.003 | 0.369 |
| people | 0.068 | -0.000 ± 0.007 | 0.380 |
| transportation | 0.066 | -0.001 ± 0.004 | 0.345 |
| travel | 0.083 | +0.003 ± 0.006 | 0.354 |
| utility | 0.066 | -0.002 ± 0.004 | 0.346 |

Means over categories: observed 0.068, shuffled -0.000, true tastes 0.362.

Observed mixes are noisy estimates of tastes, so homophily grows with the payments required:

| Min. payments | Users | Mean assortativity |
|---|---|---|
| 1 | 78,744 | 0.033 |
| 3 | 21,964 | 0.068 |
| 10 | 3,019 | 0.138 |

## Q4. Predicting the rest of the first year (main: planted influence)

Mean Poisson deviance and MAE over all users and prediction points. Gap closed = how much of the distance from a baseline to the oracle (which knows each user's hidden state) a model covers.

| Validation | Model | Features | Deviance | MAE | Gap closed (pace) | Gap closed (mean) |
|---|---|---|---|---|---|---|
| cv | zero | n/a | n/a | 1.709 |  |  |
| cv | mean | n/a | 3.671 | 1.966 |  |  |
| cv | pace | n/a | 4.938 | 3.329 |  |  |
| cv | oracle | n/a | 0.602 | 0.689 |  |  |
| cv | glm | rf | 2.250 | 1.476 | 62% | 46% |
| cv | glm | spending | 2.250 | 1.475 | 62% | 46% |
| cv | glm | network | 2.220 | 1.462 | 63% | 47% |
| cv | glm | friends | 2.220 | 1.461 | 63% | 47% |
| cv | hgb | rf | 2.211 | 1.455 | 63% | 48% |
| cv | hgb | spending | 2.215 | 1.457 | 63% | 47% |
| cv | hgb | network | 2.180 | 1.440 | 64% | 49% |
| cv | hgb | friends | 2.180 | 1.440 | 64% | 49% |
| cohort | zero | n/a | n/a | 1.677 |  |  |
| cohort | mean | n/a | 3.604 | 1.972 |  |  |
| cohort | pace | n/a | 4.907 | 3.306 |  |  |
| cohort | oracle | n/a | 0.605 | 0.684 |  |  |
| cohort | glm | rf | 2.209 | 1.461 | 63% | 47% |
| cohort | glm | spending | 2.211 | 1.461 | 63% | 46% |
| cohort | glm | network | 2.198 | 1.475 | 63% | 47% |
| cohort | glm | friends | 2.199 | 1.474 | 63% | 47% |
| cohort | hgb | rf | 2.194 | 1.451 | 63% | 47% |
| cohort | hgb | spending | 2.202 | 1.456 | 63% | 47% |
| cohort | hgb | network | 2.194 | 1.459 | 63% | 47% |
| cohort | hgb | friends | 2.192 | 1.459 | 63% | 47% |

Mean deviance by prediction point (cross-validation; boosted trees with all features):

| t | Pace | Mean | Boosted trees | Oracle |
|---|---|---|---|---|
| 0 | 18.94 | 5.78 | 4.62 | 0.86 |
| 1 | 9.50 | 5.52 | 3.83 | 0.78 |
| 2 | 6.46 | 5.19 | 3.26 | 0.71 |
| 3 | 4.85 | 4.78 | 2.74 | 0.66 |
| 4 | 3.81 | 4.33 | 2.32 | 0.62 |
| 5 | 3.06 | 3.85 | 1.94 | 0.58 |
| 6 | 2.45 | 3.33 | 1.60 | 0.55 |
| 7 | 1.95 | 2.79 | 1.31 | 0.52 |
| 8 | 1.50 | 2.23 | 1.03 | 0.50 |
| 9 | 1.10 | 1.63 | 0.79 | 0.46 |
| 10 | 0.69 | 0.97 | 0.54 | 0.39 |

Paired comparisons, boosted trees: drop in deviance when a feature set is added (95% bootstrap interval over users). Early = prediction points t < 6.

| Validation | Points | Without | With | Gain |
|---|---|---|---|---|
| cohort | all | network | friends | +0.0025 [+0.0006, +0.0045] |
| cohort | all | rf | spending | -0.0085 [-0.0108, -0.0064] |
| cohort | all | spending | friends | +0.0106 [+0.0064, +0.0148] |
| cohort | all | spending | network | +0.0081 [+0.0040, +0.0124] |
| cohort | early | network | friends | +0.0047 [+0.0015, +0.0077] |
| cohort | early | rf | spending | -0.0121 [-0.0160, -0.0083] |
| cohort | early | spending | friends | +0.0260 [+0.0199, +0.0330] |
| cohort | early | spending | network | +0.0214 [+0.0146, +0.0287] |
| cv | all | network | friends | +0.0004 [-0.0005, +0.0015] |
| cv | all | rf | spending | -0.0031 [-0.0043, -0.0019] |
| cv | all | spending | friends | +0.0348 [+0.0315, +0.0382] |
| cv | all | spending | network | +0.0344 [+0.0310, +0.0378] |
| cv | early | network | friends | +0.0007 [-0.0009, +0.0024] |
| cv | early | rf | spending | -0.0051 [-0.0070, -0.0031] |
| cv | early | spending | friends | +0.0544 [+0.0488, +0.0598] |
| cv | early | spending | network | +0.0537 [+0.0481, +0.0597] |

## Q4. Predicting the rest of the first year (no-influence: no influence planted)

Mean Poisson deviance and MAE over all users and prediction points. Gap closed = how much of the distance from a baseline to the oracle (which knows each user's hidden state) a model covers.

| Validation | Model | Features | Deviance | MAE | Gap closed (pace) | Gap closed (mean) |
|---|---|---|---|---|---|---|
| cv | zero | n/a | n/a | 1.456 |  |  |
| cv | mean | n/a | 3.052 | 1.674 |  |  |
| cv | pace | n/a | 5.124 | 3.368 |  |  |
| cv | oracle | n/a | 0.594 | 0.642 |  |  |
| cv | glm | rf | 2.135 | 1.351 | 66% | 37% |
| cv | glm | spending | 2.135 | 1.351 | 66% | 37% |
| cv | glm | network | 2.110 | 1.339 | 67% | 38% |
| cv | glm | friends | 2.111 | 1.340 | 67% | 38% |
| cv | hgb | rf | 2.097 | 1.331 | 67% | 39% |
| cv | hgb | spending | 2.099 | 1.332 | 67% | 39% |
| cv | hgb | network | 2.073 | 1.320 | 67% | 40% |
| cv | hgb | friends | 2.073 | 1.320 | 67% | 40% |
| cohort | zero | n/a | n/a | 1.413 |  |  |
| cohort | mean | n/a | 2.990 | 1.684 |  |  |
| cohort | pace | n/a | 5.099 | 3.341 |  |  |
| cohort | oracle | n/a | 0.592 | 0.632 |  |  |
| cohort | glm | rf | 2.094 | 1.337 | 67% | 37% |
| cohort | glm | spending | 2.095 | 1.337 | 67% | 37% |
| cohort | glm | network | 2.076 | 1.330 | 67% | 38% |
| cohort | glm | friends | 2.079 | 1.334 | 67% | 38% |
| cohort | hgb | rf | 2.073 | 1.325 | 67% | 38% |
| cohort | hgb | spending | 2.078 | 1.327 | 67% | 38% |
| cohort | hgb | network | 2.074 | 1.332 | 67% | 38% |
| cohort | hgb | friends | 2.074 | 1.333 | 67% | 38% |

Mean deviance by prediction point (cross-validation; boosted trees with all features):

| t | Pace | Mean | Boosted trees | Oracle |
|---|---|---|---|---|
| 0 | 19.37 | 4.68 | 4.11 | 0.89 |
| 1 | 9.90 | 4.52 | 3.58 | 0.80 |
| 2 | 6.79 | 4.28 | 3.13 | 0.72 |
| 3 | 5.12 | 3.98 | 2.69 | 0.67 |
| 4 | 4.03 | 3.62 | 2.28 | 0.62 |
| 5 | 3.22 | 3.22 | 1.92 | 0.57 |
| 6 | 2.57 | 2.80 | 1.58 | 0.54 |
| 7 | 2.03 | 2.35 | 1.27 | 0.50 |
| 8 | 1.55 | 1.89 | 0.99 | 0.46 |
| 9 | 1.11 | 1.39 | 0.75 | 0.42 |
| 10 | 0.68 | 0.84 | 0.50 | 0.35 |

Paired comparisons, boosted trees: drop in deviance when a feature set is added (95% bootstrap interval over users). Early = prediction points t < 6.

| Validation | Points | Without | With | Gain |
|---|---|---|---|---|
| cohort | all | network | friends | +0.0000 [-0.0014, +0.0016] |
| cohort | all | rf | spending | -0.0043 [-0.0059, -0.0029] |
| cohort | all | spending | friends | +0.0038 [+0.0002, +0.0074] |
| cohort | all | spending | network | +0.0038 [+0.0008, +0.0074] |
| cohort | early | network | friends | -0.0004 [-0.0026, +0.0022] |
| cohort | early | rf | spending | -0.0064 [-0.0091, -0.0041] |
| cohort | early | spending | friends | +0.0096 [+0.0038, +0.0154] |
| cohort | early | spending | network | +0.0100 [+0.0049, +0.0158] |
| cv | all | network | friends | -0.0001 [-0.0007, +0.0006] |
| cv | all | rf | spending | -0.0018 [-0.0028, -0.0009] |
| cv | all | spending | friends | +0.0263 [+0.0237, +0.0287] |
| cv | all | spending | network | +0.0264 [+0.0236, +0.0288] |
| cv | early | network | friends | -0.0000 [-0.0011, +0.0012] |
| cv | early | rf | spending | -0.0025 [-0.0041, -0.0009] |
| cv | early | spending | friends | +0.0409 [+0.0365, +0.0449] |
| cv | early | spending | network | +0.0409 [+0.0364, +0.0449] |

## Q5. Does the method recover the planted influence?

Overall: **mixed**. Per validation scheme: cohort no, cv yes. The pre-registered test is the social gain (spending → friends); it counts as recovered when the gain at full influence beats no influence (interval above 0) and the levels are in order, in both schemes.

| Part | Validation | Full minus none | Seed t-interval | Ordered | Recovered |
|---|---|---|---|---|---|
| friends | cv | -0.0005 [-0.0025, +0.0014] | [-0.0026, +0.0015] | no | no |
| friends | cohort | +0.0101 [-0.0028, +0.0235] | [-0.0079, +0.0280] | no | no |
| network | cv | +0.0151 [+0.0098, +0.0202] | [+0.0111, +0.0191] | yes | yes |
| network | cohort | -0.0009 [-0.0302, +0.0213] | [-0.0347, +0.0330] | no | no |
| social | cv | +0.0146 [+0.0089, +0.0204] | [+0.0094, +0.0198] | yes | yes |
| social | cohort | +0.0092 [-0.0101, +0.0238] | [-0.0115, +0.0299] | no | no |

Gain by influence level (relative = the gain as a share of the base set's deviance):

| Part | Validation | Level | Gain | Relative |
|---|---|---|---|---|
| friends | cohort | 0.0 | -0.0021 [-0.0059, +0.0021] | -0.07% |
| friends | cohort | 0.5 | -0.0057 [-0.0122, -0.0004] | -0.18% |
| friends | cohort | 1.0 | +0.0079 [-0.0028, +0.0217] | 0.25% |
| friends | cv | 0.0 | -0.0002 [-0.0016, +0.0010] | -0.01% |
| friends | cv | 0.5 | -0.0019 [-0.0034, -0.0004] | -0.06% |
| friends | cv | 1.0 | -0.0007 [-0.0024, +0.0009] | -0.02% |
| network | cohort | 0.0 | +0.0005 [-0.0092, +0.0094] | 0.02% |
| network | cohort | 0.5 | +0.0208 [+0.0141, +0.0279] | 0.68% |
| network | cohort | 1.0 | -0.0004 [-0.0275, +0.0222] | -0.01% |
| network | cv | 0.0 | +0.0371 [+0.0340, +0.0403] | 1.24% |
| network | cv | 0.5 | +0.0435 [+0.0395, +0.0477] | 1.41% |
| network | cv | 1.0 | +0.0523 [+0.0483, +0.0562] | 1.63% |
| social | cohort | 0.0 | -0.0016 [-0.0135, +0.0079] | -0.05% |
| social | cohort | 0.5 | +0.0151 [+0.0084, +0.0226] | 0.49% |
| social | cohort | 1.0 | +0.0076 [-0.0084, +0.0221] | 0.24% |
| social | cv | 0.0 | +0.0369 [+0.0334, +0.0401] | 1.23% |
| social | cv | 0.5 | +0.0415 [+0.0372, +0.0460] | 1.35% |
| social | cv | 1.0 | +0.0515 [+0.0472, +0.0557] | 1.61% |
