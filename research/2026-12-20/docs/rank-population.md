# When does an empirically optimal rule travel?

[Design](protocol-218.md) · [Theory](rank-learning.md) · [Generator](../experiments/rank_population.py) · [Individual runs](../results/rank_learning/samples.csv) · [Means and Monte Carlo errors](../results/rank_learning/summary.csv)

In the largest growing example, estimating the value of the problem was remarkably easy. The mean absolute error of the estimated value was **0.000003**. Yet even the most favorable extension of any exact empirical policy to unseen types was worse than holding the reference in **64 out of 64** independent samples. This is a synthetic counterexample under a correctly specified uncertainty set.

## Growing numbers of types and ranks

The optimum, empirical policy and averaged policy columns are worst gains on **new signals** computed exactly from the known population probabilities. Larger is better. The empirical method fits the [finite ordered game](rank-game.md) and issues its compact rule. The averaged method uses the [two-sample tree](rank-learning.md). The last column counts samples where the analytic upper bound is strictly negative for every empirical optimum. Counts are out of 64.

| Pairs | Signals | Optimum | Value error | Empirical policy | Averaged policy | All optima lose |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 12 | 0.020833 | 0.009603 | −0.127756 | −0.421224 | 23 |
| 8 | 48 | 0.005208 | 0.001048 | −0.096467 | −0.265859 | 35 |
| 32 | 192 | 0.001302 | 0.000157 | −0.074588 | −0.146321 | 48 |
| 128 | 768 | 0.000326 | 0.000021 | −0.057198 | −0.074170 | 59 |
| 512 | 3,072 | 0.000081 | 0.000003 | −0.050182 | −0.038967 | 64 |

The theory predicts transfer in absolute units. The tree overtook the empirical policy only at the last size and still lost to the unchanged forecast in every one of those repeats. The exact population gain itself is vanishing here. A rule that always held the reference would look excellent in this particular family. A separate [two-type problem](../results/rank_learning/two.csv) shows why that rule cannot work uniformly. Its optimal value tends to 0.5. The exact lower bound on expected regret times the square root of the sample size there was between 0.05016 and 0.05052 over the five tested sample sizes.

The [finite probability calculation](../results/rank_learning/forced.csv) uses only the terms with 1 through 12 donor and 1 through 6 recipient counts. The resulting upper bound on the **expected** gain of any empirical optimum is −0.03910 at 512 pairs and approaches −0.03931. This computation does not depend on the simulation seeds.

## Fixed populations

Each row below uses 2,048 sampled signals and 32 draws of the training set for a fixed 16-type, 24-rank population. The bands, maps, masses and other inputs are drawn once per problem. The empirical policy won all three comparisons at this size.

| Problem | Population optimum | Empirical policy | Averaged policy |
|---|---:|---:|---:|
| Unrestricted | 0.103532 | 0.098953 | 0.094623 |
| CDF band | 0.099572 | 0.099458 | 0.099357 |
| Band and private uncertainty | 0.025376 | 0.025364 | 0.025230 |

On the two-type problem with 2,048 observations the values averaged about 0.475 and 0.452 respectively, with a population optimum of 0.497. See the full table for smaller samples. The simple empirical method remains an important control. The theoretical rate by itself provides no reason to replace it on a fixed small grid.

## Reproduction and checks

Run `python -W error::RuntimeWarning -m experiments.rank_population` from the research directory. The 1,440 rows cover 320 growing cases, 640 two-type samples and 480 fixed-population samples. The generator checks the exact step balances and optima against the independent ordered solver and verifies that neither fitted rule exceeds the true population optimum. I also recomputed the two negative-gain rates directly from the saved values. An earlier development summary combined Booleans with missing values and gave incorrect rates. The published run uses numerical indicators with a regression test.

The [next question](protocol-221.md) is whether a single learned surrogate can work at every price chosen later. These are results for the stated prior model. They do not demonstrate gains on earthquakes.
