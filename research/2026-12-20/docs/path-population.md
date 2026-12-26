# Population checks of the entire price path

[Statistical result](path-learning.md) · [Design](protocol-222.md) · [Selection](protocol-223.md) · [Raw simulation results](../results/path_learning/samples.csv) · [Means](../results/path_learning/summary.csv) · [Choices](../results/path_learning/choices.csv)

We used 960 synthetic datasets with exactly known population laws and computed 11 methods or selections per dataset. The learned rule has the proposed worst-case rate. **The empirical rule still won on most fixed populations**. On growing examples a simple fallback beat both. This distinction matters for any application to large-event forecasting.

## What is measured?

Write the two class prices as $(1-t,t)$ with $1/2\le t<1$. The loss is the difference between the true optimal worst gain at that price and the worst gain of the fitted policy. We report the **maximum** such difference over every price in that interval including the high-only limit. Smaller is better. This is a normalized utility, not a change in test-set magnitude error.

For a given type, paired distributions have the same masses on their ordered atoms, though the locations can differ. At any class price, the index of its lower median depends only on those masses and the type's class probabilities. We sort all critical prices, including those of zero-length gaps. As each price is passed we add the change in each pure-rank payoff in original physical units, then minimize over each window. We check both sides of every breakpoint. Between breaks the normalized difference is affine. A tied interpolation common to the rows cannot have a worse regret than the worse endpoint by concavity. There were 1–287 distinct breaks on the four fixed designs and 4–1,024 on the growing ones.

The empirical and tree rules in the main columns use all N observations. Two selectors reserve the last third to choose among seven rules trained without the final third. These candidates are the short empirical and tree rules, the projected reference, the midpoint of each window's physical endpoints, a version of the empirical rule grouping similar class probabilities, and half blends of empirical atoms with tree and with reference atoms. The coarse column uses that shorter sample. The single-price selector maximizes held-out modeled gain at equal prices. The discrepancy selector minimizes the held-out bound in [the theorem](path-learning.md). Neither uses any realized labels.

## Growing populations

Each of the [P218](rank-population.md) pairs now has two positive class probabilities. In the notation there, set low mass $1/2$ and high mass $-c/2$, normalizing each pair of masses into class probabilities and using their sum as the observation's multiplier. The high class has known label 1 on its labelled side of the boundary. Each low mass exceeds the corresponding high mass. At equal prices, moving any estimate outside $[0,1]$ back into that interval strictly helps. Within the interval the normalized payoff is exactly the earlier payoff divided by four. Thus the upper bound for **all exact empirical optima** at the equal price transfers directly.

Mean worst-price regret across 64 samples per row is as follows.

| N | Empirical | Tree | Coarse | Projected reference | Single-price choice | Discrepancy choice |
|---:|---:|---:|---:|---:|---:|---:|
| 12 | .040035 | .194638 | .027022 | .006667 | .016575 | .039005 |
| 48 | .029805 | .116361 | .020558 | .001718 | .001718 | .005263 |
| 192 | .018173 | .049243 | .010826 | .000433 | .000433 | .000433 |
| 768 | .014424 | .021000 | .005623 | .000108 | .000108 | .000108 |
| 3,072 | .012279 | .008364 | .002938 | .000027 | .000027 | .000027 |

The analytic cap was negative for every empirical extension in 25, 36, 45, 58 and 64 of 64 draws respectively. At N = 3,072 its mean was −.009105 and even the largest cap was −.000440. At that size the tree beat the empirical rule on average. It still lost to simply coarsening scores. From N = 192 both validation procedures always chose the projected reference. At equal prices it makes no change, which is nearly optimal on these growing cases. At sufficiently high prices it may issue a different action.

## Fixed populations

Each design has 24 types and eight gaps per class. We average equally over four problems and 32 independent training samples per problem.

| N | Empirical | Tree | Coarse | Projected reference | Single-price choice | Discrepancy choice |
|---:|---:|---:|---:|---:|---:|---:|
| 12 | .045330 | .087954 | .063036 | .063321 | .034203 | .028323 |
| 48 | .020960 | .045866 | .025661 | .063321 | .025019 | .019046 |
| 192 | .011133 | .023807 | .012980 | .063321 | .014693 | .012004 |
| 768 | .004724 | .011389 | .006069 | .063321 | .007219 | .004922 |
| 3,072 | .002553 | .005456 | .003146 | .063321 | .003070 | .002414 |

At 3,072 samples the discrepancy selector averaged a small improvement over the empirical rule. This depends on the last problem.

| Problem | Empirical | Tree | Single-price choice | Discrepancy choice |
|---|---:|---:|---:|---:|
| Unrestricted, ties | .005534 | .014101 | .008428 | .008087 |
| Sloping bands | .000214 | .000783 | .000374 | .000298 |
| Coarse bands, ties | .001074 | .002589 | .001416 | .001271 |
| Identical probabilities and unrestricted bands | .003388 | .004351 | .002064 | 0 |

The first three gave .002274 for the empirical rule and .003219 for discrepancy selection. Across the four, as the size increased from 12 to 3,072, the single-price and discrepancy choices often differed. A smaller modeled discrepancy can identify useful forecasts but its upper bound can be loose. [The next experiment](protocol-224.md) will fit the whole validation objective directly.

## Checks and reproduction

The largest excess of measured regret over the prefix bound in 10,560 rows was below $6\times10^{-17}$. The generator also checks that the exact population rule has zero discrepancy up to tolerance. Tests compare ordered best responses with enumeration, check arbitrary atoms against independent linear programs, test tied infinite scores and compare the sweep with the original gains on both sides of each price. One development check initially split identical infinite score values by subtracting infinities. Explicit adjacent comparisons corrected that before these runs.

~~~sh
python -W error::RuntimeWarning -m experiments.path_population
~~~

To reproduce in parts, run the command with `--stride 3 --offset 0`, then offsets 1 and 2, then `--stride 3 --combine`. The [generator](../experiments/path_population.py) checks the complete set of experiment identifiers. The [sweep](../experiments/path_validation.py) uses the original pure-rank gains and the [learner](../experiments/path_learning.py) never sees evaluation frequencies in its training objective.
