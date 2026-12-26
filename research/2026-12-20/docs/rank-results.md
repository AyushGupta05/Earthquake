# The uncertainty band failed the earthquake target

[Protocol before assessment](protocol-214.md) · [Rank model](rank-game.md) · [Source](../experiments/rank_replay.py) · [Other regression tests](rank-transfer.md)

P214 estimates how much to trust the percentile positions inside two parts of each forecast. Different signals keep their own physical magnitude values. The probability of crossing the high threshold stays fixed. We used the [P209 solver](rank-game.md) at each of the 16 positive prices and compared the original nominal histogram and the estimated center of the uncertainty band, including at the **same** selected prices. P214 did not use the later [all-price algorithm](universal-rank.md).

## Main comparison

All results are changes in absolute error relative to the median from three ordinary mixtures, with a negative number indicating improvement. High means a high **observed magnitude**, not a large residual. The numbers below average the 1, 3 and 5 s percentage changes with equal weights. The pass rule uses unrounded changes at **each deadline**.

| Smaller retraining | Overall MAE | High MAE | Joint |
|---|---:|---:|---:|
| [GEOFON](../results/rank_risk/pilot/geofon_ledger.csv) | −5.05% | −19.76% | 3/3 |
| [Chile](../results/rank_risk/pilot/chile_ledger.csv) | −2.71% | −53.45% | 2/3 |
| [INSTANCE](../results/rank_risk/pilot/instance_ledger.csv) | −4.48% | −30.30% | 3/3 |
| [STEAD](../results/rank_risk/pilot/stead_ledger.csv) | −5.76% | −42.25% | 3/3 |
| [CWA](../results/rank_risk/pilot/cwa_ledger.csv) | −2.44% | −7.23% | 3/3 |
| Equal comparison weights | −4.09% | −30.60% | 14/15 |
| Pooled recordings | −3.72% | −9.11% | — |

The total was also 14/15 under equal weighting of earthquakes and after omitting any one sequence, 10/15 using the simultaneous descriptive limits, and 12/15 on the separate worst-error band. Against the equal heterogeneous pool P214 passed in 15/15, against the 15 ordinary mixture networks in 14/15 and against [P153](predictable-results.md) in **0/15**. Across recordings and deadlines it improved 186,052 individual high-magnitude errors, increased 74,530 and produced 28,037 new false crossings of the evaluation thresholds along with 25,825 new true crossings. These counts are not independent events.

### Why Chile matters

At 1 second in Chile the reduction in M6+ MAE was 35.61% but overall MAE increased by .000787 magnitude units, or **.316%**. The [paired action comparison](../results/rank_risk/pilot/chile_other.csv) is informative.

| Rule at 1 second | Overall change | M6+ change |
|---|---:|---:|
| P214 | +.316% | −35.61% |
| Same band width centered at uniform ranks | +.343% | −34.70% |
| Estimated center at P214 prices | −1.046% | −33.80% |
| Continuous histogram at P214 prices | −1.046% | −33.96% |
| Estimated center at its own prices | −.937% | −50.03% |
| Continuous histogram at its own prices | −.938% | −49.78% |

Holding the price choice fixed, removing the uncertainty adjustment reduced overall error in **each of five folds**. It reduced the cost of the bad fifth fold and enlarged the improvement in all the others. The adjusted forecast differed from the matched continuous median by about .04 to .05 units on average in each fold. At its own prices the centered rule made a much larger improvement on large events. The [calibration panels](../results/rank_risk/pilot/chile_decisions.csv) had an effective count between one and two independent-weight equivalents in the high class at this deadline. The [observed fold gains](../results/rank_risk/pilot/chile_gains.csv) do not establish why the conditional calibration assumption failed.

### Is there evidence for either mechanism?

| Alternative on the same smaller retrainings | Overall | High | Joint vs three mixtures | P214 wins / losses vs this rule |
|---|---:|---:|---:|---:|
| Previous coarse P206 | −3.76% | −25.52% | 15 | 11 / 1 |
| P212 exact tie recovery | −3.76% | −25.52% | 15 | 11 / 1 |
| P214 with uniform center | −4.07% | −29.82% | 14 | 6 / 4 |
| Estimated center at P214 prices | −4.80% | −28.86% | 15 | 0 / 4 |
| Continuous histogram at P214 prices | −4.84% | −29.47% | 15 | 1 / 6 |
| Estimated center at its own prices | −4.62% | −36.70% | 15 | 0 / 13 |
| Continuous histogram at its own prices | −4.69% | −36.31% | 15 | 0 / 13 |

Joint comparisons exclude trade-offs. P214 had larger pooled errors than the center and the matched continuous median on both objectives. The center at its own prices passed all 15 joint comparisons against equal averaging, the three mixtures and the 15 ordinary mixtures, but none against P153. Better apparent protection of **modeled** gains did not translate into improvements against the strongest comparisons.

The [P212 repair](physical-transfer.md) left the P206 price choice fixed. Across the pilots and historical tests it attained the selected priced support to within $10^{-15}$ on the fitting panels. The largest earlier P206 shortfall on reapplication in the smaller fits was .0000325 on the overall gain. In the actual test data the repair changed just 5 smaller-run forecasts and 54 historical forecasts by more than $10^{-9}$. The smaller tests had 13 two-metric ties and two cases with neither joint win nor joint loss. The historical tests had nine such ties and two joint losses. For all these decisions, repeated one-row and batch forecasts on the smaller and historical panels agreed to within $5\times10^{-15}$.

## Other comparisons

* The [historical replay](../results/rank_risk/archive) gave −1.70% overall and −24.83% high with equal weights, or −.87% and −7.50% pooled. The joint count was 13/15, 12/15 with equal-event weighting, 13/15 after deletion, 9/15 at the simultaneous limits and 4/15 against equal pooling. At 1 second the all-record increases were .404% on INSTANCE and .015% on CWA. At its own prices the estimated center passed 15/15 against three mixtures and 6/15 against equal pooling. The historical models can overlap calibration training.
* [Full GEOFON](../results/rank_risk/full/geofon_ledger.csv) gave −4.06% and −18.89%. [California](../results/verified/rank_risk/archive/ceed_local_ledger.csv) gave −2.78% and −42.88%. These were 3/3 against three mixtures but 0/3 against P153. The latter test is within the corrected California catalogue.
* The [later Japanese recordings](../results/rank_risk/time/knet_ledger.csv) gave −20.86% and −19.67%, with 3/3 against three mixtures. At fixed prices P214 beat the continuous median on both metrics at all three deadlines. It beat the center with its own prices in one comparison and lost two. The [rotation](../results/rank_risk/rotate/knet_ledger.csv) gave −12.14% and −22.14%.
* The [capped USGS primary test](../results/rank_risk/primary/mlaapde_ledger.csv) gave −3.41% and −7.96%. All six new M6 crossings were false. The [enlarged version](../results/rank_risk/enlarged/mlaapde_ledger.csv) gave −3.54% and −9.36%. In the [uncapped time split](../results/rank_risk/uncapped/mlaapde_ledger.csv) P214 gave −1.58% and −7.57%, introducing 96 false and 13 true M6 crossings over the deadlines. All three comparisons passed against three mixtures on each of those panels. On the uncapped test P214 failed all three comparisons against P145 and P153.

P214 fails the original criterion. The evidence justifies separating the change to an ordinary median from the subsequent tail adjustment in [a follow-up](protocol-219.md). It does not establish that this change will solve the problem.
