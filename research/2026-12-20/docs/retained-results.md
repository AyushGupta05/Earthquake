# What the retained fraction protected

[Derivation](retained.md) · [Earthquake protocol](protocol-122.md) · [Forecasts](../experiments/retained_policy.py) · [Scoring](../experiments/retained_audit.py) · [Historical and pilot tables](../results/retained) · [California](../results/verified/retained)

A deployable correction can stop short of protected boundaries and still take most of a proposed move on these recordings. Almost all of the historical advantage at 15 networks was available to a simple fixed rule. The guarantee applies to each large-label error. Generalization of mean improvement is a separate empirical question, and the transfer to southern California failed.

## What an individual station would do

Start at the median r of the three free mixtures. Form a second point forecast v from the same prefix. At fifteen networks v is P58. At five v is the three-member P69 specialist combination, with two members added to form the reference. The forecasts share one free mixture in the five-member case. Use the largest upward step toward v of at most one magnitude unit which preserves the reference decisions at 3.95, 4, T−.05 and T. Denote its length by d. T equals 7 for GEOFON, 6 for Chile and 5 elsewhere. Issue $r+f(d)$. For example, when r = 3.8 and v = 4.3, the first boundary at 3.95 limits the step to just below .15. No move is made if the second estimate is lower or r is at least T.

For each deadline and outer fold, training balances two ratios. One measures how much of every possible large-label gain the curve keeps. The other measures retention of the best worst-case **calibration** gain in ordinary absolute error when v can move by .001. See [the method](retained.md) for the objective and numerical brackets. The reference r is fixed for this calculation. The second forecast itself may have used some of the calibration labels. Evaluation labels do not enter the fit. The pilots separate the neural training sequences from the calibration sequences.

## Comparisons with the original three-model mixture

The pilot rows here cover GEOFON, Chile, INSTANCE and STEAD. Each catalogue contributes three comparisons, one per deadline. Percentages are unweighted averages of cellwise percentage changes. The point test requires overall recording MAE to be no higher and high-label MAE to be strictly lower. Event gives every earthquake equal weight within each endpoint. Below compares just MAE on records with labels below T. Band requires point success and no larger absolute-residual CVaR anywhere from 95% to 99%. Leave requires the two signs to survive the separate worst single sequence deletions. Family uses the project's simultaneous upper limits. It does not adjust for searching over methods on development data.

| Data | Models | Point | All | High | Event | Below | Band | Leave | Family |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Archive | 15 | 15/15 | −1.43% | −13.71% | 10 | 14 | 15 | 15 | 7 |
| Archive | 5 | 15/15 | −1.00% | −13.74% | 5 | 12 | 15 | 14 | 6 |
| Smaller training | 15 | 12/12 | −2.74% | −27.40% | 9 | 12 | 11 | 12 | 9 |
| Smaller training | 5 | 11/12 | −2.02% | −27.42% | 6 | 11 | 8 | 11 | 6 |
| Corrected northern California 2019–23 | 15 | 3/3 | −1.82% | −24.58% | 3 | 3 | 3 | 3 | 3 |

* Individual high-label errors never increased. Relative to the reference there were also zero new or lost alerts at the protected thresholds. This does not reduce missed alerts at those thresholds either. In archive replay 83,025 high-label station and deadline combinations strictly improved at fifteen networks and 82,140 at five. A single earthquake can contribute many such combinations.
* The five-model pilot miss was Chile at one second. Overall MAE rose .000611 (+.246%) even as high-label MAE fell .552079 (−24.34%). The fifteen-model pilot's residual-band failure at 5 s in Italy reached +.003831. The five-model pilot had residual increases at 5 s in Italy and 3 and 5 s in STEAD.
* At one second in Taiwan, the non-high MAE increased .000361 at 15 networks. At five it increased .001048, .000498 and .000086 at the three deadlines. An overall gain can coexist with losses on the more common labels.
* The smallest guaranteed fractions across the historical 75 fits at each budget were .9293 and .5410 respectively. In the smaller pilots one Chile fit had no resolved calibrated gain at 15 networks (fold 0, 1 s). It used the unchanged reference. The minimum across all five-model pilot fits was .0116. All nondegenerate primary fraction brackets here had width below .000020 and all gain brackets width below $10^{-9}$. These are numerical optimization diagnostics.

## Did we need the curve?

These controls all use the same locked endpoint. Each entry gives point wins, change in overall MAE and change in high-label MAE. The trained constant balances the two objectives over linear maps. Half and full take the stated fraction of d.

| Data and models | Trained constant | Half | Full |
|---|---|---|---|
| Archive 15 | 15, −1.43%, −13.74% | 15, −.95%, −6.87% | 15, −1.43%, −13.74% |
| Archive 5 | 15, −.99%, −13.99% | 15, −.83%, −7.39% | 13, −.93%, −14.77% |
| Smaller training 15 | 12, −2.74%, −27.50% | 12, −1.84%, −13.75% | 12, −2.74%, −27.50% |
| Smaller training 5 | 11, −2.01%, −27.40% | 12, −1.60%, −13.90% | 11, −1.97%, −27.80% |
| California source 15 | 3, −1.82%, −24.63% | 3, −1.19%, −12.31% | 3, −1.82%, −24.63% |

The half step cleared more of the smaller five-model comparisons and gave up about half the average high-label reduction. At 15 networks the full step was highly competitive. P122 is a useful guarantee on the available gain. We would need a clear improvement over these simple rules to claim that the learned shape is empirically necessary. The [test-label adversary](fold-fractions.md) probes this directly.

## Transfer across time and region

[Protocol](protocol-123.md) · [Transfer implementation](../experiments/retained_transfer.py) · [Tables](../results/retained_transfer)

The first two source fits were each applied unchanged to both periods and regions. Each row has two source fits × three deadlines on the **same** destination earthquakes. The average changes below are in magnitude units, with the original design weights used for the earlier panels.

| Region | Period | M5+ events | M5+ records | Point | Event | Change on all | Change on M5+ |
|---|---|---:|---:|---:|---:|---:|---:|
| North | 2014–18 | 18 | 109 | 5/6 | 4/6 | −.000915 | −.212959 |
| South | 2014–18 | 8 | 237 | 0/6 | 0/6 | +.007249 | −.218053 |
| North | 2024–25 | 2 | 7 | 6/6 | 6/6 | −.005945 | −.064601 |
| South | 2024–25 | 2 | 32 | 0/6 | 0/6 | +.007604 | −.298108 |

The individual lower bound held on every destination high label. In the south, every one of the twelve overall MAE differences was positive. Even the half step passed only one. The two M5+ earthquakes in each later region are far too few to establish reliable performance on new large events.

## Different tasks

[Protocol](protocol-124.md) · [Evaluation](../experiments/retained_numeric.py) · [Tables](../results/retained_numeric) · [Benchmark construction](benchmark.md)

The same fitted curve used only the oriented cutoff as an upper bound on 28 numeric regression datasets. Each direction is one comparison. The forest predictions, two repetitions and folds are fixed. Large means the designated upper or lower tail after orienting each problem. The intervention can reach the cutoff. The individual bound still applies. Changes are divided by the applicable training scale.

| Reference | Point out of 56 | Passed both repetitions | Mean change on all | Mean change on large | New false crossings |
|---|---:|---:|---:|---:|---:|
| Pooled forests (primary) | 34 | 30 | −.000154 | −.009314 | 25 |
| Original reference | 47 | 45 | −.000804 | −.011863 | 462 |
| Homogeneous ensemble | 46 | 43 | −.000766 | −.011614 | 493 |

No individual large-label error increased. All point wins passed the P105 material test. Equal weighting of the 23 task families gives a 59.1% point pass rate for the pooled forests. The two directions share rows. Of the 560 fits in that primary bank, 36 were degenerate and the average guaranteed fraction including them was .445.

On the primary bank P124 improved both metrics against the trained balanced constant in 34 directions and lost both in one. Against half these counts were 14 and five. Against P95 they were 15 and six. Against P108 they were 14 and 18. Against the starting forecast itself the quarter step passed 43 cases and the ordinary curve passed 41. That comparison and the stronger oracle limit the empirical claim for the balanced criterion.
