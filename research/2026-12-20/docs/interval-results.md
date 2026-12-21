# What does a learned forecast between two estimates buy?

A one-second report may spend more on common cases than it gains on rare cases. The uncorrected three-network pool was already strong. The full correction beat it at 3 and 5 seconds in all five archives and at 1 second only in GEOFON. These observations motivated the following study on development data. The [decision log](experiment-index.md) distinguishes choices made before and after inspecting particular results.

## Three steps worth separating

1. A compact estimator begins with a conservative correction a to the pooled median. It uses station agreement in **training**. It also has a specialist v and an issued estimate \(q=a+g(v-a)\), with g inferred from historical disagreements. At test time these use only a single station and only samples available for that deadline. [P58](protocol-58.md) uses 15 networks and [P69](protocol-69.md) uses three.
2. [P78](protocol-78.md) simply issues \(b=a+\sqrt{d/5}(q-a)\) at d seconds. This is the most important control. No claim of novelty rests on the square root.
3. [P82](protocol-82.md) sets \(\tau=d/5\) and learns between the endpoints \(b+\tau(a-b)\) and \(b+\tau(q-b)\). Sort these as \(l,h\) and retain their orientation. Fit the least optimal rule
\[
 F=\max\{l,\max_j\min(l+t_j(h-l),c_j)\}
\]
with nonincreasing cutoffs \(c_j\) and fixed fractions \(t_j\). The [representation and fitting result](interval-rule.md) explains the connection to a shared convex potential for all disagreement widths. An exact dynamic program minimizes priced absolute error with a penalty for leaving b. Both the high-label price increment and the penalty are determined by how much of the available adjustment is concentrated within individual training sequences. [Code](../experiments/deadline.py) and [objective](protocol-79.md) give the choices.

For every label y the excess absolute error relative to b obeys
\[
 |F-y|-|b-y|\le |F-b|
 \le \tau\max(\sqrt{\tau},1-\sqrt{\tau})|q-a|.
\]
The second bound holds for **any** internal choice. Averaging over any subgroup preserves it. At 1 s the multiplier is about .111. At 5 s the whole interval is available. This is an adverse-change limit with respect to b. It cannot certify a gain against the original mixture. The rule also cannot amplify a maximum perturbation of its two endpoints when held fixed. Instability inside the underlying networks or the trees used to construct the endpoints can remain.

[P79](protocol-79.md) fits on a and v without the restriction. [P80](protocol-80.md) shrinks this interval towards b using relative sequence concentration. Both average the extremal solutions. This average keeps the scalar training comparison by convexity and need not itself be radially consistent. The P82 output is a single extremal solution.

## Historical tests

Negative percentages are improvements. These are the unweighted means of 15 percentage changes against the original three free mixtures. The other entries count successes out of 15 at the specified reference, using both error conditions in every cell. Family counts use the existing simultaneous upper endpoints against mix and do not account for searching many methods. The band column tests the entire residual CVaR range from 95% to 99% against mix.

| Networks | Rule | Overall | Large | vs mix | vs same pool | vs eqdgr | Family | Event | Band |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | P78 | −1.70% | −18.42% | 15 | 15 | 12 | 11 | 14 | 13 |
| 3 | P79 | −1.65% | −23.54% | 14 | 7 | 13 | 9 | 15 | 7 |
| 3 | P80 | −1.62% | −22.01% | 14 | 9 | 13 | 11 | 15 | 12 |
| 3 | P82 | −1.73% | −18.82% | 15 | 15 | 12 | 12 | 14 | 13 |
| 15 | P78 | −2.72% | −18.28% | 15 | 15 | 13 | 12 | 15 | 15 |
| 15 | P79 | −2.67% | −24.13% | 15 | 9 | 15 | 13 | 15 | 14 |
| 15 | P80 | −2.66% | −22.32% | 15 | 11 | 14 | 14 | 15 | 15 |
| 15 | P82 | −2.75% | −18.93% | 15 | 15 | 13 | 12 | 15 | 15 |

**What failed.** P79 and P80 increased overall MAE against mix on 1 s Taiwan at three networks. P82 missed eqdgr at 1 s in Italy on the large labels and at 3 and 5 s in Chile on overall error. Its three-network event-weighted overall error rose by .001696 at 1 s in GEOFON. The worst CVaR increases were .004825 and .005947 at 3 and 5 s in Italy. For 15 networks the eqdgr misses were at 1 s in GEOFON and Italy. [Alert changes](boundaries.md) are substantial.

**Where is the gain?** Relative to P78 the average absolute gains of P82 were .000175 overall and .004896 on large labels at three networks, and .000166 and .006627 at 15. The joint criterion held against P78 itself in only 3 and 5 cells respectively. It never held against the full compact correction in the same cell on both metrics. Several simple alternatives, including a fixed midpoint within the narrowed interval, also went 15/15 against the pool at three networks. All 16 P82 choices passed against the pool at 15 networks. The unrestricted fit on a and q (the short control in P79) already passed all 15 cells against mix, eqdgr and pool at 15 networks. The evidence supports the interval and the original forecasts more strongly than a complex fitted choice within it.

The smallest overall improvements against the same pool for P82 are about .000020 and .000139 at three and 15 networks. Single-waveform checks used 16 examples per fold per deadline. The maximum discrepancies against batched decisions were .016303 and .004713 respectively, both in Chile. Every individual P82 discrepancy was within the maximum change to its two inputs. See [numerical stability](stability.md). These are selected waveform checks and give no bound on the mean discrepancy across all records.

**Separate training.** In the first GEOFON pilot all four methods passed at each deadline against both mix and pool at both budgets. P82 averaged −4.75% overall and −21.50% on large labels with three networks. At 15 networks it averaged −5.41% and −19.06% and also passed all three against 15 ordinary mixtures. It passed only two against eqdgr at that budget.

[Schedule results](../results/progress) · [Potential fit](../results/potential) · [Width limit](../results/width) · [Deadline restriction](../results/deadline) · [Boundary audit](../results/boundaries)

## Beyond seismology

[P81](protocol-81.md) compared 28 numeric regression datasets in both directions. Each held-out prediction uses separate training and calibration observations. Two repeats are pooled for the main comparison. The primary endpoints are a reference forest median and a high-label tilted pooled forecast. The pool uses five forests including the reference. The threshold is estimated from the training 95th percentile after orienting the task. The 56 directions share observations within each dataset.

| Rule | Joint pass vs single | Both repeats vs single | vs five-forest pool | vs homogeneous bank |
|---|---:|---:|---:|---:|
| Unweighted pool | 27 | 21 | 0 | 26 |
| Midpoint | 46 | 46 | 15 | 43 |
| One cut | 46 | 42 | 23 | 39 |
| Fitted scalar | 46 | 45 | 24 | 44 |
| Scalar per orientation | 48 | 44 | 26 | 46 |
| Full integer grid | 48 | 47 | 28 | 44 |
| Isotonic on midpoint | 44 | 43 | 19 | 44 |
| Potential, no price increment or penalty | 51 | 48 | 27 | 48 |
| P79 | 50 | 47 | 28 | 46 |
| P80 | 47 | 46 | 20 | 46 |

The mean normalized differences of P79 against the single reference were −.001672 and −.018207 in units of the training range. It worsened 3,384 of 45,538 high-label decisions and created 13,245 additional threshold crossings. Its held-out priced risk, excluding the penalty, won on 20 of 28 datasets against the grid, 24 against isotonic and 25 against the unpriced fit, averaging the two directions within dataset. It won on only 13 against a single fraction and 8 against a fraction per orientation. On the alternate unweighted pair it passed 38 directions against the single reference and 10 against the pool. Combining the pool with its own tilt gave 48 and 36. The starting forecasts materially affect success. A fair methods paper should keep the simpler fractions, unweighted alternative and both banks in the main comparison.

[Primary tasks](../results/prox_numeric/primary_scores.csv) · [Unweighted pair](../results/prox_numeric/ordinary_scores.csv) · [Pool and tilt](../results/prox_numeric/tilted_scores.csv) · [Earlier benchmark](benchmark.md)
