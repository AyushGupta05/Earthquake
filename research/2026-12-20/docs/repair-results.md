# A forecast menu can be put in order much more cheaply than by sorting it

[Plan](protocol-237.md) · [Proposed sharp bound](regret-repair.md) · [Solver](../experiments/regret_repair.py) · [Checks](../experiments/regret_repair_checks.py) · [Forecast sample](reversal-results.md)

For the 843 affected pilot menus at the original catalogue cutoffs and raw costs, the minimum increase in worst relative model regret was **.37% on average**. Sorting the forecasts cost **1.54%**. Replacing each estimate by the largest estimate up to its price cost **1.16%**. The difference is meaningful for users choosing among price levels. It does not imply a change of that size in magnitude MAE.

## Algorithm and prior work

The algorithm uses a standard maximum-error isotonic regression idea. See Stout's [strict isotonic regression](https://web.eecs.umich.edu/~qstout/pap/StrictIso.pdf), [weighted sup-norm algorithms](https://web.eecs.umich.edu/~qstout/pap/LinfinityIsoReg.pdf) and [discussion of nonunique solutions](https://arxiv.org/abs/2306.00269). For weighted distances to individual unconstrained fits one can examine pairs violating the desired order and equalize the two weighted errors. Our per-price objective is the maximum of sums of piecewise-linear excess quantile risks. It can be highly asymmetric and even have zero minimum. The pairwise feasibility argument is elementary. The proposed mathematical contribution is the **sharp relative cost bound** for this family of forecast problems. [Baak et al.](https://arxiv.org/abs/2308.08522) study ordered weighted robust regret objectives.

Here is the finite algorithm used for this study.

1. Form the ten pair sums for the two worst of five. At each price find a best knot of the upper envelope. Only its two neighboring intervals can do better by convexity. On each of these find the first point where a nondecreasing line dominates all decreasing lines, clipping to an endpoint as necessary. Retain an optimal report.
2. For every inverted pair of those reports solve for a common report by bisection between them. Equate the two ratios of costs to their separate minima. At a zero minimum we use the closest feasible point in its optimal interval. The [solver](../experiments/regret_repair.py) also handles general finite maxima of nonnegative combinations.
3. At each earlier price take the smallest of its separate optimum and its common reports with later prices. Finally take the running maximum of **these lower choices**. To see why this works let R be the maximum pair factor. All lower choices belong to their own R-feasible intervals, since they are chosen from pair solutions and separate optima. For an earlier index i and a later j, the lower choice at i is no greater than the upper R-feasible endpoint at j. This follows from their common pair report for an inversion, and otherwise from the initial ordering. Thus every running maximum stays feasible. The largest pair factor is a lower bound on any ordered solution.

## Independent arithmetic

We redid every loss by direct summation, subtracted its minimum and used all affine pieces of every group to define epigraph inequalities. First one small linear program per price found the independent optima. A single joint linear program then minimized the common factor subject to all price constraints and adjacent ordering. Neither part used the solver's inferred optima. The [tests](../tests/test_regret_repair.py) also cover zero minima, multiple inversions and ties.

| Examples | Count | Largest factor | Largest factor disagreement |
|---|---:|---:|---:|
| [Random](../results/regret_repair/random.csv) | 2,048 | 1.056059 | $1.12\times10^{-14}$ |
| [Near the sharp limits](../results/regret_repair/sharp.csv) | 315 | 1.4999992 | $2.75\times10^{-10}$ |

The random trials had 3 to 7 laws with unequal multipliers, 2 to 7 schedules and either an ordered sum or a maximum over random weighted sums. Only 55 needed a factor above $1+10^{-7}$. Designed examples attained 1.1428569 for the worst two of three, 1.1999994 for three of five and 1.2307682 for four of seven. The respective proposed limits are 8/7, 6/5 and 16/13. The largest example used two price levels with the maximum of two disjoint group sums.

## Real-signal checks

The [replay](../experiments/regret_repair_audit.py) recovered the entire set of menus with at least one drop above $10^{-7}$ magnitude under P236. It reconstructed a fresh objective using cumulative slopes. Its relative discrepancy at the P236 independent solutions was under $2.28\times10^{-11}$. We used no observed labels. Each row in the release summarizes the **whole 17-price menu** for one affected input and cutoff. No signal, identifier, label or issued report is included.

The entries are **mean / maximum percentage increase**, taking the worst price first within each affected menu. Unaffected menus are excluded. Rows cover the [five pilot datasets](../results/regret_repair/pilot) or [full GEOFON](../results/regret_repair/full/geofon.csv). Alternate cutoffs use all twelve others from the half-unit grid.

| Panel | Normalization | Affected | Optimal | Sort | Running maximum |
|---|---|---:|---:|---:|---:|
| Pilot, original | Raw | 843 | .370 / 3.32 | 1.539 / 25.20 | 1.162 / 14.66 |
| Pilot, original | By weight | 1,062 | .361 / 4.74 | 1.346 / 14.99 | 1.115 / 14.99 |
| Pilot, alternate | Raw | 9,470 | .408 / 7.78 | 1.644 / 39.02 | 1.402 / 39.02 |
| Pilot, alternate | By weight | 9,790 | .324 / 5.18 | 1.230 / 21.48 | 1.015 / 21.48 |
| Full GEOFON, original | Raw | 114 | .305 / 2.74 | 1.142 / 8.08 | .943 / 12.06 |
| Full GEOFON, original | By weight | 135 | .252 / 1.25 | .851 / 6.65 | .713 / 6.65 |
| Full GEOFON, alternate | Raw | 962 | .233 / 2.74 | .907 / 12.90 | .771 / 16.22 |
| Full GEOFON, alternate | By weight | 635 | .140 / 1.35 | .526 / 6.44 | .438 / 7.51 |

For example, the largest optimal increase at a primary pilot cutoff came from an INSTANCE five-second input with a .0391 drop. The ordered solution moved by at most .0323 magnitude and cost 4.74% at its worst price. Sorting cost 12.11% on this input. The largest movement alone need not identify the most expensive decision to repair.

~~~sh
python -m experiments.regret_repair_checks --trials 2048
# After the P236 sample and predictions have been computed
python -m experiments.regret_repair_audit geofon chile instance stead cwa --scale pilot
python -m experiments.regret_repair_audit geofon --scale full
~~~
