# Did the curve help, or did five folds need five different constants?

[Plan](protocol-125.md) · [Method](../experiments/fold_fraction.py) · [Evaluation](../experiments/fold_ledger.py) · [Tables](../results/fold_fractions) · [California](../results/verified/fold_fractions) · [Original single-fraction test](constant-control.md)

A learned curve can beat the single fraction chosen with all the test labels, even if it always issues a constant fraction within each fold. For example, at 5 networks the fitted constant in P122 appeared to beat the single-fraction adversary in five historical cells. It never beat the corresponding five-fraction adversary. The same test weakened the case for most of the fitted curves.

## Give the adversary every benefit of test labels

Use the same two endpoint vectors $r_i,u_i$, the same rows and one deadline. On each test row let $d_i=u_i-r_i\ge0$. Write $B$ for the candidate's total upward movement on high labels. They lose exactly that much less absolute error than at r because every positive move stops at or below the high label. Let $H_k$ be the sum of $d_i$ over high labels in fold k. Choose a separate fraction $a_k$ in [0,1] per fold to minimize

$$
\sum_i |r_i+a_{k(i)}d_i-y_i|,\qquad
\text{subject to}\quad \sum_k H_ka_k\ge B.
$$

This is more favorable to the adversary than requiring the candidate's saving **in each fold separately**. Folds with no high-label opportunities can minimize ordinary error freely. At no point do we propose using these adversary fractions at a station.

Within one fold, sort the nontrivial clipped breakpoints $(y_i-r_i)/d_i$ in [0,1]. The ordinary loss starts at the reference sum. Its slope is minus the total length plus twice the sum of lengths whose breakpoints have been reached. Ties give zero-width segments. Let segment s have width $w_s$, slope $c_s$ and high-label rate $h_s=H_{k(s)}$. Take every nonpositive slope. Fill the remaining high-label saving in order of increasing $c_s/h_s$, skipping zero rates and taking at most one partial segment. Within each fold the order is feasible because the slopes increase and the denominator is fixed. This is the fractional knapsack solution of the piecewise linear problem.

For any nonnegative multiplier p, the reference loss plus

$$
p B+\sum_s w_s\min(0,c_s-p h_s)
$$

is a lower bound on the adversary's total ordinary loss. The final marginal price gives equality, with price zero when the constraint costs nothing. We directly recompute the adversary's outputs, loss and saving. The feasibility and lower-bound checks use floating point. [Tests](../tests/test_fold_fraction.py) compare 300 allocations with direct linear programs, including zero moves, ties and high-empty folds.

## Changes in apparent advantage

Each entry gives four counts in order. The first uses a common fraction and the $10^{-12}$ tolerance of P104. The next three use the five-fraction lower bound on the adversary's excess over the candidate, with cutoffs $10^{-12}$, $10^{-7}$ and .0001. The last is a scale check, not a safety or scientific threshold. Pilot results here cover the first four catalogues. The two threshold policies have different allowable segments.

| Data | Cells | P122 | P95 with locks | P95 without locks | P108 without locks |
|---|---:|---|---|---|---|
| Archive 15 | 15 | 8 / 3 / 0 / 0 | 5 / 4 / 4 / 2 | 5 / 4 / 4 / 2 | 0 / 0 / 0 / 0 |
| Archive 5 | 15 | 6 / 1 / 1 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Pilot 15 | 12 | 11 / 5 / 5 / 0 | 8 / 8 / 8 / 3 | 8 / 8 / 8 / 4 | 0 / 0 / 0 / 0 |
| Pilot 5 | 12 | 11 / 3 / 3 / 1 | 8 / 1 / 1 / 1 | 8 / 3 / 3 / 2 | 2 / 0 / 0 / 0 |
| California source 15 | 3 | 1 / 0 / 0 / 0 | 3 / 3 / 3 / 1 | 3 / 3 / 3 / 1 | 0 / 0 / 0 / 0 |

The P122 advantage at 15 networks in the four pilots peaked at .000013. The adaptive fraction in a richer rule should be justified against this stronger comparison. P95 had more such advantages at 15 and much less at five. An advantage in retrospective replay still leaves open the question of future transport.

## The same diagnostic on 28 nonseismic tasks

For [P124](retained-results.md#different-tasks), allow ten fractions per dataset, direction and incumbent, one for each repetition and test fold. The required saving is shared across all ten, with records centered on their own applicable threshold. The tolerance is applied in the original calculation for the first column and in normalized MAE units for the other three.

| Incumbent | Common | Fold, $10^{-12}$ | Fold, $10^{-7}$ | Fold, .0001 |
|---|---:|---:|---:|---:|
| Pooled (primary) | 29/56 | 5/56 | 4/56 | 0/56 |
| Homogeneous | 30/56 | 6/56 | 6/56 | 0/56 |
| Original | 29/56 | 6/56 | 5/56 | 0/56 |

Across the 1,026 seismic and 1,344 numeric comparisons in these tables, the largest absolute difference between the dual lower value and the realized optimum was below $2\times10^{-15}$ in the reported units. No numerical bracket straddled the fine decision cutoff. Every fixed or fold-constant control was matchable as expected.

These comparisons do not estimate the performance of an honest rival trained on calibration data. They tell us when a simple explanation is mathematically impossible on these observations. Conversely, losing this test can be entirely consistent with beating a fitted constant, because the oracle can see exactly which folds need more movement.
