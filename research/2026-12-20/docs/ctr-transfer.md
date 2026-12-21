# What transferred to another 25 regression datasets?

**Both tests of superiority failed.** At 32 calibration groups, leaving out the observation being weighted reduced error in estimating high-label differences by **51.0%** against using labels directly and **10.2%** against using the fitted distribution alone. A fixed quarter weight on the measured gains beat this estimator by 0.514 in the units below. The advantage reversed at 128 groups and with the full calibration panel.

The [transfer plan](https://github.com/AyushGupta05/Earthquake/blob/062825f89cf93448bb65d9a1d9e4323a66f7511b/research/2026-12-20/docs/protocol-180.md) preceded this run. The [first experiment](ctr-results.md) on these same inputs was already known. This is an exploratory comparison with the [original 28 tasks](leave-results.md). The new controls do not change the earlier negative result.

## Rare-label comparisons at the 95th percentile

Each number is an average over 25 [OpenML sources](../results/ctr_sources.csv) in two directions. Both tails are tested by reversing the label. We keep all 50 directions including those with some calibration panels containing no high labels. Each label contributes its high indicator times the difference between two absolute losses. The gain has all observations in its denominator. We measure the discrepancy of estimated and held-out gains on ordered pairs, including the diagonal. Tables use mean squared discrepancy times a million. Noise in the test estimates contributes to the scores.

The last three columns concern the **chosen forecasts**. A pass requires both a strict reduction in high-label MAE and no increase in overall MAE compared with the first forest. Errors are on the training transformation's scale. The same frozen forecasts, panel draws, splits, weights and aggregation were used in each comparison. Checks for both repeats and both types of score agreed with the earlier implementation on their shared rows.

| Estimate at 32 groups | High pair MSE | Overall pair MSE | Overall MAE | High MAE | Passes / 50 |
|---|---:|---:|---:|---:|---:|
| Reference forecast | — | — | .048459 | .097894 | — |
| Measured | 20.496 | 249.18 | .047897 | .082656 | 26 |
| Integrated | 11.175 | 167.30 | .046541 | .086176 | 39 |
| Fixed half measured | 10.521 | 173.54 | .047087 | .082596 | 32 |
| Fixed quarter measured | 9.519 | 161.75 | .046745 | .084180 | 38 |
| Fixed inverse square root | 9.729 | 161.58 | .046649 | .084836 | 38 |
| Predictable quarter budget | 10.078 | 163.75 | .046725 | .084127 | 37 |
| Sequential, P172 | 9.784 | 162.21 | .046708 | .084269 | 37 |
| Sequential, record variances | 9.751 | 162.36 | .046667 | .084604 | 37 |
| Sequential, group envelope | 10.338 | 162.36 | .046672 | .084354 | 38 |
| Leave out, menu variance | 11.904 | 168.03 | .046773 | .083548 | 35 |
| Powered evidence products | 11.484 | 162.88 | .046781 | .084424 | 36 |
| **Leave out, P177** | **10.034** | **163.45** | **.046636** | **.084362** | **38** |
| Same with ridge 2 | 10.027 | 163.54 | .046638 | .084326 | 38 |
| Without ridge | 12.772 | 179.48 | .046954 | .083865 | 35 |
| Current group affects own weight | 9.646 | 164.06 | .046649 | .084354 | 38 |

P177 won the mean estimation comparison against seven of eleven controls. On removing any one dataset its advantage survived against only four, measured gains, integration, the menu estimate and the evidence product. The fixed quarter advantage ranged from .098 to .615. Equal weighting of 20 families gave 8.514 for P177 vs 8.156 for the fixed quarter. Removing Moneyball, SARCOS and video transcoding gave 11.327 vs 10.744. [All means](../results/ctr_transfer/means_95_32.csv) · [Dataset omissions](../results/ctr_transfer/deletions.csv).

On forecast errors, P177 reduced both means against just three controls, the inverse square root, sequential with record variances, and evidence product. Compared directly with measured gains, it won both errors on 26 directions and lost both on one, yet mean high MAE increased by .001706. Compared with a fixed quarter, those counts were 15 and four, with mean high MAE up .000182. Against the first forest it passed on both repeats for 37 directions. [All contrasts](../results/ctr_transfer/direct_95_32.csv) · [High labels](../results/ctr_transfer/tasks_95_32_high.csv) · [Low labels](../results/ctr_transfer/tasks_95_32_low.csv).

## The ranking changes with support

| Training percentile | Groups | Measured | Integrated | Fixed quarter | Sequential | Leave out | Product | Leave out passes / 50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 95 | [32](../results/ctr_transfer/means_95_32.csv) | 20.496 | 11.175 | 9.519 | 9.784 | 10.034 | 11.484 | 38 |
| 95 | [128](../results/ctr_transfer/means_95_128.csv) | 6.776 | 9.544 | 6.842 | 5.804 | 5.895 | 5.474 | 40 |
| 95 | [Full](../results/ctr_transfer/means_95_full.csv) | 3.978 | 9.192 | 6.410 | 4.265 | 3.922 | 3.745 | 41 |
| 99 | [32](../results/ctr_transfer/means_99_32.csv) | 11.067 | 7.311 | 5.841 | 6.103 | 6.207 | 6.121 | 34 |
| 99 | [128](../results/ctr_transfer/means_99_128.csv) | 3.877 | 6.669 | 4.552 | 3.525 | 3.505 | 2.889 | 40 |
| 99 | [Full](../results/ctr_transfer/means_99_full.csv) | 2.504 | 6.459 | 4.333 | 2.343 | 2.058 | 1.980 | 40 |

The [product rule](evidence-products.md) is the best of these six estimates at full budget, consistent with the pattern on the first 28 tasks. At 32 groups its performance is much less attractive. The benefit of the sharp ridge over the slightly smaller one is also absent at both percentiles. A worst-case bound and average behavior need separate tests.

Of the 50 directions at 95% and 32 groups, 44 have panels lacking any high calibration label. Using just these panels, P177 gave 5.515 and 35 joint passes, vs errors of 17.877 for direct measurement, 5.691 for integration and 6.020 for fixed quarter. By full budget none remain at 95%. At 99% with the full sample, nine directions have panels of this kind. On those panels, [Moneyball high](../results/ctr_transfer/tasks_99_full_high.csv) and [cars low](../results/ctr_transfer/tasks_99_full_low.csv) each lacked high test labels and are excluded from the corresponding forecast comparison. Five of the other seven passed. P177 gave 5.338 on pair error vs 3.701 for integration across the nine. The composition of this subset varies with budget. Solar flares has fewer than 128 available groups and uses them all at that budget.

## Reproduction

Start with the [same forests and initial comparisons](ctr-results.md), then run

~~~sh
python -m experiments.ctr_transfer sequential
python -m experiments.ctr_transfer without
python -m experiments.ctr_transfer report
~~~

These experiments use a custom task on the source tables. They do not evaluate a leaderboard submission.
