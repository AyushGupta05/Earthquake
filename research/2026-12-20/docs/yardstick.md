# Can supervised calibration explain the improvement?

[Design](protocol-133.md) · [Implementation](../experiments/yardstick.py) · [Independent pilot](../results/yardstick/pilot) · [Historical replay](../results/yardstick/archive) · [California](../results/verified/yardstick/archive) · [Japan](../results/yardstick/time)

**A strong supervised competitor came close to solving the whole task on its own.** This substantially narrows the claim for the more elaborate rules. For each decision block we gave basic calibrators the same 15 predictions and prefix features, the same calibration rows, the same weights and the same sequence exclusions. We fit the selection step on predictions from held-out calibration blocks. We then re-fit the chosen rules on that calibration panel and scored the resulting forecasts on a separate set. Historical network training can include the calibration events. In the retrained pilot and Japanese time split, all three roles were distinct.

## Comparison

The 22 candidates include individual network groups, the heterogeneous pool, a simple average, tilted medians, isotonic regression, a single adjusted probability level and residual trees at several weights. One group of trees imitates the idea of reserving residual targets for the large observations and setting the rest to zero. This is our own comparison inspired by [TailMender](https://doi.org/10.1016/j.asoc.2026.116733), with different predictors, splits, targets and model selection. Its result does not estimate that paper's performance.

P133 uses the reference mixture as the origin when measuring improvement on calibration blocks. P133_pool uses the equal pool for that purpose. P133_zero compares the zero-target variants with the equal pool. For all three, the **reported** changes still use the same three-copy mixture baseline. Selection uses the predefined product of gains in ordinary and high-label absolute error. The full heterogeneous bank is available to all three selectors. For a given input an individual selected constituent could cost less.

Each number under overall and high is the mean percentage change across the indicated comparisons. Lower is better. A point pass requires nonincreasing all-record MAE and strictly lower high MAE in one cell. Wins and losses against P58 use these same criteria, so a tradeoff is in neither column. Event and deletion columns count point passes with equal event weights and after deletion of any one sequence, respectively. These are empirical sensitivity checks.

| Panel | Selection | Pass vs mix | Overall | High | Wins vs P58 | Losses | Event | Deletion |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Historical, strict | P133 | 15/15 | −3.01% | −27.81% | 3 | 2 | 15 | 15 |
| Historical, strict | P133_pool | 14/15 | −3.16% | −19.32% | 3 | 9 | 14 | 13 |
| Historical, strict | P133_zero | 11/15 | −2.05% | −12.36% | 0 | 15 | 10 | 11 |
| Retrained pilots | P133 | 14/15 | −4.64% | −33.69% | 6 | 1 | 14 | 14 |
| Retrained pilots | P133_pool | 15/15 | −4.79% | −35.02% | 6 | 1 | 14 | 14 |
| Retrained pilots | P133_zero | 11/15 | −0.98% | −23.36% | 0 | 14 | 8 | 8 |
| California, repaired source | P133 | 3/3 | −3.74% | −45.35% | 2 | 0 | 3 | 3 |
| California, repaired source | P133_pool | 3/3 | −3.77% | −44.21% | 1 | 0 | 3 | 3 |
| California, repaired source | P133_zero | 3/3 | −2.48% | −30.76% | 0 | 3 | 3 | 3 |
| Japan, chronological | P133 | 3/3 | −26.31% | −37.64% | 3 | 0 | 3 | 3 |
| Japan, chronological | P133_pool | 3/3 | −26.67% | −35.98% | 3 | 0 | 3 | 3 |
| Japan, chronological | P133_zero | 3/3 | −9.28% | −25.22% | 1 | 0 | 3 | 3 |

* The [Chile 1 s pilot](../results/yardstick/pilot/chile_direct.csv) is the single P133 pilot miss. Overall MAE rose by 0.002145 while high MAE fell by 0.645313. Moving to the pool reference fixed that cell, yet [historical Taiwan at 1 s](../results/yardstick/archive/cwa_direct.csv) then lost 0.005636 on high MAE. Switching selector after viewing the errors would invalidate this comparison.
* In the pilots, the two unrestricted selection procedures each beat P58 on both point criteria at all three STEAD and all three CWA deadlines. In the historical replay they beat it at all three GEOFON deadlines. Calibration panels therefore matter. A good score against the free mixture alone provides weak evidence about the need for a particular mechanism.
* With hindsight, at least one of the **individual** 22 alternatives beat P58 in 3/15 historical and 9/15 pilot comparisons. In Japan this was true of 5, 6 and 13 alternatives at the respective deadlines. This hindsight count is distinct from the result of learning the selection.
* The historical success of P133 and the pilot success of P133_pool were achieved with two different fixed selectors. P58 and P66 kept the same definition across both stages and each passed 30/30 point comparisons, followed by [a failure in Japan](japan.md). The zero-target controls are a weaker explanation. The remaining research question is whether a single, prospectively chosen decision rule can beat the strong supervised alternatives under a change of population.

The files ending in **direct** contain all 25 procedures against the reference and P58. The other tables include their controls, chosen coefficients, event and sequence comparisons, threshold crossings and bootstrap estimates. Absolute levels, support and failures should accompany any headline averages.
## Separate full-size GEOFON run

All three selectors [passed 3/3 against mix](../results/yardstick/full/geofon_ledger.csv). The average overall / M7+ changes were −1.50% / −23.72% for P133, −1.52% / −24.24% for P133_pool and −1.08% / −11.93% for P133_zero. Compare these to [P66](full-geofon.md) at −5.01% / −19.04%. The first two give a larger high-label reduction at the cost of smaller overall gains, averaged over the three deadlines. Preserve both axes in any comparison.
