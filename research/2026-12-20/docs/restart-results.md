# Does the tighter variance bound improve estimation?

**At 32 groups, much of the improvement survived a simpler variance calculation.** In the [28-task experiment](protocol-173.md) the new rule reduced squared error in estimating rare-case differences by **57.0%** against direct observation and **24.8%** against integrating the full model distribution. The more elementary bound based on a label's chance of exceeding the cutoff actually edged out the new calculation. The intervention that pauses large corrections never triggered in this main comparison.

## Comparing the same rules

For each panel of candidate forecasts, compare the difference in absolute error of every ordered pair on calibration with the corresponding difference in a separate evaluation fold. Multiply each error by the indicator of reaching the training 95th percentile, leaving all observations in the average. Both directions, two repeats and five folds use the [same splits and fits](benchmark.md) as the other proposals. The [menu calculation](menu-geometry.md) bounds variance from knowledge of expected gains. The [smooth update](protocol-172.md) gives more weight to measured residuals when observations keep moving away from the supplied model, in units of that variance. We used 16 random orders. This analysis is exploratory.

| Estimate | High pair MSE × 10⁶ | Ordinary pair MSE × 10⁶ | Overall MAE | High MAE | Joint passes / 56 | Both repeats |
|---|---:|---:|---:|---:|---:|---:|
| Reference | — | — | .04323 | .09707 | — | — |
| Observed | 12.456 | 272.20 | .04255 | .08064 | 30 | 27 |
| Integrated | 7.126 | 213.66 | .04160 | .08532 | 46 | 45 |
| Residual transfer | 8.609 | 259.22 | .04192 | .08318 | 43 | 42 |
| Predictable, quarter budget | 5.663 | 210.27 | .04167 | .08281 | 46 | 43 |
| Fixed quarter measured | 5.718 | 208.76 | .04166 | .08247 | 45 | 43 |
| Smooth, whole-group envelope | 5.998 | 209.03 | .04163 | .08313 | 45 | 42 |
| Smooth, recording and cutoff | **5.336** | 209.03 | .04163 | .08331 | 45 | 42 |
| **Smooth, menu bound** | **5.358** | **209.11** | **.04165** | **.08268** | **45** | **42** |
| Smooth, exact histogram | 5.359 | 209.21 | .04166 | .08251 | 46 | 42 |
| Smooth, menu bound and first order only | 5.426 | 209.49 | .04167 | .08275 | 44 | 42 |

The corresponding high error of comparisons to the **reference alone** was 5.147 for the menu estimate, 5.122 for the recording bound, 6.946 for integration and 11.732 for observation, in the same units. Across the 4,480 main calibration panels the mean high variance bounds were .51833 at the group level, .01805 using recording envelopes and high probabilities, .01571 with the menu and .01565 under the exact histogram. Sharpening the last part of the bound did very little for this measurement.

The average shares of actual measurement were .215 overall and .187 on high gains. The smooth rule and its variant without a guard produced identical results here. The hard fixed and adaptive rules selected the integrated forecast. A simpler hard switch at the square root of cumulative measured energy skipped corrections 54.7% of the time for high comparisons, with high MSE 8.020. [Variance diagnostics](../results/restart_numeric/precision.csv) · [Full table](../results/restart_numeric/summary.csv).

## How much does the finding depend on one dataset?

[Deleting one task at a time](../results/restart_numeric/leave.csv), the change in high pair estimation MSE against observation stayed between −7.36 and −5.91 and against integration between −1.90 and −.056, in millionths. The advantage against the whole-group calculation and the earlier predictable quarter budget each reversed under at least one deletion. The simpler recording calculation remained ahead on every deletion. The two methods split the 56 directions equally in the direct estimation comparison.

| Training cutoff | Groups | Observed | Integrated | Predictable quarter | Recording bound | Menu bound |
|---|---:|---:|---:|---:|---:|---:|
| 95% | [32](../results/restart_numeric/tasks_95_32.csv) | 12.456 | 7.126 | 5.663 | 5.336 | 5.358 |
| 95% | [128](../results/restart_numeric/tasks_95_128.csv) | 4.267 | 6.012 | 3.238 | 3.326 | 3.312 |
| 95% | [Full](../results/restart_numeric/tasks_95_full.csv) | 2.988 | 5.842 | 2.546 | 2.684 | 2.666 |
| 99% | [32](../results/restart_numeric/tasks_99_32.csv) | 7.971 | 4.652 | 3.330 | 3.156 | 3.164 |
| 99% | [128](../results/restart_numeric/tasks_99_128.csv) | 2.365 | 4.296 | 1.754 | 1.908 | 1.905 |
| 99% | [Full](../results/restart_numeric/tasks_99_full.csv) | 1.530 | 4.257 | 1.257 | 1.452 | 1.448 |

Entries give high pair MSE × 10⁶. On the subset with no high calibration labels at 32 groups and 95%, the menu rule achieved 3.813, recording bound 3.812, predictable quarter 3.813, integration 4.083 and observation 12.313, on 53 available directions. The menu selector met the joint criterion against the original reference on 40, compared with 44 for integration.

## Which predictions were more useful?

On the main comparison the menu rule lowered high errors while keeping ordinary errors no higher in 22 directions against direct observation and lost both measures in zero. Yet the mean high error was higher. Against integration there were 11 wins and 11 losses, and against the recording bound eight wins and three losses. The fixed quarter step had lower means on both errors. [Direct comparisons](../results/restart_numeric/direct.csv).

The result supports estimating calibration gains with a moderate amount of shrinkage. It supplies little evidence for the incremental value of the sharp menu bound, and no evidence that a guard that never fires improves a prediction. In particular the covariance result in [the derivation](restart.md) cannot justify the downstream decision by itself.

Reproduce with the saved benchmark inputs and the commands below. The 247,520 overlapping rows were checked against the earlier evaluation code.

~~~sh
python -m experiments.restart_core
python -m experiments.restart_numeric
~~~
## Earthquake estimates with 15 networks

Against three ordinary mixture networks, P172 passed both point comparisons at all **15/15** smaller retraining tests, with every pass retained under equal-event weighting and after deleting each sequence individually. Nine passed the simultaneous descriptive check and 12 the worst-error band comparison. It also won all 15 point comparisons with each of the equal heterogeneous probability pool and 15 ordinary mixtures.

| Smaller training run | Overall MAE change | High MAE change | Simultaneous passes |
|---|---:|---:|---:|
| [GEOFON](../results/restart_risk/pilot/geofon_ledger.csv) | −2.99% | −23.40% | 1/3 |
| [Chile](../results/restart_risk/pilot/chile_ledger.csv) | −3.62% | −64.68% | 2/3 |
| [INSTANCE](../results/restart_risk/pilot/instance_ledger.csv) | −4.54% | −42.77% | 3/3 |
| [STEAD](../results/restart_risk/pilot/stead_ledger.csv) | −7.55% | −49.42% | 3/3 |
| [CWA](../results/restart_risk/pilot/cwa_ledger.csv) | −2.88% | −10.18% | 0/3 |
| Equal weight for each of the 15 tests | −4.32% | −38.09% | 9/15 |
| Pooled records | −4.36% | −12.53% | — |

Among the 260,583 high record–deadline combinations, 64,403 had greater absolute error. There were 33,434 new true cutoff crossings and 43,634 new false ones. In a direct comparison with [P153](predictable-results.md), P172 had **no joint wins**, five joint losses and ten tradeoffs. Against integration alone it had three wins, zero losses and twelve tradeoffs. Removing the hard guard left the same observed overall and high errors in every cell. These data support the larger forecast procedure, with little evidence that the restart mechanism helped.

The [chronological Japanese comparison](../results/restart_risk/time/knet_ledger.csv) gave −21.35% overall and −29.48% high, and [rotating the roles](../results/restart_risk/rotate/knet_ledger.csv) gave −12.72% and −25.36%. The [USGS capped comparison](../results/restart_risk/primary/mlaapde_ledger.csv) gave −2.98% and −7.11%, and the [uncapped fit](../results/restart_risk/uncapped/mlaapde_ledger.csv) gave −1.64% and −9.83%. [Full GEOFON](../results/restart_risk/full/geofon_ledger.csv) gave −2.66% and −22.02% with no simultaneous passes. [Corrected California](../results/verified/restart_risk/archive/ceed_local_ledger.csv) gave −3.36% and −49.78% with 44 high record–deadline harms and 797 new false vs 373 true crossings. All six additional evaluations passed the three point tests against the original baseline. These evaluations share design choices and are not independent replications.

Run the [P174 study](protocol-174.md) with the same inputs as P155.

~~~sh
python -m experiments.restart_audit geofon chile instance stead cwa --scale pilot --study "$STUDY"
~~~

## Historical controls

In the [five historical catalogues](../results/restart_risk/archive), P172 met both point targets in 15/15 comparisons against the three-mixture reference. The equal-cell average reductions were 2.53% overall and 28.73% high. Pooling recordings gave 1.74% and 8.79%. All 15 retained the direction under equal-event weighting and single-sequence deletion. 11/15 passed the simultaneous descriptive check, 12/15 passed the residual-band check and 83,518 high record-by-deadline errors increased. Only 6/15 comparisons passed against equal pooling. There was no joint win against P153, and one joint loss. The remaining comparisons traded one measure for the other.
