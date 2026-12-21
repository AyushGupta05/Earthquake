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
