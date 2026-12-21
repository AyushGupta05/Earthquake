# Simulating the uncertain part of a forecast comparison

[Method and theory](excess.md) · [Stratification](stratified-quantiles.md) · [28 datasets](protocol-165.md) · [Earthquakes](protocol-166.md)

The statistical problem matters because many calibration samples contain few or no high labels. The procedure compares observed gains with the gains expected from the forecast distribution. On each draw it selects a recording from each group with probability proportional to its weight. When groups repeat, it averages over four such selections. It integrates the expected gains of these selected recordings. It then simulates the same comparisons and uses the simulated corrections to estimate and remove the bias of a nonlinear shrinkage step when the model is right. The performance of that step can be quite different when the model is wrong.

## The primary comparison succeeded on the familiar regression tasks

For the [main setting](../results/excess_numeric/summary.csv), with 32 calibration groups and the 95th training percentile, the high pair MSE fell by **48.5%** vs the observed comparison for the same recordings. This is a reduction in squared error when estimating differences on high labels. It includes zeros at lower labels. High MAE instead measures the error of the *chosen point* among high test labels. Both MAEs use training-range units. Pair MSE is in millionths of squared training-range units. The two directions on each of the 28 problems receive equal weight.

| Estimator | Pair MSE | High pair MSE | MAE | High MAE | Joint passes / 56 | Both repeats |
|---|---:|---:|---:|---:|---:|---:|
| Observed on representatives | 272.26 | 12.458 | .04255 | .08066 | 30 | 27 |
| Integrated on representatives | 213.66 | 7.126 | .04160 | .08532 | 46 | 45 |
| P145 | 259.22 | 8.609 | .04192 | .08318 | 43 | 42 |
| P164 with 64 simulations | 223.78 | **6.422** | .04175 | .08481 | 44 | 41 |
| No simulation correction | 222.92 | 6.859 | .04172 | .08418 | 43 | 41 |
| Simulate the remainder, 64 | 223.37 | 6.399 | .04172 | .08432 | 44 | 41 |
| Simulate the remainder, one | 247.54 | 10.595 | .04188 | .08485 | 42 | 39 |
| Radial clipping | 215.80 | 5.628 | .04171 | .08526 | 45 | 44 |
| Stratify and limit by observed energy | 214.75 | 5.512 | .04165 | .08479 | 45 | 44 |

A joint pass means lower high MAE with no higher overall MAE against the first forest. In [earlier runs](../results/edge_numeric/summary.csv), high pair MSE was 6.543 for P153, 5.663 at the P153 quarter budget and 7.685 for P156. [P159](../results/assignment_numeric/summary.csv) gave 12.474. P164 was not the best of these choices. The last row is an exploratory control using the empirical limit from the stratification study.

**The apparent advantage does not consistently transfer to decisions.** Against the same observed representatives, P164 lowered high pair MSE in 51 of 56 directions and won both actual forecast criteria in 17, losing both in one. Against omission of simulation correction it also lowered pair MSE in 51 directions, but won both actual errors in just seven and lost both in 31. Against direct integration on all records it won both in four and lost both in 20. It changed some test predictions in 89.2% of comparisons with that method. See the [paired counts](../results/excess_numeric/direct.csv).

The mean high pair MSE advantage over observation persisted under every [single dataset deletion](../results/excess_numeric/leave.csv). Differences ranged from −6.259 to −5.178. The mean advantage of −.704 over full integration reversed to **+.641 after omitting quake**. This is the small tabular regression task, separate from the waveform catalogues.

### Stress tests

| Percentile | Groups | Observed | Integrated | P164 | No simulation correction | Stratify and limit |
|---:|---|---:|---:|---:|---:|---:|
| 95 | 128 | 4.270 | 6.012 | 3.404 | 3.545 | 3.264 |
| 95 | Full | 2.990 | 5.842 | 2.648 | 2.732 | 2.626 |
| 99 | 32 | 7.982 | 4.652 | 4.680 | 5.070 | 3.775 |
| 99 | 128 | 2.380 | 4.296 | 1.777 | 1.849 | 1.744 |
| 99 | Full | 1.522 | 4.257 | 1.396 | 1.416 | 1.365 |

Entries are high pair MSE. For the 707 of 4,480 primary calibration panels with zero high observations, P164 achieved 4.182 and 43 joint passes in 53 represented directions. Observation gave 12.313 and 17 passes. The integrated model gave 4.083 and 44 passes. Predictions on these panels use assumptions from the training data.

The [diagnostics](../results/excess_numeric/precision.csv) also isolate numerical integration accuracy. With the observed panel included in the average, the mean squared centered distance of the average to the supplied analytic high gain was .000269 with ordinary simulations and .0000197 with stratification. This tests agreement with the supplied model. The conservative one-simulation control always kept the full model correction in the primary setting and reproduced its error.

All 171,360 shared rows of P145 and its controls matched the saved comparison. Each of the 19,040 representative measurements agreed with the corresponding P150 and P159 controls to $2\times10^{-11}$ in all shared outcome columns. The largest discrepancy, about $1.04\times10^{-11}$, was one ordinary loss on concrete against P159. Two high losses there differed by at most $1.27\times10^{-12}$. The [independent checks](excess-checks.md) examine model variance and simulation bias.

## What changes on earthquakes?

[P164 in Chile](../results/excess_risk/pilot/chile_ledger.csv) failed the original target. At one second it lowered M6+ MAE by 33.43% but raised overall MAE by **1.05%**. It passed at three and five seconds and at all three deadlines in [GEOFON](../results/excess_risk/pilot/geofon_ledger.csv). These five point improvements cleared neither the full set of simultaneous limits nor the requirement to beat P145 on both criteria in those cells.

The [Taiwan pilot](../results/excess_risk/pilot/cwa_ledger.csv) also failed at one second. Overall MAE increased by .011868 or 2.32% while M5+ MAE fell by 13.52%. The completed pilot passed **13/15** against the reference, 11/15 against the equal pool and 0/15 against P145. Across the 15 comparisons overall and high MAE fell by 3.17% and 36.71%, or 3.29% and 16.41% pooling recordings. The proposed rule added 44,984 correct and 90,785 false upward crossings over all three deadlines. Five cells passed the simultaneous descriptive check. [Full GEOFON](../results/excess_risk/full/geofon_ledger.csv) missed at three seconds, raising ordinary MAE by .009208. Keeping every recording, doubling the variance in the correction or using the stratified check each produced 15 pilot passes. These are controls. The main test failed.

The [matched comparison](../results/excess_risk/pilot/chile_other.csv) points to a practical issue with random representatives. Integrating the corrected model on representatives alone raised overall error by 9.98% in Chile at one second. Keeping every station measurement lowered it by .94%, while reducing high-label error by 49.78%. Discarding station measurements can matter more than the bias correction. The [next rule](restart.md) keeps every recording and updates only between groups.

After [setup](benchmark.md) run `python -m experiments.excess_numeric` and `python -m experiments.excess_audit geofon chile instance stead cwa --scale pilot --study "$STUDY"`. The [summary files](../results/excess_numeric) leave out large per-draw logs that these commands regenerate.
