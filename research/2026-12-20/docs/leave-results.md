# Forecast comparisons using all other observations

[Protocol](protocol-178.md) · [Statistical result](leave-out.md) · [The broader result](power-bounds.md) · [Earthquake design](protocol-179.md)

**The estimator helped at small sample sizes. The sharp constant explains a theoretical failure, not the size of the measured benefit.** On the original 28 regression datasets, the leave-one-out rule reduced squared error in rare-case comparisons by 55.0% vs direct observation and 21.3% vs the fitted distribution. Relative to the [sequential rule](restart-results.md) it was 4.7% worse at the primary sample size, improved at full calibration and required no random order or variance calculation.

## What we measured

Use 32 calibration groups, 95th percentile after orientation and the earlier five-fold, two-repeat [benchmark](benchmark.md). Each group can include repeated observations. All 56 oriented tasks count equally. MSE measures discrepancy from held-out gain differences over **all ordered pairs** including the diagonal, multiplied by one million. The gains include the high indicator without renormalizing by prevalence. Forecast passes refer to strictly lower rare-label MAE and no higher ordinary MAE against the first forest.

| Estimator | High pair MSE | Ordinary pair MSE | MAE | High MAE | Passes | Both repeats |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 12.456 | 272.20 | .04255 | .08064 | 30 | 27 |
| Integrated distribution | 7.126 | 213.66 | .04160 | .08532 | 46 | 45 |
| Fixed quarter measured | 5.718 | 208.76 | .04166 | .08247 | 45 | 43 |
| Predictable quarter budget | 5.663 | 210.27 | .04167 | .08281 | 46 | 43 |
| Sequential, P172 | 5.358 | 209.11 | .04165 | .08268 | 45 | 42 |
| **Leave one out, P177** | **5.609** | **210.92** | **.04163** | **.08328** | **46** | **44** |
| Same with ridge 2 | 5.608 | 210.96 | .04163 | .08321 | 46 | 44 |
| Same without a ridge | 8.496 | 225.44 | .04188 | .08196 | 41 | 40 |
| Use current group in weight | 5.424 | 211.88 | .04164 | .08341 | 46 | 43 |
| Supplied menu variance | 6.450 | 213.87 | .04172 | .08187 | 43 | 40 |
| Product of evidence, P175 | 6.191 | 211.82 | .04169 | .08253 | 43 | 42 |
| Constant initial P175 weight | 5.923 | 214.41 | .04186 | .08070 | 41 | 40 |

There is a material cost to removing the ridge entirely. Reducing it from 17/8 to 2 moved mean high MSE slightly **down**. The sharper ridge is necessary for the universal covariance theorem within that family. The fitted distributions here are imperfect. A claim of universal empirical superiority would contradict the comparisons.

Across 4,480 panels the mean measured shares were .148 overall and .083 for high gains. Without regularization they were .440 and .496. The P176 guard alone always used the model in these panels. The diagnostic using a group's outcome in its own weight lost the exact null guarantee. Compared to the reference action alone, high-gain MSE was 5.384 for P177, 6.946 for integration and 11.732 for observation. [Full summary](../results/leave_numeric/summary.csv) · [Weight diagnostics](../results/leave_numeric/precision.csv).

## Support and sensitivity

| Percentile | Groups | Direct | Integrated | Sequential | Leave one out | Evidence product |
|---|---:|---:|---:|---:|---:|---:|
| 95 | [32](../results/leave_numeric/tasks_95_32.csv) | 12.456 | 7.126 | 5.358 | 5.609 | 6.191 |
| 95 | [128](../results/leave_numeric/tasks_95_128.csv) | 4.267 | 6.012 | 3.312 | 3.322 | 3.044 |
| 95 | [Full](../results/leave_numeric/tasks_95_full.csv) | 2.988 | 5.842 | 2.666 | 2.528 | 2.451 |
| 99 | [32](../results/leave_numeric/tasks_99_32.csv) | 7.971 | 4.652 | 3.164 | 3.192 | 3.736 |
| 99 | [128](../results/leave_numeric/tasks_99_128.csv) | 2.365 | 4.296 | 1.905 | 1.783 | 1.609 |
| 99 | [Full](../results/leave_numeric/tasks_99_full.csv) | 1.530 | 4.257 | 1.448 | 1.291 | 1.147 |

Entries are high pair MSE × 10⁶. In the primary comparison the [delete-one-dataset ranges](../results/leave_numeric/leave.csv) of P177 minus direct and integrated were −7.10 to −5.69 and −1.64 to −.021. Against the sequential version P177 lost on every deletion, with differences +.036 to +.282. The relative ranking against the fixed measured quarter or predictable quarter budget reversed under some deletions. On the 53 orientations with some high-absent calibration samples, using only those samples gave 3.892 vs 12.313 observed, 4.083 integrated and 3.813 sequential. The P175 product rule was more competitive on larger samples.

P177 won both prediction criteria in 21 directions and lost both in two vs direct observation. Against integration the counts were 12 and six, and against the sequential procedure nine and ten. Using the model alone gave slightly lower mean ordinary loss, while direct measurements gave lower mean high loss. [Paired results](../results/leave_numeric/direct.csv). Exactly 285,600 overlapping rows matched the previous harness, including the pair discrepancies and selected forecast errors.

## Separate earthquake checks

On the [uncapped USGS time test](../results/leave_risk/uncapped/mlaapde_ledger.csv), P177, P172 and P156 issued identical forecasts over all 152,634 record–deadline pairs. Mean overall and high error fell by 1.64% and 9.83% against three mixtures, with 26 true and 148 false additional crossings. The [two](../results/leave_risk/pilot/geofon_ledger.csv) [first pilots](../results/leave_risk/pilot/chile_ledger.csv) passed all six point tests against the original reference. Only two simultaneous descriptive checks passed. This does not isolate a benefit from the weight formula.

## Reproduction

With the common inputs prepared, use

~~~sh
python -m experiments.leave_checks
python -m experiments.leave_numeric
python -m experiments.leave_audit geofon chile instance stead cwa --scale pilot --study "$STUDY"
~~~

The subsequent [25-source transfer](ctr-transfer.md) uses the same forest banks as [the first test on those sources](ctr-results.md). It is exploratory.
