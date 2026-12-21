# Do separate estimates for every pair help?

[Method](paired-oracle.md) · [Controlled examples](paired-checks.md) · [Regression design](protocol-157.md) · [Earthquake design](protocol-158.md)

**Not enough to prefer this rule.** Allowing stations sharing an outcome to give conflicting forecasts relaxes the statistical hypothesis. Against direct observation the practical version improves the high-gain estimates in small samples. A simple scalar estimate was slightly better on that measure. [P153](predictable-results.md) and its lower-budget variants did substantially better still.

## Regression

For each set of fixed candidates, compare the estimated and measured differences in gains for **every ordered pair**, including identical forecasts. Average the squared differences. Equivalently take twice the population variance across candidates of each candidate's error in the estimated gain. This removes a shared offset. This is a different quantity from the squared difference for gains against a single reference. The high endpoint measures gain times the high indicator, including zeros.

The table uses the [28 regression tasks](benchmark.md) in both directions. All rows have a nominal budget of 32 groups and the training 95th percentile as the high cutoff. MSE is multiplied by one million. The last two columns count directions beating the first forest in high MAE without increasing overall MAE on average, then meeting this in both repeats.

| Estimator | Pair MSE | High pair MSE | MAE | High MAE | Joint / 56 | Both |
|---|---:|---:|---:|---:|---:|---:|
| Measured | 272.20 | 12.456 | .04255 | .08064 | 30 | 27 |
| Integrated | 213.66 | 7.126 | .04160 | .08532 | 46 | 45 |
| P145 | 259.22 | 8.609 | .04192 | .08318 | 43 | 42 |
| P150 | 261.30 | 7.795 | .04186 | .08238 | 43 | 40 |
| P153 | 212.38 | 6.543 | .04162 | .08492 | 47 | 46 |
| P153, budget 1/4 | 210.27 | 5.663 | .04167 | .08281 | 46 | 43 |
| **P156** | 212.91 | 7.685 | .04160 | .08542 | 46 | 44 |
| P156, single coefficient | 213.14 | 7.637 | .04160 | .08555 | 47 | 45 |
| P156, gains vs reference | 213.08 | 7.780 | .04161 | .08563 | 46 | 44 |
| P156, centered | 212.85 | 7.426 | .04159 | .08521 | 47 | 46 |

The [full summary](../results/edge_numeric/summary.csv) retains other estimators. Matched rows for the 533,120 earlier P154 records were checked against their saved values. In the main comparison P156 reduced high pair MSE 38.3% vs observed and 10.7% vs P145. Its advantage over each survived omitting any one dataset. So did its **deficit** to P153, the scalar version and the integrated forecast. [Leave-one-out means](../results/edge_numeric/leave.csv) are sensitivity checks over a familiar suite.

P156 beat the observed rule on the high estimate in 50 directions and lost in six. It won both prediction criteria against it in 21 and lost both in two. Against P153 it won both in four and lost both in 25. The pair and scalar versions gave forecasts differing by more than 10⁻⁹ on at least one evaluation record in about 68% of comparisons. When there were no high calibration cases, P156, P153 and the integrated estimate all passed in 44 of 53 represented directions. [Head-to-head results](../results/edge_numeric/direct.csv) include all controls.

### Failure as more measurements become available

| High cutoff | Groups | Measured | Integrated | P145 | P153 | P153, budget 1/4 | P156 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 95 | 128 | 4.267 | 6.012 | 3.807 | 4.516 | 3.238 | 5.426 |
| 95 | Full | 2.988 | 5.842 | 2.749 | 3.078 | 2.546 | 5.303 |
| 99 | 32 | 7.971 | 4.652 | 4.681 | 4.106 | 3.330 | 5.283 |
| 99 | 128 | 2.365 | 4.296 | 1.918 | 2.818 | 1.754 | 4.013 |
| 99 | Full | 1.530 | 4.257 | 1.346 | 1.527 | 1.257 | 3.933 |

The entries are high pair MSE in the same units. The [rejection counts](../results/edge_numeric/precision.csv) explain why a theoretical protection need not help at a practical budget. No proposed P156 correction was rejected at 32 or 128 groups. With full calibration only about .003% of high corrections were rejected at either cutoff. The corresponding ordinary rates were 4.80% and 3.37%. At 32 groups and the 95th percentile the coefficient on the integrated correction averaged .657 high and .964 overall. Deleting the stop altogether made no difference there. The theoretical price of misspecification remains an important practical limitation.

Reproduce with `python -m experiments.edge_numeric` and `python -m experiments.edge_audit geofon chile instance stead cwa --scale pilot --study "$STUDY"` using the [common setup](benchmark.md).
