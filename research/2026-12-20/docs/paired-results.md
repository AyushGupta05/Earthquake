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
## All five smaller retraining studies

For the [P158 pilots](../results/edge_risk/pilot), P156 met both point goals in **15/15** comparisons. All 15 also passed against the equal pool, fifteen ordinary mixture fits, the ordinary control and the distance-supervised equivariant estimator. The table gives percentage changes vs three mixtures.

| Time | Mean overall | Mean high | Pooled overall | Pooled high |
|---|---:|---:|---:|---:|
| 1 second | −3.19 | −29.14 | −2.93 | −10.59 |
| 3 seconds | −4.81 | −38.21 | −4.31 | −12.75 |
| 5 seconds | −6.01 | −40.91 | −5.40 | −13.63 |
| All | **−4.67** | **−36.09** | **−4.15** | **−12.17** |

Equal-event weighting and a deletion of any single sequence each preserved the two gains in all 15. The simultaneous upper limits passed for 12. The failures were Chile at one second and Taiwan at one and three. The separate worst-residual check failed in INSTANCE at three and five seconds. Across recordings and deadlines, 195,883 high errors improved, 64,700 worsened, 32,621 new true crossings and 41,546 new false crossings were recorded. Observations within an event and across deadlines can repeat.

**The largest contribution came from the supplied distribution.** Integrating the corrected histogram directly passed all 15 with reductions of 4.69% overall and 36.31% high. P156 changed a selected pair or its interpolation weight in 42 of the 75 fold-and-deadline fits relative to that control. It won both objectives against it in zero of 15 comparisons and lost both in five. A change to the uncorrected histogram was much more damaging. With the same estimator that version passed only nine vs the original mixtures. P156 using the corrected histogram beat it on both objectives in every case.

Relative to learning a single coefficient, P156 changed 36 of 75 choices but won both metrics once and lost both once. Relative to the reference-based version, it changed 37 and had one win and two losses. The guard rejected no updates and switching it off left the results identical. These comparisons use the **paired difference** columns, since independently printed MAE columns can differ in the last decimal even at equality.

Across the 75 outer folds, mean high pair MSE in millionths of squared magnitude was 15.60 for P156, 15.69 for the scalar control, 15.70 for reference-relative learning, 14.94 for fixed half, 18.45 for the corrected distribution, 17.54 for P145 and 14.45 for direct observation. Corresponding ordinary pair MSEs for P156, the distribution and observation were 1,969, 1,832 and 2,531. More accurate comparison of high gains does not by itself select a better predictor.
## Additional comparisons

With the [historical networks](../results/edge_risk/archive) P156 passed all 15 point comparisons against the three-copy mixture, 15 with equal event weights, 15 after single-sequence deletion and 11 simultaneous descriptive checks. Equal weights over comparisons gave 2.54% less overall and 28.50% less high error. Pooling records gave 1.75% and 8.83%. All three worst-error checks failed in Italy. Only seven of the 15 comparisons passed directly against equal pooling. The historical calibration overlap limits these comparisons. Across deadlines 83,279 individual high errors increased and there were 35,927 new false threshold crossings.

On [the uncapped USGS test](../results/edge_risk/uncapped/mlaapde_ledger.csv) the averages fell by 1.64% and 9.83%. All three passed the point comparison, two passed the simultaneous descriptive check. The main P156, P172 and P177 decisions gave **identical point forecasts** across all 50,878 USGS records and three time windows. Their agreement is not independent replication.
