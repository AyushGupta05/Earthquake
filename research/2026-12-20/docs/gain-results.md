# Does protecting forecast comparisons improve the forecast?

[Definition and proof](menu-covariance.md) · [General regression design](protocol-151.md) · [Earthquake design](protocol-152.md) · [Earlier rule](exchange-results.md)

**The matrix rule helped estimate the gains on a small calibration set. It failed to improve earthquake forecasts consistently.** Estimating the loss of one action relative to another is a different task from selecting an action. The upper bound assumes independence of contexts and standardized residuals. Neither the grouped samples nor the fitted earthquake forecasts satisfy that assumption by construction.

## General regression

We used [28 existing regression tasks](benchmark.md) in two directions, treating high or low labels as rare. Each direction gets equal weight. Repeated partitions and different subsamples reuse records. The primary comparison has 32 calibration groups, the training 95th percentile as cutoff and 22 gains relative to the first forest. High gain is the mean reduction in absolute error times the high-label indicator, with **all records** in the denominator. This keeps the estimand defined even when no high labels are observed. We measure discrepancies against test-set gains, with sampling noise. These squared discrepancies and the absolute errors use the training range as unit.

| Estimate used to select the action | All gain MSE × 10⁶ | High gain MSE × 10⁶ | MAE | High MAE | Joint gains / 56 |
|---|---:|---:|---:|---:|---:|
| Observed, same representative draws | 188.96 | 11.73 | .04255 | .08066 | 30 |
| All pairings | 177.20 | 9.10 | .04176 | .08689 | 46 |
| Halfway | 173.08 | 7.53 | .04192 | .08181 | 40 |
| P145 | 177.02 | 8.16 | .04192 | .08318 | 43 |
| Independent scalar corrections | 181.65 | 7.40 | .04202 | .08164 | 44 |
| Linear matrix correction | 175.91 | 7.34 | .04188 | .08211 | 44 |
| **P150** | **175.28** | **7.29** | **.04186** | **.08238** | **43** |
| Direct posterior integration | 132.41 | 6.95 | .04160 | .08532 | 46 |

P150 reduced mean high-gain discrepancy by 37.9% against observed, 19.9% against the complete product and 10.7% against P145. It beat P145 on that discrepancy in 40 directions and lost in 16. For the resulting forecasts it improved both objectives against P145 in 21 directions and lost both in five. Against direct posterior integration the corresponding counts were four and 13. The last column uses the first forest as reference. The [direct table](../results/menu_numeric/direct.csv) changes the reference.

### Sensitivity

| Percentile | Groups | Observed | Product | Half | P145 | P150 | Posterior |
|---:|---|---:|---:|---:|---:|---:|---:|
| 95 | 32 | 11.734 | 9.096 | 7.533 | 8.162 | 7.289 | 6.946 |
| 95 | 128 | 4.024 | 7.091 | 3.793 | 3.646 | 3.849 | 5.789 |
| 95 | Full | 2.770 | 6.861 | 3.259 | 2.584 | 3.185 | 5.595 |
| 99 | 32 | 7.086 | 5.599 | 4.268 | 4.155 | 3.708 | 4.653 |
| 99 | 128 | 2.161 | 4.661 | 2.112 | 1.785 | 2.001 | 4.252 |
| 99 | Full | 1.362 | 4.662 | 1.869 | 1.247 | 1.676 | 4.199 |

The entries are high-gain MSE × 10⁶. P145 beat P150 in all four larger-sample comparisons. At the 99th percentile with 32 groups, excluding both directions of just the **quake** dataset changes P150 minus posterior from −.945 to +.752. That sensitivity check was motivated by the results. In the primary experiment, conditional on seeing no high calibration label, 53 directions contributed. P150 passed 41 against the first forest, observed 17 and posterior 44. The new correction offers little evidence for replacing posterior integration when the reference distribution is good.

Across the [numerical diagnostics](../results/menu_numeric/precision.csv) there were 54 rejections in 1,015,929 retained eigen-directions. All were in the full-sample high comparisons. The independent companion had zero. At 32 and 128 groups all effects therefore came from the linear correction and its shrinkage. The largest reported covariance residual was below 7 × 10⁻¹⁰. [Results by task](../results/menu_numeric) include the other checks and controls.

## Earthquakes

In the [smaller GEOFON retraining study](../results/menu_risk/pilot/geofon_ledger.csv) the new estimate lowered M7+ MAE by 5.06%, 8.87% and 10.89%. Overall MAE changed by **+.39%, +.13% and −.64%**. The same representative draws with only observed gains passed all three deadlines. Averaging errors equally across deadlines, their high MAE fell by 26.23%, the [P145 result](../results/exchange/pilot/geofon_ledger.csv) by 28.22%, and the [integrated corrected histogram](../results/menu_risk/pilot/geofon_other.csv) by 20.41%. The product alone passed once. The choice of which residuals can be transferred matters.

In the [capped USGS study](../results/menu_risk/primary/mlaapde_ledger.csv) P150 passed three times against the original mixtures. High MAE fell by 8.04% and overall MAE by 1.22% on average. P150 won zero of three against that pool. The [corrected histogram](../results/menu_risk/primary/mlaapde_other.csv) reduced high and overall MAE by 7.71% and 2.97% against the mixtures. Only eight high-event sequences contribute to this test.

On the [Chile pilot](../results/menu_risk/pilot/chile_ledger.csv), P150 failed at 1 second (+.33% overall, −34.89% M6+), then passed twice. In [Japan's later period](../results/menu_risk/time/knet_ledger.csv), the method passed all three with average reductions of 17.29% overall and 17.17% on M6+. The observed-only decision on the same sampled representatives was better on both averages. In the [Japanese rotation](../results/menu_risk/rotate/knet_ledger.csv), P150 passed all three but lost to P145 on both criteria every time.

The original tests and failures remain in the record. The first component to investigate next is the supplied conditional distribution. Using it directly avoids assuming that every earthquake can donate its normalized residual to every other one. The next question is how much the observed gains should override a misspecified conditional distribution.
## Five catalogues

The [completed smaller retraining tests](../results/menu_risk/pilot) passed against the three mixture networks in **9/15** cells. All 15 had lower high MAE. The six increases in overall MAE were GEOFON (+.39% and +.13% at 1 and 3 seconds), Chile (+.33% at 1), STEAD (+.50% at 1) and CWA (+1.11% and +.64% at 1 and 5). Equal averages fell 1.10% overall and 28.39% on high labels. Pooled errors fell 1.14% and 11.81%. Six passed the simultaneous checks and two the band of worst residuals. The rule did not win both errors once against P145, P145 with no replacements, the tilted endpoint or P58. Simply using the integrated corrected histogram won all 15 against the original mixtures, with mean reductions of 4.69% overall and 36.31% on high labels.

The [earlier networks](../results/menu_risk/archive) passed in **15/15** against the mixtures, 12/15 under equal event weighting and 8/15 with simultaneous limits. Mean reductions were 1.77% and 26.19%, pooled reductions 1.63% and 7.96%. Only two passed against the equal pool. The difference between the networks matters for the claim of uniform success. The first pilot result already ruled it out for this estimator.
