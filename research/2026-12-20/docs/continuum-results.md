# Protecting every threshold can leave almost no gain

[Finite ranges](scale-results.md) · [Weighting by event coverage](scale-coverage.md) · [The continuous problem](continuum.md) · [P98](protocol-98.md) · [P101](protocol-101.md)

The question is whether the gains depend on how we count earthquakes or how we measure magnitude differences. One way to address this is to change the outcome scale. For instance, a difference near M6 could count twice as much as an equal difference near M4. A second way is to vary the weight of a record by how many recordings its earthquake supplied. Neither transformation is a change to the physical waveforms.

The method can protect either half-unit intervals or every possible threshold during fitting. **The coarser method gives much larger gains on the historical data.** The extra coverage constraint helps some comparisons while costing accuracy. Results below compare against the three-member free mixture. The five-network case adds two models that predict distance during training. The fifteen-network case uses the compact P58 decision as its proposed upper estimate. All methods in the table only increase an estimate below the high-label threshold, stopping no higher than that threshold. They cannot worsen the individual error of a record with a high label. The all-record comparison has no such guarantee outside calibration.

## Five original catalogues and three deadlines

“Pass” counts comparisons where MAE did not increase and high-label MAE strictly decreased. Percent changes have equal weight across the 15 comparisons. “Coverage” requires both goals under every permitted multiplicity rule. “Scale 2” and “Scale 5” count overall MAE successes under every increasing change with slopes bounded between 1 and 2 or 1 and 5, respectively, on the entire axis with ordinary recording weights. “Family” is the paired sequence check adjusted over the fifteen comparisons for this method.

| Models | Rule | Pass | All MAE | High MAE | Coverage | Scale 2 | Scale 5 | Family |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 5 | Half of permitted move | 15 | −0.855% | −8.25% | 9 | 15 | 14 | 7 |
| 5 | Half-unit, ordinary P95 | 15 | −0.870% | −10.68% | 6 | 14 | 12 | 6 |
| 5 | Half-unit, coverage P98 | 15 | −0.659% | −8.45% | 9 | 15 | 15 | 7 |
| 5 | All thresholds P101 | 14 | −0.002% | −0.17% | 10 | 12 | 3 | 4 |
| 15 | Half of permitted move | 15 | −0.968% | −7.69% | 10 | 15 | 15 | 7 |
| 15 | Half-unit, ordinary P95 | 15 | −1.353% | −11.93% | 10 | 15 | 15 | 6 |
| 15 | Half-unit, coverage P98 | 15 | −1.072% | −10.63% | 9 | 15 | 15 | 6 |
| 15 | All thresholds P101 | 15 | −0.003% | −0.17% | 12 | 12 | 6 | 8 |

P101 at five networks failed Chile 1 s. The overall increase was \(8.34\cdot10^{-8}\) and the high-label change was −.006638. No rounding exemption was applied. At fifteen networks it passed the ordinary point comparison with gains very close to zero. The two budgets had median jump counts of 4,377 and 4,066 respectively over 75 fitted profiles each. A reset to zero constrains all following corrections nearby, including on new inputs. The [recovery bound](continuum.md#5-a-limit-that-matters-on-real-data) explains that mechanism. For K of one the continuous fit failed the strict goal in **all** historical comparisons at both budgets.

For the fully variable-scale test, split the axis at all labels, previous reports and proposed reports. On each open segment multiply the constant elementary cost difference by its width. If the positive totals sum to H and the absolute negative totals to G, the worst change with derivatives in [1,R] is \(RH-G\). All values use the original estimates, with no further fitting. The minimum tolerable ratio \(G/H\) for the five-network P95 falls to 1.963 under this finer test, compared with 2.152 when the slope had to remain constant in every half-unit cell. P98 achieved 7.762 in this finer test. P101 achieved only .984. The continuous requirement on the calibration records did not imply dominance on different earthquakes.

### Joint change of event weights and half-unit scales

For this stricter comparison, vary the multiplicity rule **and** the slopes between one and two, with one slope per half-unit cell. The held-out test uses [exact vertex enumeration for signs](../experiments/scale_joint.py) in floating point. It can exclude cells whose charge has the same sign across all size classes. The witness is normalized by the weight of the returned profile. It is not necessarily the worst normalized mean.

* At five networks, successes for overall MAE increased from 4/15 with P95 to 8/15 with P98. The latter passed all three in Chile, two in GEOFON and three in STEAD. At fifteen networks both passed 9/15. P98 failed every deadline in Italy and Taiwan at both budgets.
* Checking just equal recordings and equal events during fitting gave the same aggregate count as P98 at each budget. It still led to different corrections. The full family reduced the mean calibration movement on 74 out of 75 panels at five networks and 61 out of 75 at fifteen, using \(10^{-10}\) as the comparison tolerance. The largest observed number of separation steps on any historical interval of the primary fit was seven. These results give no general empirical superiority over just the endpoint checks.
* Of the 330 held-out interval and comparison pairs at five networks, P98 had 73 with positive worst-case cost, and in two of those both individual endpoint checks missed the increase. At fifteen networks it had 57 with positive worst-case cost and one such miss. These counts include inactive intervals in the denominator.

### Threshold decisions

Relative to the original reference P98 added 112 false and 195 true positive high-threshold reports over the historical record and deadline pairs at five networks. At M4 the counts were 4,661 false and 5,777 true. At fifteen networks they were 601 and 940 at the high thresholds and 6,588 and 9,524 at M4. There were no lost positives. The version locked at 3.95, M4, T−.05 and T preserved decisions and reached 15/15 at each budget, reducing high-label MAE by 7.46% and 9.21% respectively. These are changes of a scalar threshold decision in retrospective replay.

## First independent-training pilots

For five models these early comparisons cover GEOFON and Chile. For fifteen models they also cover INSTANCE. This small retraining scale uses the same records as development with separate network training and calibration folds. The correction is still fitted using the labels that informed its two endpoints.

| Models | Rule | Pass | All MAE | High MAE |
|---:|---|---:|---:|---:|
| 5 | Fixed half | 6/6 | −1.52% | −15.32% |
| 5 | P95 | 5/6 | −1.72% | −26.39% |
| 5 | P98 | 5/6 | −1.80% | −25.32% |
| 5 | P101 | 6/6 | −0.57% | −7.59% |
| 15 | Fixed half | 9/9 | −1.85% | −16.04% |
| 15 | P95 | 9/9 | −2.70% | −26.95% |
| 15 | P98 | 9/9 | −2.53% | −21.87% |
| 15 | P101 | 9/9 | −0.79% | −6.89% |

The five-network P98 changed Chile 1 s by +.000071 overall and −.468928 on high labels. P101 at fifteen networks passed all nine against fifteen ordinary mixtures but only three against the simple heterogeneous pool. At all budgets, distinguish point improvement from practical importance. P58 had much larger average gains in the [corresponding comparison](fresh-results.md#fresh-instance-training).

## Numerical checks and reproduction

[Joint tests and coefficients](../results/scale_coverage/) · [All-scale sensitivity and decision counts](../results/continuum/) · [Independent check](../tests/test_continuum_check.py)

After the [P106 numerical correction](precision-106.md), primary P101 calibration checks on the original five catalogues found positive threshold charges above \(10^{-11}\) of the original weight on 35 intervals for five networks and 22 for fifteen. The sum of affected widths on any one such fit was below \(2.67\cdot10^{-15}\). This corrects the earlier report of no violations on the primary fits. The integrated check includes them. Across the primary, locked and control designs in these historical runs the largest integrated positive excess was below \(2\cdot10^{-16}\). The independently integrated signed cost reproduced the empirical overall loss change to within \(10^{-10}\) on every held-out comparison.

After P95, for each required budget run the following from the study directory.

~~~sh
python -m experiments.continuum
python -m experiments.coverage_scale_audit geofon chile instance stead cwa --scale archive --models 5
python -m experiments.continuum_audit geofon chile instance stead cwa --scale archive --models 5
~~~

Use 15 for the larger budget. Pilot and full refer to fresh networks. The compact model is required for those reports. See [fresh training](fresh.md) for inputs. The point success criterion and the empirical training constraints have different tolerances and different statistical interpretations.
