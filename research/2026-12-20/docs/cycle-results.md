# When does a second set of pairs help?

[Method](pair-averages.md) · [Checks and examples](cycle-checks.md) · [P199 earthquake plan](protocol-199.md) · [P200 transfer plan](protocol-200.md)

**Keep the simpler forecast.** Allowing different pairs of models to explain the same average gives a strict advantage in constructed examples. In 36,040 fitted regression problems the primary optimizer used distinct pair distributions just 74 times. Using them slightly increased average high error in both primary panels. This part of the method failed its transfer test.

## Which comparison matters?

We first estimate the change in ordinary error and the change in error on high labels by [P153](predictable.md). P153 chooses a distribution over individual candidates. The shared optimizer also sees the errors of every pair at its midpoint. P197 lets the two objectives use different distributions on these pairs subject to the same deployed average. The dense control sees the calibration rows themselves and can search directly over averages. Every test record receives one scalar forecast from each rule. The first forest remains the reference for computing rates of passing both criteria.

We used both orientations of each dataset, the training 95th percentile in that orientation, 32 calibration groups and both repeats. Both MAEs below are relative to the training range. Each direction receives equal weight.

| Panel | Decision | Overall MAE | High MAE | Both criteria | In each repeat |
|---|---|---:|---:|---:|---:|
| 28 tasks | Original P153 | .041616 | .084920 | 47/56 | 46 |
| | Shared pairs | .041625 | .085072 | 47/56 | 44 |
| | Separate pairs, P197 | .041625 | .085073 | 47/56 | 44 |
| | Dense | .041629 | .085990 | 46/56 | 44 |
| 25 tasks | Original P153 | .046555 | .085802 | 40/50 | 40 |
| | Shared pairs | .046554 | .085949 | 40/50 | 39 |
| | Separate pairs, P197 | .046554 | .085949 | 40/50 | 39 |
| | Dense | .046569 | .086613 | 40/50 | 38 |

* In the [first panel](../results/cycle_numeric/ird/contrasts.csv), P197 relative to the shared optimizer had three joint wins, zero joint losses, 52 ties and one trade. The ordinary change was −0.146 and the high change +0.128 **millionths** of the training range. The directions were similar under family weighting. Removing a single task could change the sign of the high difference. Relative to P153 the counts were 12 wins and 20 losses, with both mean errors higher.
* In the [second panel](../results/cycle_numeric/ctr/contrasts.csv), P197 against the shared optimizer had three wins, four losses, 41 ties and two trades. The changes were −0.090 and +0.071 millionths. Again the high result was sensitive to deleting one task. Relative to P153 the counts were 11 wins and 17 losses. The high error was higher by 148 millionths while overall MAE fell by 0.4 millionths.
* The mean high penalty relative to P153 survived deleting any task in either panel and averaging by family. P197 also had fewer successes in both repeats. The panels have been reused. Treat these as descriptive development results.

## Did optimization work?

[First](../results/cycle_numeric/ird/diagnostics.csv) and [second](../results/cycle_numeric/ctr/diagnostics.csv) logs show that 6/4,480 and 14/4,000 primary fits used two distributions more than $10^{-9}$ apart in total variation. This was zero of the 707 and 574 fits without high calibration observations. Across both thresholds and all three budgets, the largest reported normalized objective gap for P197 was below $10^{-10}$. No P197 fit hit the iteration limit. Direct optimization of the average had a larger gap, up to .000129 on the primary fits.

The midpoint search raised the fitted objective over P153 on 78.6% and 78.5% of primary fits. The dense control raised it on over 99% in both panels, yet P197 won both test criteria against that control 27 times to three, then 28 to four. The mean fitted improvement and true performance after refitting are different quantities. Higher calibration budgets did little to separate the two midpoint searches. At the 99th percentile with 32 groups both mean errors favored P197 over the shared control by less than .03 millionths on each panel, with one joint win in each and one loss on the second.

## Earthquakes

Each row averages percent changes from three original mixtures at 1, 3 and 5 seconds. All four rows passed both error criteria separately at each deadline. The calibration problems count the folds separately.

| Comparison | Overall MAE | High MAE | Fitted decisions with distinct pairs | Test predictions changed vs shared |
|---|---:|---:|---:|---:|
| [GEOFON pilot](../results/cycle_risk/pilot/geofon_ledger.csv) | −5.97% | −20.91% | 0/15 | 0 |
| [Japan, later events](../results/cycle_risk/time/knet_ledger.csv) | −21.22% | −27.38% | 0/3 | 0 |
| [Japan, rotating](../results/cycle_risk/rotate/knet_ledger.csv) | −13.15% | −24.50% | 0/15 | 0 |
| [USGS, uncapped](../results/cycle_risk/uncapped/mlaapde_ledger.csv) | −1.64% | −8.49% | 0/3 | 0 |

The [GEOFON contrasts](../results/cycle_risk/pilot/geofon_direct.csv) show higher high-label MAE than P153 at each deadline. There the dense control reduced high error further but paid an overall penalty relative to P197. All three USGS high errors were higher than those of P153. These checks cannot establish an early warning benefit.

### Complete comparison

**Zero test outcomes changed against the shared optimizer across all the earthquake panels below.** None of the 204 primary fits used distinct pair distributions to the reporting tolerance. This count includes 75 smaller fits, 75 historical fits and 54 in the remaining six studies. The smaller GEOFON row above is included in the 75. The USGS subpanels reuse fitted decisions.

| Study | Point passes | Simultaneous checks | Overall MAE | High MAE |
|---|---:|---:|---:|---:|
| [All five smaller retrainings](../results/cycle_risk/pilot) | 15/15 | 10 | −5.15% | −38.29% |
| [Historical weights](../results/cycle_risk/archive) | 15/15 | 13 | −2.75% | −29.71% |
| [Full GEOFON](../results/cycle_risk/full/geofon_ledger.csv) | 3/3 | 3 | −5.10% | −20.39% |
| [Later Japan](../results/cycle_risk/time/knet_ledger.csv) | 3/3 | 2 | −21.22% | −27.38% |
| [Rotating Japan](../results/cycle_risk/rotate/knet_ledger.csv) | 3/3 | 3 | −13.15% | −24.50% |
| [USGS, restricted](../results/cycle_risk/primary/mlaapde_ledger.csv) | 3/3 | 1 | −2.96% | −8.45% |
| [USGS, uncapped](../results/cycle_risk/uncapped/mlaapde_ledger.csv) | 3/3 | 2 | −1.64% | −8.49% |
| [Corrected California](../results/verified/cycle_risk/archive/ceed_local_ledger.csv) | 3/3 | 3 | −3.35% | −49.87% |

These are equal-cell means vs three mixtures. All 15 smaller comparisons also passed against the equal pool and against the homogeneous 15 models. In the historical replay only seven passed against the pool. Both 15-cell evaluations kept all point passes after equal event weighting and every one-sequence deletion. The respective residual-band counts were 14 and 12. Smaller comparisons pooled over recordings improved by 4.59% and 12.98%, historical by 1.73% and 9.38%. There were 62,211 increased high errors, 38,568 new false and 32,529 new true crossings with the smaller models. Historical models had 81,135 increased high errors, 35,309 new false and 24,785 new true crossings.

Against P153 the midpoint rule improved both errors three times and lost twice in the smaller comparison. Historical weights gave seven wins and no joint loss, but training can overlap decision calibration there. Against the dense control the rule won three and lost five, then won two and lost five. The pilot gain in overall error against P153 comes with a slightly smaller mean percentage reduction on high labels. There is no basis here for crediting the extra decomposition.
