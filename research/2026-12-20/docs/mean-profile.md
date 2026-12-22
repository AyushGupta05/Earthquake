# Does recovering a distribution from weighted means help?

[Plan](protocol-269.md) · [Theory](threshold-means.md) · [Predictions](../results/mean_profile) · [Repair plan](protocol-272.md) · [Repair](mean-repair.md) · [Repaired predictions](../results/mean_repair)

**A simpler probability regression performed better on the main comparison with trees.** The two-sided inverse reduced both errors against the two neural references at all 15 deadlines. It also passed against all three boosted trees in seven of those cells. Estimating probabilities and integrating them directly passed in nine. Correcting incoherent loss estimates did not change either count.

These are [development comparisons](mean-stack.md) on earlier recordings, including the same held-out test groups. Each rule can use the same six point regressions, their anchor, the two neural references and the three tree reports, plus new actions specific to its own loss estimates. The initial 1,800 point regressions are shared. Each of 75 assignments adds 25 weighted-mean fits, 25 interval probability fits and an inclusive cutoff probability fit, each repeated on three out-of-block splits and one full fit. This makes 15,300 additional boosted fits across methods. All test residuals were within the specified support.

## What the decisions changed

Percentage changes compare with the original three mixture networks. Each of 15 cells gets equal weight. A win requires a strict reduction in high-magnitude MAE and no increase in all-record MAE. The two neural references are the mixture and the pool of 15. All five also requires success against plain, LDS and DenseWeight trees simultaneously. The last column counts assignments out of 75 with positive weight on the added decision menu.

| Method | Overall | High | Both neural | All five | vs point selector P268 | vs fitted P264_direct | Menu used |
|---|---:|---:|---:|---:|---:|---:|---:|
| Two-sided inverse P269 | −5.77% | −37.82% | 15 | 7 | 5 | 5 | 28 |
| Without the reverse report | −5.69% | −40.11% | 15 | 8 | 2 | 5 | 32 |
| Inverse with direct cutoff probability | −5.56% | −40.29% | 15 | 8 | 2 | 5 | 40 |
| Integrated probabilities | −4.88% | −44.94% | 15 | 9 | 1 | 7 | 55 |
| Repaired inverse P272 | −5.68% | −38.07% | 15 | 7 | 3 | 6 | 29 |
| Repaired integrated probabilities | −5.01% | −44.13% | 15 | 9 | 1 | 6 | 55 |

P269 improved 5.06% overall and 33.98% high against the equal pool. Weighting each test record equally across datasets instead gives 4.17% and 12.99%. Against the mixture, these pooled reductions were 4.92% and 12.56%. P269 and P272 each reduced below-cutoff MAE in all 15 comparisons with both neural references. Against all five controls, both missed every GEOFON and Taiwan test and the one-second test in Chile and INSTANCE. The shorter integrated route also missed every GEOFON and Taiwan comparison with all five.

For P269 the two simultaneous one-sided sequence jackknife limits passed in 14 cells against the mixture and ten against the pool. For P272 the counts were 13 and ten. Deleting any one sequence or weighting earthquakes equally preserved the 15 point wins against both neural controls for both methods. Requiring all five references gave just three passes on the simultaneous limits, five under sequence deletion and eight on event weights for each. These checks cannot correct for method development on the same experiments.

## Did the additional regression or the repair help?

The table shows each catalogue's mean squared probability error at the high cutoff across all held-out records and the three deadlines. Lower is better. The final column is the fraction of prediction instances for which the original inverse assigned an expected high contribution below −0.000000001 for at least one grid action.

| Catalogue | Upper report only | Two-sided inverse | Repaired inverse | Direct | Negative |
|---|---:|---:|---:|---:|---:|
| GEOFON | .018006 | .017211 | .016498 | .016037 | 29.12% |
| Chile | .000195 | .000207 | .000181 | .000179 | 24.07% |
| INSTANCE | .001387 | .001425 | .001357 | .001250 | 33.72% |
| STEAD | .001432 | .001397 | .001327 | .001278 | 28.87% |
| Taiwan CWA | .050651 | .046931 | .046326 | .045102 | 22.29% |

Direct regression beat the two-sided estimate on all five probability comparisons, including after repair. The additional reverse report helped on three and hurt on two relative to a single direction. The worst-case stability result for the inverse does not rank finite-sample estimators.

The adjustment radius exceeded the tolerance on 59.28–76.55% of records across catalogues. No repaired forecast implied negative loss beyond tolerance. Across all records and deadlines, with high errors priced at 16, predicted versus realized weighted loss changed from .624725 / .573999 to .590418 / .567303. Directly integrating the fitted probabilities gave .556362 / .548835 without repair. The errors here concern the fixed price, separately from the selected point in the first table.

P272 lowered both MAEs relative to P269 only once, on INSTANCE at one second. It averaged **+0.10% overall and −0.75% high**. The improvement in consistency is real, but the experiment gives little reason to prefer the repaired inverse in a forecasting system.

## Reproduction

Run after generating the P268 inputs and controls. Compile the [repair code](mean-repair.md) first. Calibration choices are recomputed on replay, and the prior loss values are checked before storing the new pairs.

~~~sh
export OMP_NUM_THREADS=1
python -m experiments.mean_profile geofon chile stead instance cwa
python -m experiments.mean_evaluation geofon chile stead instance cwa
python -m experiments.mean_repair
python -m experiments.repair_panel geofon chile stead instance cwa
~~~
