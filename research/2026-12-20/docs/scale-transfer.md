# Does interval protection transfer beyond seismology?

[Mathematical method](scale.md) · [Plan](protocol-96.md) · [Datasets](benchmark.md) · [Code](../experiments/scale_numeric.py) · [Results](../results/scale_numeric)

On 28 existing regression datasets the same half-unit scale method passed **52 of 56** directions against the original single-forest median. The rule uses all five forests for that comparison. Its most informative budget-matched result is **49 of 56** against the median of the same five-forest distribution used to form the proposal. The algorithm tends to meet a joint criterion more often than a fixed half step. Some competing corrections yield greater reductions when they work.

## Comparison design

Use each target in both directions. After choosing the direction, take the 95th percentile of training labels as the high cutoff. Fit on the same separate calibration groups as [P81](protocol-81.md) and evaluate on outer test groups. Keep the earlier two repetitions of five folds, disjoint by identical feature vector. The records, directions, folds, repetitions and related dataset families are dependent. We report descriptive counts and avoid claims about a random sample of tasks.

The rule moves from an incumbent median toward the median of the heterogeneous forest distribution after tripling the weight of its upper tail. Cap movement at one scaled unit and at the actual training cutoff. Replace the cap by the previous representable number in the locked variant, keeping incumbents already above the cutoff. Every one-sided method has access to the same two input predictions in a column.

* The single-forest incumbent is one of the five heterogeneous members. The total cost is five forests.
* The pooled incumbent uses exactly the same five as the tilted endpoint. No extra forests are needed.
* The homogeneous five-member incumbent shares one forest with the heterogeneous pool. This comparison uses **nine** in total, so only comparisons between postprocessors in this column are budget matched.

Each entry requires a strict decrease in high-label MAE and no increase in all-record MAE, pooled by recording within direction over both repetitions. This is a comparison with the column's incumbent, not a head-to-head win over the other rows.

| Readout | Single | Pooled | Homogeneous |
|---|---:|---:|---:|
| Quarter of the allowed step | 47 | 43 | 47 |
| Half | 45 | 33 | 45 |
| Full | 34 | 20 | 33 |
| Scalar fit by absolute error | 48 | 35 | 49 |
| Projected isotonic regression | 46 | 40 | 45 |
| Projected P79 price fit | 48 | 36 | 46 |
| One common fraction with the robust check | 47 | 35 | 41 |
| One ramp below the threshold | 47 | 37 | 44 |
| **P95, half-unit ranges** | **52** | **49** | **51** |
| Locked at the high cutoff | 52 | 49 | 51 |
| No replacement margin | 50 | 45 | 47 |
| Replacement fraction .2 | 52 | 47 | 49 |
| Lipschitz constant 1 | 20 | 6 | 25 |
| Lipschitz constant 4 | 51 | 41 | 49 |
| Unit intervals | 50 | 41 | 49 |
| Tenth-unit intervals | 53 | 48 | 51 |

The version with Lipschitz constant 1 cannot restart upward movement after a cell forces zero progress. Increasing to 2 changes this constraint. The sensitivity is one reason the structural result about recovery matters. A different grid wins in the single-forest column. Sizes and margins must be fixed before looking at new tasks.

## What the count leaves out

| Test for P95 | Single | Pooled | Homogeneous |
|---|---:|---:|---:|
| Upper direction | 26/28 | 25/28 | 26/28 |
| Lower direction | 26/28 | 24/28 | 25/28 |
| Both directions of the dataset | 24/28 | 22/28 | 23/28 |
| Entire family passes in both directions | 19/23 | 18/23 | 18/23 |
| Direction passes separately in both repeats | 49/56 | 38/56 | 45/56 |
| Joint with at least 0.1% relative tail gain | 52/56 | 49/56 | 51/56 |
| Median relative change in all MAE | −1.60% | −0.28% | −1.28% |
| Median relative change in high MAE | −11.17% | −7.04% | −10.05% |

No individual high-label error increased against its corresponding incumbent. Against the single forest the four misses were the lower directions of space_ga and anacalt and the upper directions of forestFires and sensory. All four increased overall error. On sensory the change was +.002067 in units of the training range. The unlocked rule added 1,671 false threshold crossings in the primary comparison, counting both repetitions and directions. The locked rule added none.

**Compare the predictions directly.** In the single-forest column, P95 beat the half step on both metrics in 24 directions and lost on both in 10, with the remainder split or tied. Against the projected P79 estimate the count was **3 versus 35**. Using the same five-member pooled incumbent, P95 passed where the half step failed in 18 directions, with 2 reversals. Yet in terms of direct changes in the two losses the corresponding count was only **6 versus 9**. A higher probability of clearing both constraints is different from a lower value on both axes. A claim of uniform statistical dominance would be unjustified.

Run `python -m experiments.scale_numeric` after preparing the P81 forest files. The six directional tables and family totals are included in the public results. The larger fold-level table is regenerated by the command. The scaled range is \(1000/101\) because the original minimum and maximum are the centers of the first and last of 101 bins in [0,10]. Residual CVaR in these tables uses fractional boundary observations. Equality at a cutoff is included.
