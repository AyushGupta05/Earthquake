# Testing three benchmarks for one prediction

[P191 derivation](three-benchmarks.md) · [Numerical checks](strata-checks.md) · [P193 earthquake protocol](protocol-193.md) · [P194 regression protocol](protocol-194.md) · [When the rules coincide](strata-collapse.md)

## Regression transfer

**Failed on both panels.** The extra freedom only occasionally changed a prediction. On the primary comparisons it slightly reduced high error and slightly increased overall error on both panels. Dropping any single task preserved both directions. The ordinary penalty violates the objective even though it is small. In the second panel there were also more joint losses than wins against the original readout.

We reused [the earlier regression panels](switch-results.md), their folds, models, orientation, calibration draws and error units. Both estimators here use the same P153 gains. The new decision separately optimizes the low and high parts of the ordinary comparison and a second comparison on high labels, paying for discrepancies between them. The older decision has one distribution. The primary test uses 32 calibration groups and the training 95th percentile. The high MAE uses the high test labels only. Errors are expressed as fractions of the training range.

| Panel | Decision | Overall MAE | High MAE | Joint directions vs first forest | In both repeats |
|---|---|---:|---:|---:|---:|
| 28 tasks | P153 | .041616 | .084920 | 47/56 | 46 |
| 28 tasks | P191 | .041624 | .084902 | 46/56 | 45 |
| 25 tasks | P153 | .046555 | .085802 | 40/50 | 40 |
| 25 tasks | P191 | .046558 | .085787 | 40/50 | 40 |

| P191 relative to P153 | Changed at least one prediction | Fraction of predictions changed | Mean absolute movement | Wins / losses / ties / tradeoffs |
|---|---:|---:|---:|---:|
| 28 tasks | 5.27% | 3.64% | .0000287 | 14 / 9 / 16 / 17 |
| 25 tasks | 3.73% | 3.16% | .0000436 | 8 / 9 / 17 / 16 |

The first percentage is over fitted problems. Movement averages over all predictions, including unchanged ones, using the task averaging in the code. Weighting by family gave ordinary and high changes of +6.79 and −20.22 millionths of range in the first panel and +3.77 and −14.96 in the second. With no high calibration label the corresponding **task-averaged** changes were about +2 and −3, then −0.26 and −11 millionths. These are subsets of the panel trials.

Increasing support to 128 groups at 95% still increased ordinary MAE on both panels. Using full calibration gave a small improvement in both means on the second panel only. At 99% every ordinary mean increased. Directly measured gains resulted in much more frequent movement, with a lower high MAE and worse ordinary MAE. Tying the ordinary roles largely restored the previous rule. There is no broad empirical case here for paying the extra optimization cost.

### Solver checks and reproducibility

The complete exercise comprised 36,040 fitted problems with five optimizations per problem. The primary comparisons included 4,480 and 4,000 problems. No primary fit hit the iteration limit. The maximum normalized objective gaps reported by the primary solver were .000139 and .000102 after rounding upward to six decimals. The second panel had ten primary-method stops in **secondary** settings at 99%, six with 128 groups and four with the full budget, all capped at 96 iterations. Their feasible answers and gaps are retained.

One initial run returned an infeasibility on a solar-flare task. The code retries the same LP without presolve on failure. Rechecking the first ten completed tasks gave identical scores, movement and solver summaries on 2,632 score rows, 2,632 movement rows and 34,000 diagnostics. The final panels also matched 3,072 and 2,706 previously calculated comparison rows. None of this makes the repeated test tasks an independent confirmation.

[28 tasks](../results/strata_numeric/ird) · [25 tasks](../results/strata_numeric/ctr) · [Implementation](../experiments/strata_numeric.py). Each folder contains all orientations, means, conditional summaries, decision diagnostics and deletion checks.

## Why additional benchmarks can be redundant

[The price diagnostic](strata-collapse.md) proves a sharp sufficient condition in terms of the row probabilities that represent the high gains when every forecast is below the cutoff. Prices depend on the two gains of the incumbent, so using only the average fraction of high records is inadequate.

I compared an LP with separate constraints for the possible labels to a different program allocating the costs among the three benchmarks. The simpler two-coordinate program also applies in the below-cutoff cases. The [720 checks](../results/strata_collapse/examples.csv) used six prices and 40 small designs, each evaluated on measured gains, on artificial high gains satisfying the condition, and with perturbations. The maximum difference between independent objective values was below 1.4 × 10⁻¹³. The approximate upper estimate was never exceeded by more than 4 × 10⁻¹⁶. Using 10⁻⁸ as the numerical threshold, 31 of 240 observed problems and 73 of 240 perturbed ones improved their supporting value. **None** of the 240 designed to satisfy the condition improved.

The [30 boundary checks](../results/strata_collapse/thresholds.csv) gave zero improvement to numerical precision at or below the proposed threshold. All 18 above it had a positive gain, at least 1.64 × 10⁻⁶. These comparisons are about optimizing the supplied criterion. They do not identify why a particular prediction on new events changed. Run `python -m experiments.strata_collapse` to repeat them.

## Earthquakes

There were **zero changed forecasts against P153** on all five [smaller retraining studies](../results/strata_risk/pilot). All 75 primary fits kept the existing rule. So did each of the four decision controls with their respective inputs, including measured labels and model-only gains. The primary maximum normalized gap was under 0.000151. A gap at that scale can still hide a small change. This behavior agrees with a nearly redundant decision step. We did not establish the sufficient condition of P196 on these designs.

The primary therefore repeats the earlier 15/15 successes at reducing both overall and high errors against three mixtures, the equal heterogeneous pool and fifteen ordinary mixture models. The three-mixture comparison averaged −5.03% and −38.61% over catalogue and deadline, or −4.47% and −12.96% after pooling records. Equal-event and deletion checks passed in 15/15. Nine simultaneous descriptive checks and 14 residual-band checks passed. There were 62,490 increased high errors, 44,635 new false crossings and 34,353 new true crossings over the three deadlines. None of these outcomes improved on P153.

Additional comparisons with P153 showed zero differences in ordinary and high MAE at all three deadlines in [later Japan](../results/strata_risk/time/knet_direct.csv), [rotating Japan](../results/strata_risk/rotate/knet_direct.csv), [full GEOFON](../results/strata_risk/full/geofon_direct.csv), [restricted USGS](../results/strata_risk/primary/mlaapde_direct.csv), [uncapped USGS](../results/strata_risk/uncapped/mlaapde_direct.csv) and [corrected California](../results/verified/strata_risk/archive/ceed_local_direct.csv). Repeating a good earlier forecast does not support a benefit from the new mechanism. The [next comparison](pair-averages.md) gives both the decision and its closest control additional information about pairs of models.

### Historical weights

On the [earlier networks](../results/strata_risk/archive) all 75 primary fits again retained P153. The largest reported normalized gap was below .000156. This gives 15/15 point passes against three mixtures and six against the equal pool. The mean reductions against three mixtures were 2.51% overall and 29.07% high, or 1.72% and 9.04% on pooled records. Twelve simultaneous limits and twelve residual-band checks passed. There were 82,597 increased high errors, 36,644 new false and 25,111 new true threshold crossings. None of these secondary numbers distinguish the new rule from P153. In the historical replay neural training can overlap decision calibration.
