# Does keeping each test factor improve prediction?

[Single-test theory](resolvent.md) · [Numerical integral](resolvent-computation.md) · [P188 study design](protocol-188.md) · [P189 earthquake design](protocol-189.md) · [P184 results](switch-results.md)

**The primary estimator lost to its product-only comparator on both regression panels.** Keeping the factors lets the method reach a full switch with less evidence under a covariance constraint. Here the resulting switches were often too aggressive. Clipping each test first and averaging afterwards gave substantially better estimates at small sample sizes. That control has a different switching requirement.

## Estimating changes in high error

Each entry is a mean squared error over ordered comparisons between menu actions. The high indicator is included in the numerator, with all records in the denominator. Units are millionths of squared training range. Both target directions, five folds, two repeats, eight calibration draws of 32 groups and the training 95th percentile define the primary regime. Each panel was used in earlier research.

| Estimate | 28 tasks | 25 tasks |
|---|---:|---:|
| Direct measurement | 12.456 | 20.496 |
| Integrate the model only | 7.126 | 11.175 |
| Fixed quarter | 5.718 | 9.519 |
| P184, product only | 6.124 | 10.853 |
| **P188, average integrated tests then clip** | **6.701** | **11.910** |
| P188_late, clip each integrated test then average | 5.408 | 9.408 |

[P188 implementation](../experiments/resolvent_gains.py) · [28 tasks](../results/resolvent_numeric/ird) · [25 tasks](../results/resolvent_numeric/ctr)

P188's disadvantage against P184 persisted on deleting any single task. The change in the units of this table ranged from +.209 to +.607 on the first panel and +.617 to +1.107 on the second. Equal-family scores were 7.594 vs 6.919 and 10.015 vs 9.148. The alternative order of clipping retained its advantage over P184 under every deletion. Its small advantage over a fixed quarter **did not** survive all deletions on the second panel, where the change ranged from −.255 to +.260. No method was selected on an independent validation of this difference.

The primary high weights averaged .296 and .346, with full switches at rates of 5.88% and 11.40%. Clipping first brought the means down to .249 and .261 and produced no full switches on either primary panel. With no high label in the calibration sample, the two orders of operations scored 3.847 and 3.851 on the first panel, 7.757 and 6.268 on the second. Those subsets cover 53 and 44 directions. At 128 groups and 95%, P188 trailed P184 again, 3.368 vs 3.275 and 5.782 vs 5.649. At full calibration and 95% it trailed 2.785 vs 2.735 and 3.942 vs 3.909. At 99% with 32 groups P188 scored 3.897 vs 3.644 and 6.092 vs 5.658. The advantage of clipping first is concentrated at small sample sizes.

## Forecasts

| Panel | Procedure | All MAE | High MAE | Joint vs first forest | Both repeats |
|---|---|---:|---:|---:|---:|
| 28 tasks | P184 | .041621 | .083643 | 46/56 | 43 |
| 28 tasks | P188 | .041723 | .082595 | 46/56 | 42 |
| 28 tasks | P188_late | .041639 | .083030 | 46/56 | 42 |
| 25 tasks | P184 | .046638 | .085071 | 38/50 | 38 |
| 25 tasks | P188 | .046780 | .084386 | 38/50 | 35 |
| 25 tasks | P188_late | .046683 | .084719 | 38/50 | 36 |

High MAE here uses high records alone. Both orders slightly worsen mean all-record MAE against P184 on both panels, while reducing mean high MAE. P188 won both goals against P184 in three directions and lost both in 18 on the first panel. It won four and lost 14 on the second. Against a fixed quarter, mean ordinary and high errors **both** increased on both panels. The 36,040 calibration problems include secondary regimes. They are not independent replications of the research idea.

The [fair-sign study](binary-checks.md) gives a separate reason to distinguish a per-test response from a mandatory switch on the aggregate. It does not predict which rule will perform better on these tasks.

## Earthquake forecasts

[Five smaller retrainings](../results/resolvent_risk/pilot) passed all 15 point comparisons against three mixtures. P188 also passed all 15 against equal heterogeneous pooling, fifteen ordinary mixtures and the supervised control. Relative to three mixtures, both event-weighted comparisons and all single-sequence deletions retained the point direction in all 15, while eight simultaneous descriptive checks and 13 residual-band checks passed. Among high record-by-deadline comparisons 68,413 errors increased. The changes included 38,651 new false and 31,510 new true threshold crossings.

| Reference | Joint wins | Joint losses | Ties | Mean relative change overall / high | Pooled change overall / high |
|---|---:|---:|---:|---:|---:|
| Original three-mixture estimate | 15 | 0 | 0 | −4.843% / −38.871% | −5.051% / −12.746% |
| Predictable weighting P153 | 4 | 1 | 0 | +0.198% / +0.729% | −0.613% / +0.252% |
| Product-only P184 | 4 | 1 | 1 | −0.009% / +2.028% | −0.121% / +0.161% |
| Clip each integrated test first | 8 | 1 | 0 | −0.269% / −0.863% | −1.012% / −0.871% |

Remaining cells involve tradeoffs. The arithmetic mean of **relative** changes uses a different denominator in each cell, so dividing two already averaged values can reverse the direction. Here the primary beat the clipping control in both means but failed the joint test against P184 and P153. The clipping order that helped high-pair estimation in small regression samples did worse on this forecast comparison.

All six additional studies passed their three point tests against their own three-mixture reference. These are secondary comparisons, with thresholds specific to each source. The last two columns sum changes across deadlines. Crossings are changes of a magnitude estimate after a known arrival.

| Evaluation | Mean overall change | Mean high change | Simultaneous passes | New false | New true |
|---|---:|---:|---:|---:|---:|
| [Later Japan](../results/resolvent_risk/time/knet_ledger.csv) | −25.68% | −38.11% | 1/3 | 156 | 507 |
| [Rotating Japan](../results/resolvent_risk/rotate/knet_ledger.csv) | −12.86% | −27.77% | 3/3 | 709 | 1,010 |
| [Full GEOFON](../results/resolvent_risk/full/geofon_ledger.csv) | −1.47% | −24.57% | 0/3 | 420 | 271 |
| [Restricted USGS](../results/resolvent_risk/primary/mlaapde_ledger.csv) | −2.98% | −6.74% | 1/3 | 4 | 0 |
| [Uncapped USGS](../results/resolvent_risk/uncapped/mlaapde_ledger.csv) | −1.65% | −11.11% | 2/3 | 148 | 26 |
| [California, corrected development roles](../results/verified/resolvent_risk/archive/ceed_local_ledger.csv) | −3.39% | −48.72% | 3/3 | 762 | 371 |

The later Japan comparison includes only seven high sequences. California here uses rotations on the development period. Its later-year comparisons remain a different question. No independent confirmation or operational improvement follows from these summaries.

### Historical weights

The [historical replay](../results/resolvent_risk/archive) gave 15/15 point passes against three mixtures and seven against the equal pool. Equal event weights and every one-sequence deletion retained the 15 point directions. Ten simultaneous limits and twelve residual bands passed. Mean changes against three mixtures were −3.04% overall and −30.55% high, or −1.71% and −9.75% with pooled records. There were 80,511 increased high errors over the three deadlines, 40,504 new false crossings and 27,461 new true crossings. P188 won both errors against P184 twice, lost once, and tied both once. It won three and lost none against P153. These historical fits may reuse decision calibration examples during neural training.
