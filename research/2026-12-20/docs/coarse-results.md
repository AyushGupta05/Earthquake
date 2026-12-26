# What happened when we hid the information inside each half magnitude?

[P206 design](protocol-206.md) · [Solution](interval-sweep.md) · [Implementation](../experiments/coarse_policy.py) · [Evaluation](../experiments/coarse_audit.py)

**The coarse method passed the original 15 point tests. It failed its comparison with the alternatives.** Reducing the width from half a magnitude to a quarter improved both errors in all 15 pilot cells. The same happened on the 15 historical comparisons. There is real value in knowing more about a signal than its probability of a broad range.

## Test definition

P206 starts with the same heterogeneous pool of 15 networks and calibration correction as earlier studies. It retains probabilities of intervals of width .5 and orders the available reference estimates to recover a point within an interval. It allows a private fraction of one eighth of each distribution. The high-label multipliers and their mixture are chosen on the calibration data. At test time the method only needs the current station and its already observed prefix. The initial three-mixture median remains the reference. The assumptions on class mass and variation inside the class are unverified.

The cells below give percentage changes in overall and high MAE against that reference. Each pair is **overall / high**. The smaller training run withheld a separate whole sequence fold for calibration. The study used these data for method development. A point pass requires no increase in all-record error and a strict decrease on true magnitudes at or above the cutoff.

| Smaller training | Cutoff | 1 s | 3 s | 5 s |
|---|---:|---:|---:|---:|
| [GEOFON](../results/coarse_risk/pilot/geofon_ledger.csv) | 7 | −4.18 / −8.61 | −4.87 / −13.49 | −5.35 / −14.58 |
| [Chile](../results/coarse_risk/pilot/chile_ledger.csv) | 6 | −1.17 / −36.33 | −3.14 / −56.28 | −4.11 / −61.53 |
| [INSTANCE](../results/coarse_risk/pilot/instance_ledger.csv) | 5 | −2.66 / −25.17 | −3.88 / −29.56 | −5.08 / −31.40 |
| [STEAD](../results/coarse_risk/pilot/stead_ledger.csv) | 5 | −3.49 / −24.56 | −4.79 / −33.12 | −6.15 / −36.89 |
| [Taiwan CWA](../results/coarse_risk/pilot/cwa_ledger.csv) | 5 | −1.97 / −3.14 | −2.66 / −3.92 | −2.97 / −4.17 |

The equal-cell means were −3.76% / −25.52%. Pooling records gave −3.41% / −5.51%. CWA accounts for 95% of the high-label recordings. All 15 remained passes with equal event weighting and after deleting any one sequence. Fourteen passed the simultaneous descriptive checks, with the exception of Chile at one second. All 15 passed the separate residual-tail check. There were 77,787 increased high errors, 45,862 additional false and 35,765 additional true crossings over all deadlines. These results cannot establish reliable alerts.

P206 passed all 15 point tests against the equal pool and against 15 ordinary mixtures. Its counts against the supervised ordinary model, P58 and P153 were 13, two and **zero**. We would have needed joint wins over P153 and the full-resolution control for the positive research claim.

## What did the interval rule add?

All rows report mean percentage changes from the same reference. Except where a new fit is indicated, the controls keep the price choices and interpolation of the primary method. The final columns count joint P206 wins and losses against the row on the smaller retrainings. Tradeoffs fill the remaining cells.

| Decision | Overall | High | Wins | Losses |
|---|---:|---:|---:|---:|
| P206 | −3.76% | −25.52% | — | — |
| Project existing estimate to chosen interval | −1.28% | −24.68% | 12 | 0 |
| Private distributions only, refit | −1.28% | −17.67% | 15 | 0 |
| Shared distribution only, refit | −4.32% | −28.66% | 0 | 14 |
| No distribution correction, refit | −.64% | −18.42% | 15 | 0 |
| Full magnitude intervals | −2.72% | −21.83% | 15 | 0 |
| Quarter magnitude intervals | −4.25% | −28.64% | 0 | 15 |
| Uniform interpolation | −4.45% | −34.85% | 0 | 12 |
| Median using the entire distribution | −4.68% | −34.10% | 0 | 14 |
| Halfway to this median | −3.20% | −17.71% | 11 | 0 |
| Entire distribution with its own price fit | −4.69% | −36.31% | 0 | 14 |

For comparison, [P153](predictable-results.md) achieved −5.03% / −38.61%. All rows in this table except the uncorrected distribution passed 15/15 vs the original reference. The uncorrected study passed nine. The half step and the private-only fit passed 15 simultaneous checks. Larger reductions and decisive evidence across cells are different objectives.

The fitted rule moved 72.9% of the calibration points on average. All 75 fitted gains on reapplying the learned curves to the calibration inputs were positive on both axes **under the specified model**. Issuing the first test example of each batch individually and in its batch differed by less than $5\cdot10^{-15}$ across methods. Positive model gains do not imply a real advantage over a simpler method. [A new question](protocol-209.md) asks whether we can allow each station a different mapping from percentiles to physical magnitude.

## Replication settings

| Other fits | Passes vs mix | Overall / high | Full median at P206 prices |
|---|---:|---:|---:|
| [Historical five](../results/coarse_risk/archive) | 15/15 | −2.03% / −18.55% | −2.58% / −27.03% |
| [Full GEOFON](../results/coarse_risk/full/geofon_ledger.csv) | 3/3 | −4.47% / −12.01% | −5.13% / −19.89% |
| [Later Japan](../results/coarse_risk/time/knet_ledger.csv) | 3/3 | −17.97% / −17.28% | −21.01% / −24.92% |
| [Rotating Japan](../results/coarse_risk/rotate/knet_ledger.csv) | 3/3 | −10.97% / −16.99% | −12.78% / −25.39% |
| [USGS, restricted](../results/coarse_risk/primary/mlaapde_ledger.csv) | 3/3 | −2.17% / −4.97% | −2.98% / −6.54% |
| [USGS, uncapped](../results/coarse_risk/uncapped/mlaapde_ledger.csv) | 3/3 | −1.61% / −4.13% | −1.59% / −5.14% |
| [Corrected California](../results/verified/coarse_risk/archive/ceed_local_ledger.csv) | 3/3 | −2.57% / −33.80% | −3.48% / −46.57% |

The historical comparison gave −1.58% / −4.02% with pooled records. Thirteen simultaneous limits and all 15 event, deletion and residual-band checks passed against three mixtures. Only three point comparisons passed against equal pooling. There were 73,843 increased high errors and 32,627 new false and 24,017 new true threshold crossings. Historical network fitting can overlap calibration. All five new M6 crossings in the USGS restricted time comparison were false. The California row refers to the corrected within-period rotations. These are secondary evaluations.
