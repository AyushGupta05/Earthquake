# Does separating the ordinary gain transfer to other tasks?

[Plan](protocol-220.md) · [Earthquakes](bridge-results.md) · [28 datasets](../results/bridge_numeric/ird) · [25 datasets](../results/bridge_numeric/ctr) · [Generator](../experiments/bridge_numeric.py)

We used the [previous 53 regression datasets](rank-transfer.md) with both label orientations, five folds, two repeats and the original forecast inputs. Each primary prediction used 32 calibration groups. The high threshold was the training 95th percentile. MAEs are in training-range units. There were 56 and 50 directions. Each method was evaluated on the same samples, with 5,120 and 4,510 earlier aggregate control rows checked by key against P215. There were no waveform features.

**P219 did not beat the simpler comparisons.** The change from the original reference to the ordinary median tended to help high MAE relative to the exact original-reference method but worsened overall MAE. P153 beat it on both means even after deleting any single dataset.

## Primary tests

Each passes column gives the number of joint passes against the reference, followed by the number passing in both repeats.

| Rule | 28 overall | 28 high | Passes | 25 overall | 25 high | Passes |
|---|---:|---:|---:|---:|---:|---:|
| Reference forest | .043233 | .097069 | — | .048459 | .097894 | — |
| P153 | .041616 | .084920 | 47 / 46 | .046555 | .085802 | 40 / 40 |
| P214 | .041774 | .091901 | 43 / 37 | .046609 | .091529 | 38 / 35 |
| Original reference and exact prices | .041778 | .091962 | 44 / 37 | .046616 | .091657 | 38 / 35 |
| P219 | .041859 | .086945 | 45 / 40 | .046855 | .088804 | 40 / 37 |
| P219 zero width, own price | .041850 | .084693 | 43 / 43 | .046893 | .086089 | 39 / 32 |
| Continuous median, P219 price | .041957 | .083020 | 42 / 41 | .047006 | .083972 | 36 / 32 |
| Model offset | .041759 | .087662 | 45 / 40 | .046690 | .089399 | 40 / 36 |
| Worst feasible offset | .042587 | .095701 | 38 / 26 | .047385 | .095340 | 29 / 25 |

The [28-task](../results/bridge_numeric/ird/contrasts.csv) and [25-task](../results/bridge_numeric/ctr/contrasts.csv) comparisons count joint wins and losses separately from trade-offs.

| P219 against | Wins / losses on 28 | Wins / losses on 25 |
|---|---:|---:|
| P153 | 3 / 35 | 1 / 34 |
| Original reference and exact prices | 20 / 3 | 10 / 6 |
| Zero width, own price | 2 / 29 | 4 / 24 |
| Continuous median, same price | 3 / 17 | 4 / 15 |

Giving each task family equal weight, P219 had errors .043985 / .090977 and .046601 / .089864, against P153's .043716 / .088904 and .046261 / .086943. The smallest remaining P219 disadvantages after [one-task](../results/bridge_numeric/ird/deletion.csv) [deletion](../results/bridge_numeric/ctr/deletion.csv) were .000216 / .001667 and .000255 / .002615 respectively.

## Does the fitted model support the gain?

On 4,480 and 4,000 primary fits, the reported passes on the model were 3,355 and 2,994. All reappeared when the decision was reissued. The largest numerical discrepancy was below $7\times10^{-15}$. The gain from the reference to the ordinary median is the problem. A presumed lower bound on its high gain exceeded the **maximum** feasible in the uncertainty set on 52.8% and 55.0% of fits. For the low gain the rates were 29.0% and 30.4%. See the [first](../results/bridge_numeric/ird/diagnostics.csv) and [second](../results/bridge_numeric/ctr/diagnostics.csv) diagnostic tables. Reverting to the original band for the whole move, average guaranteed overall gains became negative at −.00166 and −.00141 in the ten-unit fit scale.

Among the 707 and 574 draws with no high calibration labels, 58.3% and 57.0% showed the high conflict. For these selected draws P219 passed on 40/53 and 30/44 directions with test information. P153 passed on 44/53 and 35/44. The larger calibration budgets did not remove the difference in high MAE.

| Training cutoff and groups | 28 P219 / P153 high MAE | 25 P219 / P153 high MAE |
|---|---:|---:|
| 95%, 128 | .086981 / .085457 | .088632 / .085659 |
| 95%, all | .086910 / .083867 | .088061 / .083966 |
| 99%, 32 | .140979 / .138474 | .136481 / .133281 |
| 99%, 128 | .145826 / .143405 | .140217 / .136285 |
| 99%, all | .146515 / .140933 | .140561 / .133733 |

At the 99th percentile with 32 groups P219 passed 33 and 28 directions. P153 passed 44 and 36. The repeated reuse of these tasks makes these comparisons exploratory. The uniform-price [population theory](path-learning.md) assumes the ambiguity model is correct. The conflicts here are a reason to investigate the probabilities themselves.
