# Measuring the change to the ordinary median separately

[Proposed test](protocol-219.md) · [Algorithm](../experiments/median_bridge.py) · [Replay](../experiments/bridge_replay.py) · [Earlier rank results](rank-results.md) · [Other regression tasks](bridge-transfer.md)

P219 met the historical study's numerical target in all 15 smaller and all 15 archival comparisons. This recovers the three misses of P214. It also **failed its own added-value test**. It lost to [P153](predictable-results.md) on both metrics in 12 of the 15 smaller comparisons and won none. Its estimated gain from one step of the forecast was incompatible with its own rank band in most of the smaller fits.

## What changed?

Let A be the original three-mixture forecast, m the median of the corrected pooled histogram and x the proposed revision. The improvement in absolute error from A to x equals the improvement from A to m plus the improvement from m to x. This is an identity for each label.

P219 estimates the first gain by averaging the observed and histogram-based improvements in each class, using the same out-of-sequence training predictions as before. It protects only the second gain against an unknown shared distribution of ranks from [P214](protocol-214.md). The [all-price construction](universal-rank.md) evaluates the complete two-class path with those initial gains added. It chooses the price and tie share maximizing squared overall improvement times high improvement, subject to both improvements being positive when feasible. It can hold A. There is one class of low labels and one of high labels at each catalogue's original cutoff.

The estimate of the first gain is **an assumption**. It is neither a lower confidence bound nor a guaranteed gain. Its interpretation as a lower bound requires the true first gain to be at least that estimate and a common rank distribution inside the band to remain plausible.

## Error on new recordings

Numbers in the table are percentage changes in MAE relative to A. Each entry is overall / high. Negative is better. The high group is selected by the recorded magnitude. The joint criterion uses the unrounded absolute changes in each individual comparison.

| Smaller retraining | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| [GEOFON M7+](../results/bridge_risk/pilot/geofon_ledger.csv) | −4.90 / −12.87 | −5.90 / −19.16 | −6.62 / −22.76 |
| [Chile M6+](../results/bridge_risk/pilot/chile_ledger.csv) | −0.65 / −36.12 | −4.13 / −65.43 | −5.77 / −70.02 |
| [INSTANCE M5+](../results/bridge_risk/pilot/instance_ledger.csv) | −2.90 / −35.30 | −4.64 / −43.06 | −6.04 / −47.75 |
| [STEAD M5+](../results/bridge_risk/pilot/stead_ledger.csv) | −4.65 / −41.14 | −6.18 / −51.05 | −7.72 / −54.11 |
| [CWA M5+](../results/bridge_risk/pilot/cwa_ledger.csv) | −2.48 / −7.13 | −3.15 / −8.07 | −3.52 / −8.72 |

* **Equal comparison weights** gave −4.62% overall and −34.84% high. Pooling all recordings within each metric gave −4.16% and −10.39%. All 15 passed with equal earthquake weighting and on deleting any one sequence. Twelve passed the simultaneous descriptive limits. Those that missed were Chile at 1 s and CWA at 1 and 3 s. The separate worst-residual band passed in 13 comparisons. Both misses were in INSTANCE.
* **Other references** gave 15 joint wins over the equal heterogeneous pool, 15 over 15 ordinary mixtures, 11 over P214 and none over P214's center, P206's continuous rule, P145 or P153. P153's mean advantage was .00115 overall and .06520 high in magnitude units. At 1 s on Chile, P214's overall change of +.316% became −.648%, but P153 already achieved −1.06% with a larger high reduction of 51.44%.
* **Harm counts** across recordings and deadlines were 183,184 high errors improved and 77,371 made worse. P219 added 67,193 false and 43,676 true threshold crossings. These are changes in forecasts at known arrival times, not operational alert rates. CWA accounts for most of the recordings selected by the high threshold.
* The [historical replay](../results/bridge_risk/archive) gave −2.59% and −27.27% with equal weights or −1.87% and −6.20% pooled. It passed all 15 on point, event and single-sequence deletion criteria and 14 at simultaneous limits. It passed seven against the equal pool, nine against P214 and none against P153. The historical models can overlap calibration training. There were 46,493 additional false and 28,783 additional true crossings.

## Which part helped?

These [same-input controls](../results/bridge_risk/pilot) share the forecasts. The last column shows smaller-run joint wins and losses **of P219 against each comparator**. The remaining cases trade the two metrics or tie. Figures in percentage columns use equal comparison weights.

| Rule | Overall | High | P219 wins / losses |
|---|---:|---:|---:|
| Exact path from A | −4.09 | −30.43 | 11 / 0 |
| Exact path from A with zero band width | −4.61 | −36.81 | 0 / 3 |
| P219 | −4.62 | −34.84 | — |
| P219 with only measured initial gain | −4.38 | −34.84 | 4 / 0 |
| P219 with only modeled initial gain | −4.71 | −33.84 | 0 / 3 |
| P219 with least favorable initial gain | −4.62 | −23.95 | 3 / 0 |
| P219 on the old price grid | −4.64 | −34.64 | 0 / 2 |
| Zero band width, own price | −4.53 | −36.98 | 0 / 3 |
| Zero band width, P219 price | −4.42 | −38.18 | 0 / 3 |
| Continuous median, P219 price | −4.44 | −38.71 | 0 / 2 |

The move away from the original reference matters for the banded rule. For the two simpler rules at the P219 price, smaller pooled changes were −3.93% / −14.48% and −3.86% / −14.73% respectively. P219's more favorable overall accuracy came with higher large-event error. Exact optimization of the modeled frontier alone has no demonstrated advantage.

## Where the model fails

For each fit and class compute the smallest possible A-to-m gain by the same band, then the largest by reversing m and A and negating the minimum. An initial lower bound exceeding the maximum by more than $10^{-10}$ contradicts the band. This tests the inputs to the model independently of the held-out labels.

| Fits with a conflict out of 15 per row | Smaller low | Smaller high | Archive low | Archive high |
|---|---:|---:|---:|---:|
| [GEOFON](../results/bridge_risk/pilot/geofon_decisions.csv) | 3 | 14 | 0 | 14 |
| [Chile](../results/bridge_risk/pilot/chile_decisions.csv) | 0 | 14 | 0 | 9 |
| [INSTANCE](../results/bridge_risk/pilot/instance_decisions.csv) | 0 | 15 | 0 | 0 |
| [STEAD](../results/bridge_risk/pilot/stead_decisions.csv) | 6 | 13 | 0 | 10 |
| [CWA](../results/bridge_risk/pilot/cwa_decisions.csv) | 0 | 3 | 0 | 0 |

The high class conflicted on **59 of 75** smaller fits and **33 of 75** archive fits. All nine smaller low-class conflicts were also high conflicts. On 38 smaller fits the high-class range of possible first gains had width below $10^{-10}$. Of these, 36 had a conflict. When A and m both lie below the cutoff, every high label gives exactly m minus A. Changing its magnitude *within* the high class cannot change that contribution. Errors in class probability, sampling variability of measured gains, or miscalibration conditional on the signal remain possible explanations.

Against the unmodified band starting at A, 23 of the 74 nontrivial smaller decisions had a negative modeled gain on at least one endpoint. One kept A. In contrast the new objective matched its own separate calculation to within $1.3\times10^{-15}$, and scalar and batch issuance agreed within $4.5\times10^{-15}$. Numerical agreement does not resolve the contradictory inputs.

## Other tests

All rows below passed three point comparisons against A. The changes again average the three deadlines equally. Crossings are additional calls of the corresponding catalogue threshold, in false / true order.

| Test | Overall | High | Extra crossings |
|---|---:|---:|---:|
| [Full GEOFON](../results/bridge_risk/full/geofon_ledger.csv) | −5.03% | −18.51% | 717 / 362 |
| [Corrected California](../results/verified/bridge_risk/archive/ceed_local_ledger.csv) | −3.36% | −46.27% | 920 / 383 |
| [Later Japan](../results/bridge_risk/time/knet_ledger.csv) | −20.97% | −29.82% | 182 / 472 |
| [Japanese rotation](../results/bridge_risk/rotate/knet_ledger.csv) | −12.81% | −24.28% | 866 / 1,086 |
| [USGS capped primary](../results/bridge_risk/primary/mlaapde_ledger.csv) | −2.88% | −8.28% | 17 / 3 |
| [USGS enlarged](../results/bridge_risk/enlarged/mlaapde_ledger.csv) | −3.21% | −7.49% | 84 / 12 |
| [USGS uncapped](../results/bridge_risk/uncapped/mlaapde_ledger.csv) | −1.51% | −7.45% | 152 / 28 |

P219 lost to P153 on both metrics at all three deadlines in full GEOFON and uncapped USGS. These are reused development settings. A new model would need to show improvements over the best simple forecast and explain where the added information comes from.
