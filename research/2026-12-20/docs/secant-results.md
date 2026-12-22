# Does a loss difference teach the model how to handle rare events?

[Protocol committed before scoring](https://github.com/AyushGupta05/Earthquake/blob/9d99f82f01f3361927f6e5a354b6d1fe47eb0f22/research/2026-12-20/docs/protocol-228.md) · [Derivation](secant.md) · [Learner](../experiments/secant.py) · [Evaluation](../experiments/secant_replay.py)

P228 met the point criterion in **15 of 15** smaller comparisons against three ordinary mixture models. The same was true against 15 ordinary copies, the heterogeneous equal pool, the ordinary decision control and the distance model. It failed the separate question about the new loss weighting. Against [P153](predictable-results.md) there were **zero joint wins** and seven losses. Simply fitting the loss difference at the ordinary cost gave better overall MAE in every smaller comparison.

The learner takes two probability distributions around an initial histogram and calculates the absolute loss of the best decision under each. It predicts the difference of losses across several relative costs for a large miss. That single number estimates how the distribution should change. The final operating point uses estimated agreement between the improvements in both objectives. The data and roles are the same as in the earlier development work. There is no new independent test here.

## Per-catalogue evidence

Each number is a percent change in all-record MAE / high-label MAE versus the three-model mixture. Lower is better. The original unrounded tests require no higher overall MAE and strictly lower high MAE in the same cell.

| Smaller fits | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| [GEOFON M7+](../results/secant_risk/pilot/geofon_ledger.csv) | −3.50 / −15.29 | −4.04 / −21.83 | −4.73 / −24.39 |
| [Chile M6+](../results/secant_risk/pilot/chile_ledger.csv) | −0.85 / −51.22 | −4.13 / −68.58 | −5.81 / −71.33 |
| [INSTANCE M5+](../results/secant_risk/pilot/instance_ledger.csv) | −2.45 / −44.33 | −4.31 / −55.42 | −6.16 / −57.74 |
| [STEAD M5+](../results/secant_risk/pilot/stead_ledger.csv) | −4.27 / −41.88 | −5.82 / −52.73 | −7.18 / −57.52 |
| [CWA M5+](../results/secant_risk/pilot/cwa_ledger.csv) | −2.40 / −9.65 | −2.98 / −10.64 | −3.09 / −11.30 |

* Equal cell weighting gives **−4.11% / −39.59%**. Pooling individual records within each metric gives **−3.90% / −13.22%**. CWA contributes most of the high-label records. Both headline changes survived equal-event weighting and each single-sequence deletion in all 15. The simultaneous descriptive limits passed in 13. The two misses were Chile and CWA at 1 s. A separate band on the largest residuals passed in 11, missing all three INSTANCE cells and STEAD at 5 s.
* Counting each deadline separately, 197,105 high errors decreased and 63,478 increased. There were 48,312 additional false and 34,455 additional true crossings of the high cutoffs. Conditioning on a known arrival and measuring threshold changes does not measure an operational warning system's false-alarm rate.
* The [historical replay](../results/secant_risk/archive) gave 15/15 on both point and event criteria, 15/15 on sequence deletion and 13/15 at simultaneous limits. Equal cell changes were −2.26% / −28.83%. Record pooling gave −1.78% / −8.72%. Against equal pooling, high MAE fell in all 15, while only eight met both conditions. Against P153, there were four joint wins and six joint losses. Historical models may have trained on calibration examples.

## What did the new loss buy?

These [comparisons](../results/secant_risk/pilot) use exactly the same deadlines, reference and thresholds. The last column counts **P228 wins / P228 losses** against the named row on the two objectives. The remainder trade one for the other or tie. Percentages again compare each method with the three ordinary mixtures.

| Smaller fits | Equal cell changes | Pooled changes | Joint wins / losses |
|---|---:|---:|---:|
| P228 | −4.11 / −39.59 | −3.90 / −13.22 | — |
| Initial law with the same menu | −0.53 / −24.09 | −0.39 / −6.35 | 15 / 0 |
| Ordinary cost only | −4.87 / −38.31 | −4.34 / −13.61 | 0 / 7 |
| Equal weighting of relative costs | −4.51 / −39.65 | −4.17 / −13.37 | 0 / 8 |
| Cost ratio 32 only | −3.29 / −38.80 | −3.32 / −12.17 | 12 / 0 |
| One cost at the designed mean | −4.17 / −39.62 | −3.91 / −13.29 | 0 / 6 |
| Probability score | −4.85 / −37.99 | −4.33 / −13.62 | 0 / 6 |
| Earlier P15 probe on the same menu | −4.59 / −38.24 | −4.04 / −12.98 | 3 / 3 |
| Same decisions on the ordinary-cost calibration | −4.75 / −40.42 | −4.23 / −13.66 | 0 / 10 |
| Unshrunk update | −4.42 / −44.12 | −4.58 / −16.87 | 0 / 9 |
| P153 with its original menu | −5.03 / −38.61 | −4.47 / −12.96 | 0 / 7 |

The unshrunk variant reduced high error more in **every** smaller cell. It failed the primary criterion at 1 s on Chile, where overall MAE rose .562%, and in the archive at 1 s on CWA, where it rose .087%. Only six of its smaller cells passed simultaneous limits. It introduced 67,078 false crossings in the smaller comparison. It cannot replace the prespecified method on the basis of a favorable average. The ordinary-cost version at P228's chosen indices did better on both metrics with both averaging conventions. It achieved four joint advantages over P153 in its own decision mode and six at P228's indices.

In the 300 smaller-panel calibration fits including full refits, the first and last price ratios each received mean weight .404. Across those fits the ratio implied by mean price ranged from 5.58 to 16.48. No row was omitted under the prescribed minimum loading for the designed regression. The worst absolute disagreement between scalar and batch issuance was below $1.2\times10^{-14}$ in both panels. Optimization of the bound concentrates weight at the extremes. The fitted regression has estimation noise and the assumed family can be wrong. The design's population motivation does not guarantee better test decisions.

## Other training and time splits

Every P228 row met the point target at all three deadlines against the three mixtures. Changes average the three deadlines. The ordinary-cost comparison trains the correction only at relative cost one and still selects among priced actions.

| Setting | P228 | Ordinary cost | P228 wins over P153 | P228 extra false / true |
|---|---:|---:|---:|---:|
| [Full GEOFON](../results/secant_risk/full) | −3.51 / −19.17 | −5.34 / −20.64 | 0 | 440 / 257 |
| [Corrected California](../results/verified/secant_risk/archive) | −3.39 / −49.92 | −3.52 / −49.59 | 1 | 780 / 377 |
| [Later Japan](../results/secant_risk/time) | −19.46 / −24.43 | −21.38 / −28.40 | 0 | 62 / 296 |
| [Japanese rotation](../results/secant_risk/rotate) | −11.55 / −23.05 | −13.13 / −23.94 | 0 | 501 / 803 |
| [Capped USGS primary](../results/secant_risk/primary) | −4.09 / −6.61 | −4.14 / −7.99 | 1 | 3 / 0 |
| [Enlarged USGS](../results/secant_risk/enlarged) | −4.17 / −6.85 | −4.21 / −7.93 | 1 | 21 / 3 |
| [Uncapped USGS](../results/secant_risk/uncapped) | −2.21 / −6.60 | −2.13 / −4.87 | 0 | 91 / 15 |

The ordinary-cost control beat P153 on both criteria at each deadline in full GEOFON and the capped primary and enlarged USGS sets. It did so at none in uncapped USGS. Several comparisons reuse events. The contrasts do not isolate a causal advantage for a new model. The evidence supports testing **how far to change the ordinary distribution** and **which predictions to reuse** as separate questions.

## Reproduction

After the [preceding comparisons](bridge-results.md) are available use

~~~sh
python -m experiments.secant_replay geofon chile instance stead cwa --scale pilot --study "$STUDY"
python -m experiments.secant_replay geofon chile instance stead cwa --scale archive --study "$STUDY"
~~~

Full GEOFON uses its own tag with scale full. Japan uses knet with time and rotate. USGS uses mlaapde with capped and uncapped. The corrected California root uses ceed_local with archive. The historical spelling of this scale on California identifies the interface to its retrained source models.
