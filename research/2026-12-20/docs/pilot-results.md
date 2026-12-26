# Five catalogues with independently retrained small networks

[Design written before training](protocol-67.md) · [Reproduce the experiment](fresh.md) · [Earlier three-model and catalogue reports](fresh-results.md) · [Historical compact rule](protocol-58.md) · [Station extension](protocol-66.md)

**The compact rule P58 and the station extension P66 both passed the 15 point comparisons.** In each catalogue and at each deadline, both mean absolute error (MAE) over all station records and MAE among those with a high observed magnitude went down relative to the newly trained three-mixture reference. The largest estimate of improvement comes from a very small number of Chilean earthquakes. Taiwan contributes most high-magnitude recordings and much smaller relative gains.

## What changed in this test

We trained 675 half-width neural networks from scratch. In each of the five original sequence folds of each catalogue, a separate fold was reserved for calibration. Up to 32,768 recordings sampled uniformly from the remaining three folds trained the networks for eight epochs. A weighted panel of at most 24,000 recordings from the calibration fold fitted the correction. Every test recording received a forecast. This separates the networks from the data used to choose their correction. The protocol screens training and calibration for duplicates across the existing folds. It uses known catalogue P picks. The [data checks](protocol-67.md) and earlier method development use information from these catalogues, so this is a retrospective robustness check on familiar earthquakes.

Each individual prediction uses one station observed up to the deadline. The 15 heterogeneous networks use three initializations under each of five objectives. **P58** combines a conservatively site-corrected pool with a second forecast selected from tilted medians. Training estimates the fraction of disagreement between heads that helped high labels. **P66** also estimates how well the station network connects different high-magnitude events. It uses this quantity to adjust the fraction and the station correction. All rows for each method use a single rule across the five catalogues. The [P66 design](protocol-66.md) was developed after inspecting historical Taiwan errors and before running these pilots.

## Direct results

Each pair gives **overall MAE / high-magnitude MAE** in local magnitude units, rounded only here. The cutoffs are 7 for GEOFON, 6 for northern Chile and 5 for the others. The reference is the median from three ordinary mixture networks. The pool takes the median after averaging the 15 heterogeneous distributions. Ordinary is the existing squared-residual correction. Comparisons use the unrounded values.

| Catalogue and time | Reference | P58 | P66 | Pool | Ordinary |
|---|---:|---:|---:|---:|---:|
| GEOFON 1 s | 0.5752 / 1.7174 | 0.5469 / 1.4715 | 0.5466 / 1.4716 | 0.5760 / 1.6698 | 0.5700 / 1.6520 |
| GEOFON 3 s | 0.5108 / 1.5264 | 0.4807 / 1.1883 | 0.4803 / 1.1883 | 0.5107 / 1.4765 | 0.5210 / 1.4040 |
| GEOFON 5 s | 0.4834 / 1.4317 | 0.4510 / 1.0514 | 0.4506 / 1.0515 | 0.4802 / 1.3666 | 0.4872 / 1.2505 |
| Chile 1 s | 0.2488 / 2.2679 | 0.2474 / 1.3776 | 0.2482 / 1.3782 | 0.2502 / 2.1032 | 0.2506 / 1.9276 |
| Chile 3 s | 0.2207 / 2.1505 | 0.2118 / 0.6867 | 0.2120 / 0.6875 | 0.2184 / 1.7600 | 0.2190 / 1.6142 |
| Chile 5 s | 0.2182 / 2.1362 | 0.2058 / 0.5897 | 0.2054 / 0.5905 | 0.2152 / 1.6937 | 0.2138 / 1.5179 |
| INSTANCE 1 s | 0.3772 / 1.7739 | 0.3662 / 1.1456 | 0.3660 / 1.1455 | 0.3752 / 1.6605 | 0.3744 / 1.6442 |
| INSTANCE 3 s | 0.3494 / 1.6143 | 0.3331 / 0.9489 | 0.3328 / 0.9489 | 0.3431 / 1.4998 | 0.3445 / 1.4634 |
| INSTANCE 5 s | 0.3371 / 1.5729 | 0.3168 / 0.8588 | 0.3164 / 0.8588 | 0.3284 / 1.4558 | 0.3329 / 1.4609 |
| STEAD 1 s | 0.3208 / 1.3757 | 0.3062 / 0.8207 | 0.3061 / 0.8207 | 0.3215 / 1.2553 | 0.3167 / 1.0793 |
| STEAD 3 s | 0.2838 / 1.2983 | 0.2664 / 0.6433 | 0.2664 / 0.6433 | 0.2792 / 1.1310 | 0.2751 / 0.9146 |
| STEAD 5 s | 0.2699 / 1.2920 | 0.2491 / 0.6008 | 0.2491 / 0.6008 | 0.2633 / 1.1069 | 0.2566 / 0.8674 |
| CWA 1 s | 0.5112 / 1.0944 | 0.5049 / 1.0517 | 0.5012 / 1.0375 | 0.5116 / 1.0952 | 0.5071 / 1.0454 |
| CWA 3 s | 0.4524 / 0.8731 | 0.4438 / 0.8433 | 0.4367 / 0.8187 | 0.4517 / 0.8912 | 0.4473 / 0.8397 |
| CWA 5 s | 0.4339 / 0.8290 | 0.4252 / 0.7945 | 0.4166 / 0.7673 | 0.4341 / 0.8445 | 0.4272 / 0.7920 |

For the complete estimates, uncertainty and ablations see [GEOFON](../results/fresh/pilot/matched/geofon_ledger.csv), [Chile](../results/fresh/pilot/matched/chile_ledger.csv), [INSTANCE](../results/fresh/pilot/matched/instance_ledger.csv), [STEAD](../results/fresh/pilot/matched/stead_ledger.csv) and [CWA](../results/fresh/pilot/matched/cwa_ledger.csv). The [same folder](../results/fresh/pilot/matched) includes training hashes, splits, decision parameters, paired comparisons and single-station checks.

## How much did it help?

The first four lines average the **percentage change in each comparison**, giving each catalogue equal weight within each deadline. The last line computes a ratio of total errors over all recordings and deadlines. These answer different questions.

| Average | P58 overall | P58 high | P66 overall | P66 high |
|---|---:|---:|---:|---:|
| 1 second | −2.84% | −26.65% | −2.94% | −26.90% |
| 3 seconds | −4.53% | −37.06% | −4.86% | −37.62% |
| 5 seconds | −5.62% | −40.40% | −6.09% | −41.05% |
| Equal weight across 15 | **−4.33%** | **−34.70%** | **−4.63%** | **−35.19%** |
| Pooled by recording | −3.61% | −6.60% | −4.18% | −8.78% |

Each deadline covers 3,882,597 records. The 86,861 high records correspond to 1,128 catalogue events in 624 sequences when summing within catalogues. Cross-catalogue matches can exist. CWA alone supplies 82,763 of these records. In CWA, P58 gains 3.82% and P66 gains 6.29% on high labels. In Chile they gain about 60%, but the 103 high records represent only 12 events in eight sequences. The smaller networks have high baseline errors. Using the historical full-size networks with strict prefixes gave P58 improvements of 2.82% overall and 20.74% high. A direct comparison of these percentages cannot identify the effect of training budget.

## Controls that matter for a paper

P66 passed all 15 comparisons separately against the three original mixture copies, fifteen homogeneous copies, the equally pooled heterogeneous networks, the equivariant distance head, the mixture distance head and the ordinary correction. P58 passed against the first five. It lost on high-label MAE to the ordinary correction in all three Taiwan comparisons. P66 improved on P58 on both point criteria in nine cells. P58 improved on P66 in two. Four involved a tradeoff.

| Rule | Point passes vs reference | Overall change | High change | Event-weighted passes | Passes after any one sequence deletion |
|---|---:|---:|---:|---:|---:|
| P58 | 15 | −4.33% | −34.70% | 13 | 15 |
| P66 | 15 | −4.63% | −35.19% | 14 | 14 |
| Tilted endpoint alone | 15 | −4.59% | −35.88% | 15 | 15 |
| P66 fraction without extra site shift | 15 | −4.48% | −35.18% | 15 | 15 |
| P66 preserving the reference threshold | 15 | −4.65% | −32.30% | 15 | 15 |

**The most serious challenge to the mechanism is the tilted endpoint alone.** It improved on P58 in 14 of these 15 pilots and beat all six reference methods in every pilot cell. It gained less reliably on the strict historical replay, where it passed only seven comparisons against the equal pool. There the fixed half step passed eleven against the pool and P58 passed all fifteen. The claim that the adaptive fraction is necessary for both regimes is unproven. In the retraining pilots, using only the anchor or a half step each passed all 15 against the basic three-mixture reference. The unwarped variant passed 13, the 15 ordinary mixture copies passed ten and the heterogeneous pool passed nine. A paper should report all these controls.

## Limits of the positive result

* **Individual harms.** Across 260,583 high record–deadline pairs, P58 improved 169,097 and worsened 91,485 by more than 10⁻⁷. P66 improved 177,035 and worsened 83,548. The largest individual increases were about 0.619 and 0.691 magnitude units. These are paired observations with repetition across deadlines.
* **Crossings.** P58 added 19,169 false and 15,407 true threshold crossings, while removing 3,885 false and 2,535 true ones. P66 added 26,204 false and 21,785 true crossings and removed 5,042 false and 3,022 true ones. These are changes in whether a single-station point estimate reaches the catalogue high cutoff. Operational warning counts require an alert system and continuous streams. The P66 threshold-preserving control changed none of these decisions by construction but still worsened 82,894 high errors.
* **Alternative weights.** Both rules reduced non-high, near-cutoff (T−1 to below T), M4+ and T+1 MAE in every comparison. Equal event weighting reverses the all-record improvement for P58 at 3 and 5 seconds in Taiwan, by 0.00054 and 0.00207. For P66 it reverses at 1 second in Chile by about 0.000003, where the maximum all-record change after removing a sequence was +0.000042. Both rules pass all 15 when flagged test records are excluded, leaving 3,880,118 recordings per deadline.
* **Statistical uncertainty.** P58 cleared both conservative family upper limits in 13 of 15 cases, missing Chile and Taiwan at 1 second. P66 cleared 12, also missing Taiwan at 3 seconds. These are conditional paired sequence diagnostics. They do not include training variability, development selection or dependencies outside the sequence labels.
* **Worst prediction errors.** Both reduced the average of the worst 5% of residuals in all 15 comparisons. Across the full 95–99% range, P58 passed 12 and P66 passed 13. P58 increased the worst 1% mean in Italy at 3 and 5 seconds by 0.00848 and 0.03779 and in Taiwan at 5 seconds by 0.00325. P66 failed in those two Italian cases. An observed large magnitude and a large residual define distinct subsets.
* **Replay.** An independent recomputation from the saved arrays checked 4,485 numeric entries across 23 alternatives, including errors, crossings, event means and deletion maxima. The largest absolute discrepancy was below 7 × 10⁻¹⁵. Replaying 1,200 single-station cases gave a largest deviation from batch inference of about 0.003354 magnitude units. Median elapsed times were 19.9, 22.9 and 26.1 ms in this Mac check with models loaded. This does not bound live latency.

The [chronological external evaluation](japan.md) failed the primary test. The specified full-size retraining is separate. The point wins alone cannot establish transportability to a future large earthquake.
