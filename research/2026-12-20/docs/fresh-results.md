# What survives matching the network budget?

**[The complete 15-network pilot](pilot-results.md)** supersedes the interim totals below. [Three-network summary](three-networks.md) compares the two three-member designs and the later test in Japan.

## Final five-catalogue totals

The designated three-likelihood comparison P69 passed all 15 strict historical trials and 14 of 15 independent-training pilots. In the final [Taiwan pilot](../results/three/pilot/cwa_ledger.csv) its all-record changes at 1, 3 and 5 seconds were −.003482, −.003425 and −.002284. High-label changes were −.048782, −.030665 and −.032002. All three passes disappeared with equal event weights in Taiwan. Across the five pilots the original three-likelihood design passed 84 of 90 assignment comparisons. The miss at 1 s in Chile occurred with all six assignments.

Keeping **two free mixtures and one distance-supervised equivariant member** instead gave 90 of 90 point passes across the five pilots, compared with the same historical type of three-mixture reference. The [individual harms](three-networks.md#what-is-driving-the-result) and the [Japan failure](three-networks.md#what-survives-a-different-information-budget) remain. The interim results below preserve the sequence of development.

## Three networks per method

[P69](protocol-69.md) fixes one network under each of three likelihoods. The comparator has the same three initializations, each using the ordinary mixture likelihood. There are also comparisons with a pooled median of the **same three** networks and a correction fitted to the homogeneous networks. Across the five historical catalogues, every permutation of the three initialization indices passed both point criteria against the historical mixture at each deadline. This is sensitivity to initialization assignments within the available models. The six permutations share trained networks.

For the designated assignment, the following are paired differences in MAE in magnitude units, averaged over recordings. The two entries in each cell are overall and large-label changes. Negative values improve.

| Catalogue and comparison | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| GEOFON vs mix | −.014343 / −.160834 | −.011622 / −.174143 | −.011821 / −.190962 |
| Chile vs mix | −.003278 / −.366861 | −.004100 / −.365033 | −.005163 / −.432229 |
| INSTANCE vs mix | −.003567 / −.179517 | −.004707 / −.209891 | −.006280 / −.215854 |
| STEAD vs mix | −.001876 / −.163163 | −.002313 / −.171283 | −.002356 / −.175973 |
| CWA vs mix | −.000983 / −.006535 | −.002186 / −.006756 | −.003212 / −.008533 |
| GEOFON vs pool | −.020577 / −.103045 | −.013772 / −.112913 | −.013702 / −.153539 |
| Chile vs pool | **+.000007** / −.380674 | −.000041 / −.185254 | −.000276 / −.206994 |
| INSTANCE vs pool | **+.000069** / −.142185 | −.000342 / −.126085 | −.000732 / −.106878 |
| STEAD vs pool | **+.000060** / −.148166 | −.000206 / −.127368 | −.000252 / −.123148 |
| CWA vs pool | **+.000101** / −.015134 | −.000076 / −.014507 | −.000104 / −.014458 |

Mean changes relative to mix were −1.79% overall and −21.06% for high labels over these 15 comparisons. The designated rule passed 12 vs the corrected homogeneous comparator, 13 vs eqdgr and 11 vs the equal pool. Tiny positive changes still fail the stipulated criterion. The method made 118,946 of 260,583 high-label predictions worse by more than the ledger tolerance of 0.0000001. It also introduced 11,632 additional false crossings of the catalogue-specific large-label thresholds and lost 5,774 true ones, before netting out any improvements. The [archive tables](../results/three/archive) contain the detailed comparisons. Historical evaluation reuses neural training cases for calibration. The [stability check](stability.md) addresses per-window numerical sensitivity separately.

## Independent training and calibration inside each GEOFON fold

The [P67 pilot](protocol-67.md) reran all network fits with calibration sequences excluded from neural training. Each test sequence is held out from both operations for its prediction. The pilot uses small models, training caps and fewer epochs. It reuses a previously explored historical dataset. It is a check on the fitting protocol and does not establish prospective generalization.

| P58 difference | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| vs mix | −.028298 / −.245952 | −.030114 / −.338087 | −.032337 / −.380244 |
| vs 15 ordinary mixtures | −.023697 / −.241983 | −.027253 / −.331827 | −.028336 / −.358179 |
| vs equal pool | −.029059 / −.198358 | −.030062 / −.288208 | −.029118 / −.315197 |

The point criterion also held at all three deadlines against the ordinary correction and both distance-supervised references. Compared to mix, 175 of 1,686 high-label record and deadline pairs worsened, and there were 301 new false crossings at M7. Inspect [training sets](../results/fresh/pilot/matched/geofon_splits.csv), [paired results](../results/fresh/pilot/matched/geofon_paired.csv), [harm counts](../results/fresh/pilot/matched/geofon_ledger.csv) and the [reproduction instructions](fresh.md).
The [three-network GEOFON pilot](../results/three/pilot/geofon_ledger.csv) also passed at every deadline for all six assignments against mix. The designated assignment averaged −5.13% overall and −23.71% for high labels. The absolute pairs were −.025002 / −.284883, −.027212 / −.380166 and −.027679 / −.424200. There were 193 high-label increases above tolerance and 450 new false M7 crossings.

## Correction to the fourth deposit

The text in commit 0081e604 described two counts as M4. For the first four historical sets the 2,164 additional false and 18 lost true crossings used the catalogue-specific large-label thresholds. At an exact M4 cutoff on labels and forecasts the corresponding counts are 6,322 and 3,282. At 3.95 on forecasts and M4 on labels they are 6,662 and 3,466. In the 15-network GEOFON pilot 301 additional false crossings are for M7. There were 623 additional false crossings at M4, or 605 with 3.95 on forecasts. This was a prose error. [Independent recounts and protections](boundaries.md) checked both columns of the existing tables and added separate M4 tables. No MAE values changed.
## Fresh Chile training with a disjoint calibration fold

The [P67 reduced pilot](fresh.md) tests the same examples with retrained networks, a smaller training budget and a separate calibration fold. Chile contributes 505,666 recordings, including 103 M6+ records from just 12 events in eight sequences. Each entry is change in overall MAE followed by change in high-label MAE relative to the newly trained three-mixture baseline. Negative is better.

| Budget and rule | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| 3, P69 | **+.002751** / −.871380 | −.001971 / −1.453085 | −.002777 / −1.482122 |
| 3, P78 | **+.002951** / −.556438 | −.001529 / −1.240882 | −.002777 / −1.482122 |
| 3, P82 | **+.002805** / −.625356 | −.001615 / −1.356701 | −.002824 / −1.452003 |
| 15 mixtures | −.000533 / **+.050212** | −.000634 / −.006516 | −.000867 / **+.007363** |
| 15, P58 | −.001411 / −.890263 | −.008905 / −1.463804 | −.012438 / −1.546513 |
| 15, P66 | −.000628 / −.889746 | −.008727 / −1.463069 | −.012764 / −1.545713 |
| 15, P78 | −.001729 / −.543721 | −.008589 / −1.261859 | −.012438 / −1.546513 |
| 15, P82 | −.001750 / −.618744 | −.008633 / −1.367051 | −.012443 / −1.524709 |

**The three-network result does not fully reproduce.** All six assignments of P69 failed at 1 s and passed at 3 and 5 s. Its own equal pool already had an overall MAE increase of .007506 for the designated assignment at 1 s. Correction reduced that increase to .002751. Applying the compact correction to the three ordinary mixtures instead passed all three, with smaller high-label gains. That homogeneous variant passed only eight of 15 original comparisons in historical replay.

**The 15-network test passed.** Both P58 and P66 improved the two errors at all three deadlines against mix, mixdgr, eqdgr, the heterogeneous median pool, ordinary aggregation and 15 free mixtures. Relative to mix, P58 reduced overall error by 0.57%, 4.03% and 5.70% and high-label error by 39.25%, 68.07% and 72.39%. The family-adjusted upper bounds missed at 1 s. P82 improved on P78 at 1 and 3 s but lost .021804 high-label MAE at 5 s. Against P58, P82 gave up high-label accuracy at all three deadlines. This comparison argues for keeping the unmodified compact rule in the larger budget test.

The large reductions reflect the difficulty of this pilot's trained baseline. They cannot be extrapolated to new earthquakes, other training budgets or operational performance. The 15-network and three-network predictions use different banks, so attributing all of their difference to the number of models would be misleading.

[Matched pilot](../results/fresh/pilot/matched/chile_ledger.csv) · [Three members](../results/three/pilot/chile_ledger.csv) · [Assignments](../results/three/pilot/chile_seeds.csv) · [P82 at 15](../results/deadline/pilot/chile_controls.csv) · [P82 at three](../results/deadline/three-pilot/chile_controls.csv)
## Fresh INSTANCE training

The [small retraining run](protocol-67.md) used five outer folds, each with 27 newly fitted networks including the cost controls. All 1,159,249 records received out-of-fold predictions. The M5+ subset has 1,757 records, 31 events and **11 sequence groups**. Two outer folds have just one high sequence each. A score change on these data is weak evidence about earthquakes in a different time period.

| Deadline | Overall, mix | Overall, P58 | M5+, mix | M5+, P58 | Overall change | M5+ change |
|---:|---:|---:|---:|---:|---:|---:|
| 1 s | .377238 | .366212 | 1.773857 | 1.145578 | −2.92% | −35.42% |
| 3 s | .349448 | .333124 | 1.614298 | .948883 | −4.67% | −41.22% |
| 5 s | .337091 | .316758 | 1.572877 | .858850 | −6.03% | −45.40% |

P58 passed against the free mixture, fifteen free mixtures, the equal heterogeneous pool, the ordinary correction, mixdgr and eqdgr separately at all three deadlines. The paired family check against the original mixture also passed all three. With 16 single-station examples from each fold the maximum absolute difference from batch P58 was .003354 at 5 s. This sample is a numerical audit. It does not establish identical output under arbitrary devices or batch sizes.

**The largest residuals deserve a separate test.** The 99% CVaR of absolute error, the average of the worst one percent with fractional boundary weighting, changed by −.02290, +.00848 and +.03779 at 1, 3 and 5 s. The M5+ average improved throughout. Nevertheless 122, 90 and 58 individual M5+ records respectively got worse and 1,226, 1,343 and 1,535 false M5 threshold crossings were added. The fixed P58 control and the [coverage-constrained P98](continuum-results.md) passed the full 95–99% residual band as well as the two original comparisons. In exchange the average M5+ reductions in Italy were 19.58% and 11.55% respectively, compared with 40.68% for P58. P98 also protects individual high labels by construction.

Across these first three retraining pilots P58 passed nine of nine ordinary comparisons against each of the six controls. Relative to the three-member free mixture, it reduced overall MAE by 4.60% and high-label MAE by 40.53% on average. It passed nine of nine multiplicity-profile and leave-one-sequence tests, seven of nine residual-band checks and eight of nine family checks. This subset does not establish a five-catalogue result. These fits use smaller models and only a sample of training records. The same development earthquakes have been evaluated repeatedly.

[Ledger](../results/fresh/pilot/matched/instance_ledger.csv) · [Paired comparisons](../results/fresh/pilot/matched/instance_paired.csv) · [Fit inventory](../results/fresh/pilot/matched/instance_network.csv) · [Single-station checks](../results/fresh/pilot/matched/instance_station.csv)

## Fresh STEAD training

Across **996,894** held-out recordings, the 1,676 M5+ records come from 718 earthquakes in 456 sequences. All 135 fits finished. Entries are computed using the same smaller training budget and disjoint calibration as in the other pilots. The protected variant is [P95 with threshold locks](scale-results.md) using the same fifteen members.

| Time | Overall MAE, mixture → P58 | M5+ MAE, mixture → P58 | Change in both MAEs for locked P95 |
|---|---:|---:|---:|
| 1 s | .32076 → .30615 | 1.37573 → .82069 | −2.37% / −25.47% |
| 3 s | .28378 → .26642 | 1.29831 → .64326 | −3.16% / −32.34% |
| 5 s | .26990 → .24914 | 1.29203 → .60075 | −4.10% / −33.15% |

P58 passed against the ordinary three mixtures, fifteen ordinary mixtures, the heterogeneous pool, ordinary correction, mixdgr and eqdgr separately at 1, 3 and 5 s. The simple heterogeneous pool itself increased overall MAE by .00078 at 1 s. The largest sample discrepancy between a CPU singleton and a P58 batch was .000723 at 3 s. P58 raised 205 individual high-label errors across the three deadlines and added 3,688 false M5 crossings. Locked P95 changed no decisions at the four protected thresholds and raised no individual high-label error. Both rules passed the residual-band, family and event diagnostics at all three deadlines in STEAD.

Across the **first four pilots** P58 passed all 12 comparisons against each of the six controls. Changes against the ordinary three averaged −4.98% overall and −42.42% high. Event, exposure and deletion diagnostics passed 12, the residual band 10 and the family check 11. There were 660 individually harmed high observations and 8,990 new false high-threshold crossings. The P66 alternative achieved similar averages, −5.00% and −42.42%, but its event, exposure and deletion checks each dropped to 11. These counts and comparisons remain separate from full-sized retraining.

[Ledger](../results/fresh/pilot/matched/stead_ledger.csv) · [Network runs](../results/fresh/pilot/matched/stead_network.csv) · [Single-station checks](../results/fresh/pilot/matched/stead_station.csv) · [P95](../results/scales/15/pilot/stead_ledger.csv) · [P98](../results/scale_coverage/15/pilot/stead_ledger.csv) · [P103](../results/allowance/15/pilot/stead_ledger.csv)
