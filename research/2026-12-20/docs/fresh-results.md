# What survives matching the network budget?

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
