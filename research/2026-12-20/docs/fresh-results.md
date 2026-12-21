# What survives matching the network budget?

## Three networks per method

[P69](protocol-69.md) fixes one network under each of three likelihoods. The comparator has the same three initializations, each using the ordinary mixture likelihood. There are also comparisons with a pooled median of the **same three** networks and a correction fitted to the homogeneous networks. Among the first four historical catalogues, every permutation of the three initialization indices passed both point criteria against the historical mixture at each deadline. This is sensitivity to initialization assignments within the available models. The six permutations share trained networks.

For the designated assignment, the following are paired differences in MAE in magnitude units, averaged over recordings. The two entries in each cell are overall and large-label changes. Negative values improve.

| Catalogue and comparison | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| GEOFON vs mix | −.014343 / −.160834 | −.011622 / −.174143 | −.011821 / −.190962 |
| Chile vs mix | −.003278 / −.366861 | −.004100 / −.365033 | −.005163 / −.432229 |
| INSTANCE vs mix | −.003567 / −.179517 | −.004707 / −.209891 | −.006280 / −.215854 |
| STEAD vs mix | −.001876 / −.163163 | −.002313 / −.171283 | −.002356 / −.175973 |
| GEOFON vs pool | −.020577 / −.103045 | −.013772 / −.112913 | −.013702 / −.153539 |
| Chile vs pool | **+.000007** / −.380674 | −.000041 / −.185254 | −.000276 / −.206994 |
| INSTANCE vs pool | **+.000069** / −.142185 | −.000342 / −.126085 | −.000732 / −.106878 |
| STEAD vs pool | **+.000060** / −.148166 | −.000206 / −.127368 | −.000252 / −.123148 |

Mean changes relative to mix were −2.07% overall and −26.04% for high labels over these 12 comparisons. The designated rule passed 12 vs the corrected homogeneous comparator, 10 vs eqdgr and 9 vs the equal pool. Tiny positive changes still fail the stipulated criterion. The method made 2,055 of 12,294 high-label predictions worse. It also introduced 2,164 additional false M4 crossings and lost 18 true ones, before netting out any improvements. The [archive tables](../results/three/archive) contain the detailed comparisons. Historical evaluation reuses neural training cases for calibration. The [stability check](stability.md) addresses per-window numerical sensitivity separately.

## Independent training and calibration inside each GEOFON fold

The [P67 pilot](protocol-67.md) reran all network fits with calibration sequences excluded from neural training. Each test sequence is held out from both operations for its prediction. The pilot uses small models, training caps and fewer epochs. It reuses a previously explored historical dataset. It is a check on the fitting protocol and does not establish prospective generalization.

| P58 difference | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| vs mix | −.028298 / −.245952 | −.030114 / −.338087 | −.032337 / −.380244 |
| vs 15 ordinary mixtures | −.023697 / −.241983 | −.027253 / −.331827 | −.028336 / −.358179 |
| vs equal pool | −.029059 / −.198358 | −.030062 / −.288208 | −.029118 / −.315197 |

The point criterion also held at all three deadlines against the ordinary correction and both distance-supervised references. Compared to mix, 175 of 1,686 high-label record and deadline pairs worsened, and there were 301 new false M4 crossings. Inspect [training sets](../results/fresh/pilot/matched/geofon_splits.csv), [paired results](../results/fresh/pilot/matched/geofon_paired.csv), [harm counts](../results/fresh/pilot/matched/geofon_ledger.csv) and the [reproduction instructions](fresh.md).
