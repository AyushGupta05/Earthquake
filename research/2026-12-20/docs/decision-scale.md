# Supplementary comparison on the two existing larger fits

23 December 2026. This is **exploratory scale analysis**. The [primary protocol](decision-protocol.md) and verdict are fixed. The four chronological results, the GEOFON pilot comparison to CatBoost, both full P248 runs and the 12-score pilot are known. The primary criterion already failed. No choice in this supplement can rescue it. This document fixes a check of the same two procedures on the only two catalogues with all 75 larger P67 primary networks already available. The full-size P274 and Chile full-size ordinary tree comparisons are still unscored.

## What does scale change?

Use the identical P67 evaluation recordings, magnitude thresholds and five test assignments at each deadline. Use all eligible training rows for the larger networks and their ordinary tree comparisons. Preserve the existing independent calibration role and its weights. Use the whole original test assignment including the flagged rows retained in the earlier evaluation. Keep both datasets separate. Do not use the closed Chile test partition.

* In GEOFON the eligible training folds already fit within the pilot cap of 32,768. The waveform width and epoch budget change. The ordinary raw fits should be identical if ordering and roles are unchanged. Check this against the pilot.
* In Chile the eligible training folds are much larger. Model width, epochs and training sample size all change. The check cannot identify the individual effects of these changes.
* Use the stored P251 batch forecasts for A, the quarter step, the ordinary and the unprojected points. Use the identical larger histograms at every deadline to construct B's original 50 inputs. Fit the P266 plain, LDS and DenseWeight controls on the identical training observations. Run P268 and P274 with the original half-gain selector, CPU training recipe and seed $274000+1000k+100j$ for zero-based fold $k$ and duration index $j$. Keep the CRPS, signed and Brier ablations unchanged. Require a replay on one previously evaluated GEOFON pilot assignment before fitting the larger versions. Use the exact same input summaries and 8,192-row evaluation chunks as the original P274.
* Include the original mixture, equal pool, equivariant distance-supervised head and completed 15-mixture control where available. The additional 60 ordinary networks in Chile are incomplete. No further accelerator fitting is part of this comparison. Include the same six CatBoost fits, residual-zero mechanism, empirical choice and two risk-control adaptations as in the pilot. The MLP and waveform adaptation comparisons remain on the pilot. Do not count the larger fits as fresh data.
* Score both MAEs, the other risk statistics and the paired comparisons as in the primary study. Keep the 30-comparison simultaneous limits to aid comparison across scales. Recompute all MAEs and the eight principal paired contrasts per cell with the second implementation. Record any difference from the pilot that changes a sign. Report the same joint decision against the original mixture, pool and expanded CatBoost MAE in each of the six cells, plus A versus the quarter step and B versus CRPS. A comparison that ties on high MAE fails. A single increase in all-record MAE against a named reference rules out universal improvement relative to it.
* Record the proportion of calibration choices using the P274 distribution, and preserve aggregate choices and hashes. The [single-station replay](protocol-275.md) remains separate. No model or choice rule will be replaced in response to any result.

## Reproducing the secondary check

Use the same local input layout as the earlier pilot, P251 primary Chile and matched GEOFON runs. The two larger prediction manifests and the earlier GEOFON pilot manifest are pinned in [the scale runner](../experiments/decision_scale.py). The [source ledger](../results/decision/scale_sources.json) fixes each contributing network and each per-head probability array for the pilot replay and ten larger folds. Check those hashes again on a restart and when scoring. The earlier pilot predictions for each catalogue must be locally available to recompute the comparison columns, including deletion outcomes. Use a new working copy for a rerun and preserve the published scale files elsewhere. The recorded [one-fold check](../results/decision/scale_pilot.json) reports maximum absolute differences from pilot outputs at the individual-record level. Its test fold has already been scored.

~~~sh
python -m experiments.check_freezes
python -m experiments.decision_scale geofon --pilot
python -m experiments.decision_scale geofon
python -m experiments.decision_scale chile
python -m experiments.decision_scale_eval geofon
python -m experiments.decision_scale_eval chile
~~~

The runner accepts disjoint groups of folds using `--folds` and locks each training fold. Verify all five folds before evaluation. The second calculation assembles predictions by raw assignment index, computes both MAEs using compensated summation, and checks paired changes, equal-block averages, deletion extremes and simultaneous upper limits.
