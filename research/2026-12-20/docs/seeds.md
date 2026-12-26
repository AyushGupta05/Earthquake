# Does a different set of seeds change the three-network result?

[P111 design](protocol-111.md) · [Numerical check](protocol-112.md) · [Model budgets](constant-control.md)

ABE uses two ordinary mixture networks and one distance-supervised equivariant network. A, the first mixture, is also the reference inside the adjustment. The two mixtures trade roles when A and B are exchanged. The vector of seed positions 012 was fixed before this test. All six ordered assignments use three neural networks at inference. The three ordinary networks used as the benchmark are a separate computation.

## Historical replays

Each number counts assignments out of six which reduced high-label MAE and did not raise overall MAE. The columns are in time order at 1, 3 and 5 seconds. They are repeated analyses of the same observations. None is an independent earthquake sample.

| Dataset | Three ordinary mixtures | Own probability pool | Mean of own medians | Corrected five-member ABCDE |
|---|---:|---:|---:|---:|
| [GEOFON](../results/seeds/archive/geofon_seeds.csv) | 6 / 6 / 6 | 6 / 6 / 6 | 6 / 6 / 6 | 0 / 0 / 0 |
| [Chile](../results/seeds/archive/chile_seeds.csv) | 6 / 6 / 6 | 3 / 6 / 6 | 6 / 6 / 6 | 0 / 0 / 0 |
| [INSTANCE](../results/seeds/archive/instance_seeds.csv) | 6 / 6 / 6 | 6 / 6 / 6 | 6 / 6 / 6 | 0 / 0 / 0 |
| [STEAD](../results/seeds/archive/stead_seeds.csv) | 6 / 6 / 6 | 0 / 6 / 6 | 6 / 6 / 6 | 0 / 0 / 0 |
| [CWA](../results/seeds/archive/cwa_seeds.csv) | 6 / 6 / 6 | 0 / 6 / 6 | 6 / 6 / 6 | 0 / 0 / 0 |

The Chile 1 s result depends on which question is asked. At worst overall MAE decreased by .002249 relative to the historical three mixtures. Against the assignment's own pool, the worst difference was **+.000023**. High-label MAE improved in all six cases. No assignment passed the paired criterion against the more expensive corrected five. Failure on a joint test does not imply the comparator wins both endpoints.

## One station versus a batch

[P112](protocol-112.md) picked the largest recorded singleton discrepancy in each fold and deadline from a prespecified random sample of 16. It reconstructed all 30 selected cases. The comparison includes CPU versus Mac acceleration, arithmetic differences and batch size together. It cannot isolate them from one another.

* In [GEOFON](../results/seeds/archive/geofon_precision.csv) at 5 s one tree took a different branch. A maximum member-bin discrepancy below one millionth produced a .09085 change in the forest coefficient and a .020395 change in the final estimate. Holding either coefficient fixed left about one millionth of prediction difference. This identifies an amplifier.
* Averaging the tree over small coordinate perturbations reduced that gap to .000079. But it moved at least one forecast by .01339 and produced new differences where paths had previously agreed. Original errors and alarms have been left unchanged in the main tables.
* In [Chile](../results/seeds/archive/chile_precision.csv), using identical coefficients almost eliminated the 1 and 3 s maxima. At 5 s the maximum remained .000570 even with the same coefficient. One numerical mechanism cannot explain all discrepancies.

These estimates are diagnostics on selected examples. The code does not establish a uniform error bound, nor has the smoothing variant been validated as a better predictor.
For [INSTANCE](../results/seeds/archive/instance_precision.csv), the maximum prediction difference was .002250, compared with at most .00000088 in a member probability. The maximum difference under smoothing was .0000083 on the selected rows. As in GEOFON, this does not establish an accuracy benefit.
In [STEAD](../results/seeds/archive/stead_precision.csv), the largest selected prediction gap was .001108. The largest tree coefficient change was .05913 and smoothing left a maximum prediction gap of about .000022. At 1 s, all six assignments passed against the three ordinary mixtures. All six lost on overall MAE against their own pool, with a worst rise of .000135. The gain in high-label accuracy persisted.
[CWA](../results/seeds/archive/cwa_precision.csv) had a maximum selected forecast discrepancy under .00000013. Against the same three members pooled, all six corrected assignments increased overall MAE at 1 s. The largest rise was .000162. The worst high-label change was still favorable at −.011766. Against the three ordinary mixtures all 90 assignment, catalogue and deadline comparisons succeeded. Against their own pool the count was 75/90. These permutations share the target earthquakes, the same six trained networks and much of the fitting procedure.
## Smaller retraining runs

All six assignments passed both endpoints at each deadline in [GEOFON](../results/seeds/pilot/geofon_seeds.csv) and [Chile](../results/seeds/pilot/chile_seeds.csv) against each of the three ordinary mixtures pooled together, the assignment's own pool and the mean of its own medians. In Chile the smallest ordinary improvement at one second versus the original three was .001104. The smallest high-label improvement was 1.004333. These are new network fits on development catalogues with many fewer training examples than in the archive. The forecasts share events, and the large gain in Chile is relative to a particularly inaccurate pilot baseline.
## Completed pilots and a change of catalogue

All three additional retraining pilots are complete. [INSTANCE](../results/seeds/pilot/instance_seeds.csv), [STEAD](../results/seeds/pilot/stead_seeds.csv) and [CWA](../results/seeds/pilot/cwa_seeds.csv) also passed all 18 assignment–deadline comparisons **per dataset** against the original mixture, each assignment's own pooled probabilities and the mean of its three medians. Pooled across the five catalogues that is 90/90 in each of the three comparisons. The fixed 012 configuration and the reversal of its two free seeds passed all 15 event-weighted comparisons as well. The other four passed 12 each. All six assignments survived every one-sequence deletion on the original recording-weighted comparison. In Taiwan the smallest gain over the original mixture was .003338 overall and .033197 on M5+ across the assignments and deadlines. This is where an apparently impressive average across catalogues can be misleading.

The maximum sampled discrepancies between single-record and batch estimates in the smaller runs were .00000081 in GEOFON, .00571 in Chile, .00000091 in Italy, .00683 in STEAD and .00000015 in Taiwan, rounded up. These are diagnostic cases, not limits on other forecasts. See [Taiwan measurements](../results/seeds/pilot/cwa_precision.csv) and the corresponding tables for the other datasets.

Japan illustrates a failure of transfer. In the [chronological comparison](../results/reduced/time/knet_seeds.csv) all six assignments improved both errors on their own pools and their own simple means at all three deadlines. Only S120 and S210 managed that against the original mixture, both at 5 s. The [012 decision](../results/reduced/time/knet_ledger.csv) missed all three on M6+ MAE. [P146](protocol-146.md) was devised after seeing P58 fail on Japan. The three-network results there are a diagnosis of the same shift. The [joint summary](three-networks.md) gives the underlying errors, failure counts and comparison with using all 15 networks.
In the [full GEOFON test](../results/seeds/full/geofon_seeds.csv), all 18 assignment and deadline pairs passed against the three mixtures and against their own pools. The largest discrepancy in the [precision checks](../results/seeds/full/geofon_precision.csv) was below .0000011. The same 18/18 point counts held on the [USGS primary sample](../results/reduced/primary/mlaapde_seeds.csv). All six ABE decisions there fell back to their anchors when the high calibration set was empty.
