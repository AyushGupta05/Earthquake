# Choosing one point for a network from two different adjustments

[Design](protocol-49.md) · [Stress design](protocol-50.md) · [Estimator](../experiments/useful_vote.py) · [Prediction](../experiments/vote_station.py) · [Sensitivity implementation](../experiments/vote_curve.py)

## What was learned from the original five

An alert centre needs one number per reading, whereas the [ordered menu](finite-order.md) gives a whole range of choices. The centre does not know whether the **current** event is large. The most reliable historical discriminator we found was an aggregate direction estimated from the **training** earthquakes in each region. It need not be monotone in the fraction of large events.

One installation of this rule, called **P49** in the experiment files, uses the same 15 networks as the pooled baseline. Each emits a discrete probability distribution on magnitude. Three training seeds are averaged per head. The head families and their naming convention come from the older project. See [the station interface](station.md).

* Let \(p\) be the median of the equally pooled distributions, \(e\) the median of the eqdgr head and \(r\) the median of the ordinary free mixture. Quantiles use linear interpolation within the original bins.
* The conservative endpoint \(u\) starts at \(p\). Adjust it by one quarter of the locally balanced move fitted from the waveform, and one quarter of an independently estimated station-family offset. Then round at the label resolution inferred **in training**. The offset is learned by comparing predictions from stations that observed the same training earthquake, including stations at different locations. The held-out event supplies only one prefix. Unknown sites get offset zero. See [direction](local-direction.md) and [offset](site-contraction.md). This endpoint is P45_peer.
* The specialist endpoint \(v\) uses [26 magnitude actions](frontier-certificate.md), including tilted posterior medians and residual fits. Fit a small convex approximation to the price frontier, repair crossed outputs using binary comparisons, then choose the decision maximizing the square of the gain in all-record MAE times the gain in high-label MAE relative to r over adjacent randomized frontier points. Issue the deterministic interpolation of the two selected outputs. The product is evaluated on design risks. The use of a deterministic action can improve it by convexity. This is P36_binary_mean.
* Each endpoint is available at the same deadline. Use \(u+g(v-u)\). No unseen label, future magnitude estimate, station count for the current event, or full waveform normalization enters this calculation. Historical preprocessing has separate [timing limitations](limits.md). The adjustment can lower a prediction.

### Where the coefficient comes from

The archived calibration panels have 24,000 records per fold with known sampling weights. They are sampled from the training data of the neural models. They are separate from the test sequences but **not** separate from backbone training. Let \(D=|e-p|\). The length of the segment from p toward e for which moving reduces absolute error is

\[
 L=\frac{D+|p-y|-|e-y|}{2}.
\]

To see this, traverse the segment. The instantaneous loss changes by −1 per unit of useful movement and +1 thereafter. Thus \(|e-y|-|p-y|=D-2L\). This identity works in either direction, even when the prediction goes past the target. Both a missed target and an overshoot are relevant. In particular this quantity uses **exactly** the high-label difference in endpoint MAE relative to total disagreement. It adds no extra information beyond these two statistics.

Sum weighted lengths over labels at least T and the three training deadlines. Set \(h=\sum wL/\sum wD\) when there is disagreement. Draw two independent length elements from this measure and label each useful or harmful. In expectation the following cost for g only counts pairs with matching answers
\[
 h^2(1-g)^2+2(1-h)^2g^2.
\]
The minimizer is \(g=h^2/(h^2+2(1-h)^2)\). Use zero for no disagreement. There is no random sampling in the encoder or forecast. The pair of draws defines a loss and does not imply the earthquake records are independent.

The exponent and factor of two are **design choices** informed by earlier results. The transfer from one pair of forecasts (p, e) to the other pair (u, v) is a hypothesis. This is a smooth weighting of a disagreement-normalized error contrast. The derivation optimizes a surrogate, with no distribution-free claim for magnitude MAE. The strongest possible method claim needs the [ordering result](finite-order.md), a comparison against simpler blends and a new evaluation.

## Results, measured on the 15 development cells

Below each percentage is the change in MAE relative to r, with negative better. Take the unweighted average across the three deadlines within each catalogue. The vote average is over five training folds, each with a single coefficient shared across deadlines. T is a cutoff on the **label**. Residual tails are a different check.

| Catalogue | T | Average g | Overall | High | Lowest high gain relative to eqdgr, magnitude units |
| --- | ---: | ---: | ---: | ---: | ---: |
| [GEOFON](../results/ledger_geofon_vote.csv) | 7 | .856 | −3.90% | −12.59% | .022044 |
| [Chile](../results/ledger_chile_vote.csv) | 6 | .626 | −3.56% | −40.18% | .061202 |
| [INSTANCE](../results/ledger_instance_vote.csv) | 5 | .373 | −2.89% | −24.55% | .007381 |
| [STEAD](../results/ledger_stead_vote.csv) | 5 | .493 | −2.58% | −23.65% | .069201 |
| [CWA](../results/ledger_cwa_vote.csv) | 5 | .149 | −1.57% | −1.62% | .030293 |

The 15 mean and 15 high changes have the desired signs jointly against r, p and e. This also holds in the independent test-crop replay with the **same historical networks**. It is a preprocessing sensitivity using many of the same signals. The gain in overall MAE over p is only about .000064 on CWA and .000065 in INSTANCE at one second on the archive. The strict CWA one-second gap is smaller again. On the archive, P49 has lower all-record and high-label MAE than the free mixture at every time after averaging the stations within each earthquake first and after removing any one test sequence. Its independently computed worst change in mean absolute error within the worst 1 to 5 percent of residuals is nonpositive in all cells. None of these aggregate comparisons precludes individual harms.

Against r, 13 of 15 cells also meet the Bonferroni upper-endpoint check covering the 30 measurements for one fixed method. This omits selection across methods. Against p or e the evidence is weaker. The alternate high-magnitude Chile subsets fail the overall test in four of six cases and the near-tail group \(T-1\le y<T\) also loses in five archive cells. In the full archive, across the three times, 148,061 high-record comparisons improve and 112,521 worsen by more than \(10^{-7}\). At T there are 7,386 new and 5,137 removed false crossings plus 8,278 new and 3,798 removed true crossings relative to r. These are **record by time counts**, heavily concentrated in Taiwan. They are not event warnings. Anyone who requires unchanged threshold decisions should instead examine [P19_min](coverage-tilt.md).

## Can one fixed coefficient achieve the same signs?

For a fixed component and baseline the evaluation loss on the closed interpolation line is a convex piecewise-linear function of a common g. Each moving record contributes at most one interior kink at \((y-u)/(v-u)\) with derivative jump \(2|v-u|\), times its normalized weight. Adding the jumps and scanning the pieces gives the exact closed interval where the mean difference is nonpositive. For high-label performance we relax a strict inequality to get a *necessary* condition. Intersect these intervals across the three baselines and deadlines. This is a diagnostic using test labels, never a way of fitting g.

| Catalogue | Archive interval | Strict test-crop interval |
| --- | ---: | ---: |
| [GEOFON](../results/vote_geofon_archive_stability.csv) | [.63625, 1] | [.66877, 1] |
| [Chile](../results/vote_chile_archive_stability.csv) | [.26442, 1] | [.26784, 1] |
| [INSTANCE](../results/vote_instance_archive_stability.csv) | [.30666, .31927] | [.30718, .32010] |
| [STEAD](../results/vote_stead_archive_stability.csv) | [.08149, .92317] | [.08141, .92257] |
| [CWA](../results/vote_cwa_archive_stability.csv) | [0, .22259] | [0, .19191] |

The [GEOFON lower bound](../results/vote_geofon_prefix_stability.csv) is set by one-second high MAE against e. The [CWA upper bound](../results/vote_cwa_prefix_stability.csv) is set by one-second overall MAE against p. Even with hindsight no constant g can satisfy these simultaneous criteria on this line. This result depends on the baseline set and these endpoints. **Every** constant g in [0,1] meets the original test against r alone in these data. No argument here establishes that this formula for g is uniquely necessary.

For a different test, let each fold omit one training sequence from the vote calculation, retaining all learned predictors and all test examples. The minimum and maximum votes are attainable. The sum of per-fold convex losses is maximized by choosing one endpoint for each fold, which gives the exact worst result under independent deletions. All 30 endpoints survive relative to r. Against the better of the three comparator errors for each endpoint, 26 survive. In Italy the worst high changes relative to e are +.00769, +.01851 and +.01810. At 1 second the worst overall change relative to p is +.000219. This is a sensitivity of the **vote only** to calibration composition. It is different from deleting a test sequence or refitting a backbone from scratch. See [the full stability tables](../results/vote_instance_prefix_stability.csv).

## Brevity and speed

The production-style entry point is an offline research prototype. It uses no files from the test catalogue and can accept the current station data as arguments. On this Mac, with other experiments running, the 240 timed single-record calls per catalogue had median end-to-end latencies from 54 to 76 ms. The largest observed 95th percentile was 119 ms on GEOFON. This is after model setup and does not include a picker or data delivery. The portable implementation reproduces the precomputed endpoint combination exactly. Batch shape and device differences upstream can produce single-record differences reaching about .0055 magnitude in the checked sample. See [Chile timings](../results/vote_chile_timing.csv) and [GEOFON timings](../results/vote_geofon_timing.csv). The study has no deployment validation.
