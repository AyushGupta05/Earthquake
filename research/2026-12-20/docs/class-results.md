# A correction that also protects smaller earthquakes

[Plan](protocol-245.md) · [Method](../experiments/class_projection.py) · [Projection solver](../experiments/shortfall_projection.py) · [Earlier results](projected-results.md)

**The full rule passed all 15 comparisons on both development panels** against the original three-network mixture. In each of the 30 cells all-record MAE, high-magnitude MAE and below-threshold MAE fell. Both main gains also held after equal weighting by earthquake, equal weighting by sequence, and removing any single sequence. The mean of the largest p fraction of absolute errors decreased for **every p between .01 and .05**. These additional checks were made on the actual evaluation predictions.

There is a price. We gave up a considerable part of the historical high-label improvement on Taiwan. The one-second result was only a .13% reduction in overall error and a .48% reduction on M5 and higher. Across all 30 comparisons just **24** cleared simultaneous descriptive uncertainty limits. Against the equal pool of 15 networks we won 15/15 on the smaller retraining and only **7/15** historically. [P246](protocol-246.md) takes that stronger reference seriously.

## The idea

Start with the [recording-weighted projection](projected-results.md#method). It tries to keep an estimated high-label correction while preventing larger extreme errors on calibration. Small-earthquake error may still rise if large events improve enough. This happened below M5 in two historical Taiwan tests.

We impose additional comparisons in each of two classes, above or at the threshold, and below. Use two sets of weights inside each class. Keep the original recording weights in one. In the other, give each represented earthquake sequence equal mass, respecting relative weights within that sequence and class. An entirely absent class supplies no constraint. This matters in the capped USGS study.

For any one of these four comparisons let $D_g$ be the weighted sum of changes in absolute loss in sequence g, at the current proposed report. Imagine multiplying each sequence's weight by any number from 1 to R and renormalizing. No possible reweighting can increase that class's MAE exactly when
\[
  \sum_g D_g+(R-1)\sum_g(D_g)_+\le0.
\]
The normalizing denominator is positive and irrelevant for the sign. In the numerator put the entire extra weight on sequences with positive change. This gives the maximum. Equivalently the signed gain must pay for a fraction of the total loss on harmed sequences.

Here $R=1.25$ is an exploratory setting. With a violation, use the maximizing weights to add one signed linear inequality as in the [shortfall solver](projected-results.md#how-to-optimize-a-forecast-with-the-constraint), now at tail mass one. The residual-band constraint still ranges over all three-block mixtures. The new class conditions carry their own population weights. We did not enforce arbitrary simultaneous perturbations of both kinds. Both refer to the calibration predictions, before fitting the final correction on all calibration rows.

This shifts the objective from selecting a single price to deciding which **parts** of an existing candidate to retain. One fitted rule handles all test signals of a fit and deadline. No test outcome, event identity, or subsequent prefix decides which adjustment to make for a new record.

## Outcomes at every deadline

Changes are percentages, all-record / high-magnitude MAE, each relative to the original mixture on the same recordings. The average weights each catalogue equally. Pooled rows combine the sums of absolute errors. Each deadline has 3,882,597 evaluation records including 86,861 high. Of these 82,763 are from Taiwan. Only 103 high records from eight sequences are in Chile. Historical and smaller runs reuse evaluation earthquakes. Historical fits may already have seen calibration observations.

| Smaller retraining | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| [GEOFON M7](../results/class_projection/pilot/geofon_ledger.csv) | −5.71 / −20.04 | −7.30 / −26.44 | −7.53 / −30.37 |
| [Chile M6](../results/class_projection/pilot/chile_ledger.csv) | −1.43 / −28.89 | −4.19 / −65.72 | −6.25 / −71.05 |
| [INSTANCE M5](../results/class_projection/pilot/instance_ledger.csv) | −3.36 / −36.74 | −5.95 / −35.55 | −8.10 / −27.56 |
| [STEAD M5](../results/class_projection/pilot/stead_ledger.csv) | −6.26 / −46.39 | −7.70 / −55.02 | −9.49 / −59.06 |
| [CWA M5](../results/class_projection/pilot/cwa_ledger.csv) | −.97 / −3.34 | −3.25 / −5.87 | −3.97 / −5.90 |
| Average | −3.55 / −27.08 | −5.68 / −37.72 | −7.07 / −38.79 |
| Pooled | −2.88 / −5.66 | −5.12 / −8.70 | −6.59 / −8.70 |

Across deadlines reductions averaged **5.43% overall and 34.53% high**, or **4.77% and 7.52% pooled**. The four cells missing simultaneous limits were Chile at one second, INSTANCE at one and five, and CWA at one. The joint MAE comparison passed 15/15 against the homogeneous 15-network control, 6/15 against P153, and 5/15 against P241.

| Historical models | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| [GEOFON](../results/class_projection/archive/geofon_ledger.csv) | −4.68 / −10.94 | −4.85 / −18.92 | −5.33 / −21.75 |
| [Chile](../results/class_projection/archive/chile_ledger.csv) | −2.29 / −22.16 | −3.27 / −49.50 | −4.78 / −52.80 |
| [INSTANCE](../results/class_projection/archive/instance_ledger.csv) | −1.36 / −8.72 | −2.19 / −18.64 | −2.38 / −16.67 |
| [STEAD](../results/class_projection/archive/stead_ledger.csv) | −2.23 / −17.48 | −2.55 / −26.64 | −2.77 / −29.00 |
| [CWA](../results/class_projection/archive/cwa_ledger.csv) | −.13 / −.48 | −.66 / −1.43 | −1.29 / −2.15 |
| Average | −2.14 / −11.95 | −2.71 / −23.03 | −3.31 / −24.47 |
| Pooled | −1.15 / −1.17 | −1.77 / −2.69 | −2.25 / −3.46 |

Historical reductions averaged **2.72% overall and 19.82% high**, or **1.66% and 2.27% pooled**. The historical margins missing the simultaneous check were Chile and CWA at one second. Against the 15-network equal pool, 14 high MAEs improved but only seven overall MAEs did.

The total of 260,583 high recording–deadline pairs includes many recordings of the same events. On the smaller retraining, 195,909 of those pairs improved and 56,931 worsened. There were 21,298 new false, 15,650 new true, 1,531 lost false and 600 lost true threshold crossings. Historical counts were 187,657 improved and 72,889 worsened, with 4,394 new false and 4,434 new true crossings. Aggregate accuracy offers no assurance that a particular event will improve.

## Which constraints mattered?

All the following passed both main metrics in all 30 original-reference comparisons. Changes here average percentage changes over the 15 cells in a panel. The last two columns give the number across both panels also passing the equal-sequence pair and the continuous residual check separately. [Smaller controls](../results/class_projection/pilot) · [Historical controls](../results/class_projection/archive)

| Variant | Smaller, overall / high | Historical, overall / high | Sequence | Residual |
|---|---:|---:|---:|---:|
| P245 | −5.43 / −34.53 | −2.72 / −19.82 | 30 | 30 |
| No class comparisons | −5.53 / −36.48 | −2.73 / −22.54 | 26 | 30 |
| Fixed weights within class | −5.44 / −34.88 | −2.74 / −21.72 | 29 | 30 |
| Allow twice the weight | −5.02 / −32.26 | −1.55 / −8.93 | 30 | 30 |
| Shift by recording | −5.29 / −33.33 | −2.63 / −18.06 | 30 | 30 |
| Usual class masses alone | −5.44 / −35.51 | −2.73 / −21.76 | 29 | 30 |
| Equal sequence masses alone | −5.53 / −35.44 | −2.73 / −19.90 | 29 | 30 |
| Fixed weights, below only | −5.45 / −35.61 | −2.73 / −21.88 | 29 | 30 |
| Fixed weights, pooled only | −5.48 / −35.76 | −2.72 / −22.36 | 27 | 30 |
| Omit the residual constraint | −5.40 / −39.38 | −2.77 / −24.54 | 30 | 24 |
| Six coefficients | −5.19 / −33.64 | −2.65 / −20.39 | 30 | 30 |

On historical Taiwan at three seconds the equal-sequence all-label MAE climbed by .001886 for the rule without class comparisons and .000433 with fixed class weights. P245 lowered it by .000639. That meets the planned attribution test by a narrow margin. The six-coefficient and recording-shift controls also passed all 30 on both weightings, event counts, removal of one sequence and the residual check. P245 gave higher average gains than both on the smaller panel. Six coefficients did slightly better on historical high magnitudes. A claim that the 12 coefficients or sequence-level perturbations are essential would go beyond these results.

Without class constraints the fit retained an average of 91.14% and 80.76% of the proposed absolute movement. P245 retained 83.72% and 67.24%. Doubling the permitted weight reduced retention to 75.05% and 27.52%. Without the residual constraint the worst increases in mean extreme error were .0712 and .0146 magnitude. This is the clearest reason for the residual comparison.

There were no solver fallbacks across 2,652 fits including controls and the additional studies. The version omitting both class comparisons matched the six saved P243_record MAE and shortfall metrics in all 54 shared cells, including overlapping supplementary subsets. Its predictions were saved here to permit subsequent paired comparisons.

## Other settings

All three deadlines improved both primary MAEs in each setting against the three mixtures. The additional tests overlap, and the two capped USGS rows use identical training. The capped sample has no high label in calibration. The limits below are descriptive and ignore the experiment search.

| Evaluation | Average overall / high | Residual passes | Simultaneous passes |
|---|---:|---:|---:|
| [Full GEOFON](../results/class_projection/full/geofon_ledger.csv) | −5.76 / −21.30 | 3 | 3 |
| [Later Japan](../results/class_projection/time/knet_ledger.csv) | −13.03 / −29.75 | 3 | 3 |
| [Japan rotation](../results/class_projection/rotate/knet_ledger.csv) | −14.70 / −23.85 | 3 | 3 |
| [Capped USGS](../results/class_projection/primary/mlaapde_ledger.csv) | −3.11 / −3.09 | 3 | 1 |
| [Capped fit, larger USGS test](../results/class_projection/enlarged/mlaapde_ledger.csv) | −3.13 / −3.11 | 3 | 2 |
| [Uncapped USGS](../results/class_projection/uncapped/mlaapde_ledger.csv) | −2.13 / −7.73 | 2 | 2 |
| [Corrected California](../results/verified/class_projection/archive/ceed_local_ledger.csv) | −3.76 / −34.19 | 3 | 3 |

On the uncapped USGS test, mean extreme error increased by up to .00332 at one second. The control without class constraints lowered this quantity at every deadline. Calibration feasibility can fail to carry over. Both Japanese tests gave the same results with the recording-weighted method alone. The later Japanese test added 81 false and 337 true crossings.

## Reproduce

After [P243](projected-results.md#reproduce), run `python -m experiments.class_projection` with the same catalogue, scale and study arguments. Use the corrected working directory for California. Each checks table records coefficients, retained fractions, constraint violations, objective bounds and fallback flags. Each other table contains the controls.
