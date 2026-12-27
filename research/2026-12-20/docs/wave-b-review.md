# Does constraining the amplitude response help?

27 December 2026 · [Complete B scores](wave-b.md) · [Original rules](wave-protocol.md) · [Completion after the cutoff](wave-completion.md) · [Every reported B readout](../results/wave/reference_b.csv)

**There is no convincing evidence that requiring a positive slope caused the improvement.** The primary fallback reduced overall error in all 15 cases against the expanded MAE tree and both original neural forecasts. It also reduced high-magnitude error in 14. A matched signed model did this in the same cases. All 15 cases reuse historical records. The reserved Chile evaluation stayed closed.

## What the control actually changed

The [encoder](../experiments/wave_network.py) fits three ordered magnitude quantiles jointly at the three deadlines. It receives a single recording at prediction. The median is an offset plus a learned slope times centered log amplitude. The shape, deadline and station context determine the offset, gaps and slope.

- The positive variant uses $2\,\mathrm{sigmoid}(t)$ and the signed variant uses $2\tanh(t)$. Both start with slope one. The initial biases are zero and $\mathrm{atanh}(1/2)$, respectively. The derivatives with respect to the scalar input at initialization are 0.5 and 1.5. This comparison changes optimization geometry along with the admissible range.
- Positivity constrains the direct model when other inputs stay fixed. Changing a physical recording can also alter those inputs. The downstream CatBoost trees are unrestricted. They take the three quantiles and slope alongside the fixed features F.
- A post-score [audit of the sealed training metadata](../results/wave/slopes.csv) found negative signed slopes in all 75 fold-by-time evaluations. There were 75,116 negative entries out of 15,426,087 across all roles, approximately 0.49%. The positive arm had zero. These counts include repeated rows across folds and deadlines, including training roles. They cannot estimate how often a new high earthquake receives a negative slope. They confirm that the control did use the extra freedom.

## Direct comparisons

Each pass requires strictly lower high MAE with no increase in overall MAE against the stated comparison. The deletion check requires the two signs to hold after every individual sequence is omitted. It does not require a fixed margin after deletion.

| Positive D versus | Both / 15 | At least 5% / 15 | Stable / 15 |
|---|---:|---:|---:|
| All three historical forecasts simultaneously | 14 | 7 | 12 |
| Expanded RMSE tree | 12 | 11 | 11 |
| Fixed waveform F with D | 10 | 2 | 10 |
| Signed with D | 2 | 0 | 1 |
| Same features with MAE | 6 | 3 | 6 |
| Same features with RMSE | 3 | 1 | 3 |
| Same features with C | 4 | 0 | 4 |

D averages an ordinary MAE tree, an RMSE tree and a high-weighted MAE tree. C substitutes a second ordinary MAE tree for the weighted fit. D did not pass against all three matched readouts in a single case. The weighted tree alone reached ten material wins but increased overall error in GEOFON at 3 and 5 seconds and STEAD at 1 second. The decision requires one fixed predictor throughout.

Positive and signed D have different errors in every case. Their 14 historical passes, seven material passes and 12 deletion-stable passes coincide case by case. Positive D beats signed D jointly only in GEOFON and INSTANCE at one second. The tail gains are 0.147% and 0.114%, with 95% sequence-resampling intervals of [−0.335%, +0.689%] and [−0.450%, +0.612%]. Only GEOFON holds after all omissions. Signed wins both signs directly in six cases. Comparing the two direct medians gives one win for positive and none that survives every omission.

Relative to F with D, the two protected 5% improvements are INSTANCE at 3 and 5 seconds. The ten wins over F with D leave the contribution of positivity unresolved. The registered representation test requires both controls together. It passes twice, in two catalogues. The screen requires nine cases across at least four.

## One second is the limiting case

At 3 and 5 seconds all ten historical passes survive every sequence omission. At one second four pass and only GEOFON and Taiwan survive every omission. No one-second high gain reaches 5%. Requiring the signs under any set of observed sequence weights in [1, 1.25] leaves 13 of 15. Chile at one second drops out. These sensitivity checks answer different questions.

Giving each event equal weight instead of each recording retains 12 historical passes. In Northern Chile at one second, event-equal high MAE increases from 1.52436 to 1.52615. In GEOFON at one second, event-equal overall MAE increases from 0.47869 to 0.47956. The original STEAD failure persists. Restricting to the earlier quality screen retains the original 14 passes. See the [score definitions](wave-inference.md) and the [full event and quality table](wave-b.md#event-weighting-and-the-quality-screen). These are diagnostics. Recording weights govern the decision.

**STEAD at one second.** Overall MAE falls from 0.29315 to 0.28570. High MAE rises from 0.83045 to 0.86229, a deterioration of 3.83%. The 95% descriptive interval for the high *gain* is [−6.10%, −1.62%]. Even the most favorable individual omission leaves high MAE worse by about 0.0292. Among 456 high sequences, 162 improve and 294 worsen. On high records the mean prediction moves down 0.04205. The mean amount above the true magnitude falls by only 0.00511. The identity $|y-a|=y-a+2(a-y)_+$ gives the observed MAE increase of approximately 0.03184 using unrounded values.

**Threshold consequences.** On STEAD the fallback corrects 34 high misses and creates 125, giving 91 more misses. Across the 15 cases, nine have more missed high recordings and four have more false crossings than the MAE tree. Only Northern Chile at 5 seconds, STEAD at 5 seconds and Taiwan at 1 second pass historically while holding both counts. Threshold crossings refer to magnitude estimates on detected recordings. They cannot establish operational alert performance.

## Reproduction

The [metadata reader](../experiments/wave_slopes.py) uses the standard library and private saved records. It checks their identity against the pre-score B ledger. Run from the study directory with the original states present.

~~~sh
python3 -B -S -m experiments.wave_slopes --seal-b dfd7fda26d60a79c497dd973fb2b4608a1b4e6ba4481493b643f0f8cc376d557 | cmp - results/wave/slopes.csv
~~~

The signs and uncertainty summaries come from the public scores, comparisons and the [sequence calculation](wave-stress.md). All resampling conditions on the fitted forecasts. The counts are descriptive and do not establish a guarantee under distribution shift.
