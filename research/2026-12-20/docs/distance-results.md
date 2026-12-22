# The added distance loss has a strong base comparison and a weak ablation

[Plan](https://github.com/AyushGupta05/Earthquake/blob/10634dd3d3acf113ce66ec69b04a96c708834f31/research/2026-12-20/docs/protocol-274.md) · [Losses](../experiments/distance_score.py) · [Fit](../experiments/distance_fit.py) · [Evaluation](../experiments/distance_evaluation.py) · [Tables](../results/distance_score)

P274 reduced both errors against each neural reference in **15/15 smaller earthquake cells**. Its rare-target error fell 44.04% versus the three ordinary networks on an equal-cell average. Yet all twelve losses passed those 15 tests. With plain CRPS and otherwise identical training and selection, P274 directly improved both metrics only **4/15** times. These are development results on the same recordings as earlier work.

## What happens at each deadline

The two percentages in a cell are changes in **overall / high MAE** relative to the original three mixture networks. Negative is favorable. The high subset uses actual label thresholds.

| Catalogue | 1 second | 3 seconds | 5 seconds |
|---|---:|---:|---:|
| GEOFON M7+ | −1.89 / −21.35 | −6.68 / −28.75 | −8.98 / −37.45 |
| Chile M6+ | −3.54 / −39.52 | −6.13 / −58.87 | −7.34 / −69.79 |
| INSTANCE M5+ | −1.61 / −51.94 | −2.82 / −57.90 | −5.08 / −66.28 |
| STEAD M5+ | −7.02 / −55.71 | −5.09 / −67.82 | −7.20 / −69.18 |
| Taiwan CWA M5+ | −2.84 / −11.79 | −4.62 / −11.76 | −5.39 / −12.52 |

Mean changes were −5.08% overall and −44.04% high against the mixture and −4.36% and −40.75% against the pool. Pooling records across catalogues instead gives −4.48% / −15.29% and −3.74% / −15.72% respectively. Taiwan accounts for 82,763 of 86,861 high recordings at each deadline. Below-cutoff MAE fell in every cell against each neural reference.

Both neural comparisons still passed in all 15 cells with equal event weights and after deleting any single sequence. The earlier descriptive one-sided simultaneous limits passed 11 cells against the mixture and eight against the pool. When requiring both MAEs to pass against both neural forecasts and all three original boosted trees, the point count was **9/15**, event count nine, sequence deletion count six and simultaneous count three. The nine are Chile, INSTANCE and STEAD at every deadline. P274's overall error exceeded plain boosting by 10.98% on GEOFON on average. High error exceeded DenseWeight by 15.84% on Taiwan.

## What the loss contributed

All 3,600 networks were fitted on the same 75 assignments with three sequence-block splits and a final refit, 12 scores, eight epochs, the original 50 inputs and the same initial parameters within a split. A positive weight on the added decision menu was chosen in 52 of 75 fits with an average share of .527. In GEOFON this happened in just four of 15. In INSTANCE it happened every time. The point-only selector, the anchor and other controls remain available for every loss.

The first count below requires each loss to beat the two neural and three tree controls at once. The second counts head-to-head wins for P274 against the indicated score. A win requires a strict reduction in high MAE at nonincreasing overall MAE. Percentage changes in the last two columns compare P274 with the stated row, giving equal weight to the 15 cells.

| Training objective | All five | P274 beats it | Overall | High |
|---|---:|---:|---:|---:|
| P274, absolute distance | 9 | — | — | — |
| CRPS | 8 | 4 | +.039% | −1.365% |
| CRPS plus cutoff Brier | 8 | 4 | +.110% | −6.014% |
| Signed response | 9 | 0 | +.215% | −4.703% |
| Two opposite signed penalties | 9 | 1 | +.134% | −3.882% |
| Fourth root of distance | 8 | 4 | −.051% | −.316% |
| Square root of distance | 8 | 4 | −.038% | −.012% |
| Three-quarter power | 8 | 3 | −.046% | −.271% |
| Squared distance | 9 | 3 | +.077% | −.889% |
| Outcome-weighted supplement | 9 | 4 | +.122% | −3.427% |
| Threshold-weighted CRPS | 8 | 4 | −.074% | −.190% |
| Logarithmic loss | 6 | 3 | +.336% | −9.411% |

Relative to CRPS alone P274 lowered high MAE in ten cells. Four also met the overall criterion. CRPS passed both in the reverse direction twice. Most differences were tradeoffs. The one additional all-five win for P274 was Chile at one second, where only eight high sequences support the entire catalogue.

At fixed high price ratios 1, 4, 16 and 64 P274 beat CRPS on both criteria in 3, 2, 0 and 1 cells respectively. At ratio 16 its average changes against CRPS were +.42% overall and +1.13% high. With the five original points plus the new menu and no fitted point controls, P274 had zero joint wins over the CRPS equivalent. Even with the full selector the primary method passed only twice against P268, and once against the fixed sixteenfold point regressor.

## Probability quality

Averaging the actual continuous-observation CRPS over records and deadlines within each catalogue, the distance objective had higher CRPS than training with CRPS alone in all five. Its cutoff Brier errors versus the explicit Brier supplement were .015429 vs .015516 on GEOFON, .000178 vs .000152 on Chile, .001291 vs .001276 on INSTANCE, .001267 vs .001238 on STEAD and .044707 vs .044777 on Taiwan. The [theory for one finite premium](distance-score.md) does not predict a ranking on these data. The [exact constraint comparison](constrained-regret.md) also gives a reason to take the binary control seriously.

~~~sh
export OMP_NUM_THREADS=1
python -m experiments.distance_fit geofon chile stead instance cwa
python -m experiments.distance_evaluation geofon chile stead instance cwa
~~~
