# A predeclared test on 25 more regression datasets

**Both primary criteria failed.** The proposed method cut mean squared error in estimating differences on rare outcomes by **50.8%** relative to using the labels directly. It beat four of the five specified controls on this measurement. A simple constant weight was better. For predictions, no comparison with the five controls improved both averages at once.

We published [the test](https://github.com/AyushGupta05/Earthquake/blob/16246467ecafabf9d445450e1cb338705720cb82/research/2026-12-20/docs/protocol-168.md) and [reporting rules](https://github.com/AyushGupta05/Earthquake/blob/16246467ecafabf9d445450e1cb338705720cb82/research/2026-12-20/docs/protocol-169.md) before fitting these forests. The candidate was selected on the [first 28 tasks](predictable-results.md). The additional 25 sources come from [OpenML-CTR23](https://www.openml.org/search?id=353&study_type=task&type=study), with ten earlier sources excluded. We use our own regression experiments on those inputs. These are not official benchmark scores. The [source list](../results/ctr_sources.csv) and [processed index](../results/ctr_index.csv) record the roles, checksums and sizes. The [protocol](protocol-168.md) explains the input and duplication issues.

## The test

On each of two repeats with five folds, fit forests on three folds, choose a forecast on a fourth, and score it on the last. Use both directions, making either small or large labels the rare target. The main comparison uses the training 95th percentile after orientation and 32 calibration groups. Predictive outcomes are averaged within each task and orientation before averaging the 50 directions. Gains use the high indicator with every observation in the denominator. The mean squared discrepancy is over ordered differences between candidates against their held-out measurements. Error in the measurements themselves contributes to this quantity.

The proposed [predictable estimator](predictable.md) gives each new label a weight determined from earlier labels. The fixed candidate in this test uses variance budget one quarter. An especially important control simply takes a fraction $1/\sqrt n$ of the observed estimate and the rest from the fitted distribution. Here that fraction is about 17.7%.

| Rule | High pair MSE × 10⁶ | Ordinary pair MSE × 10⁶ | Overall MAE | High MAE | Joint passes | Both repeats |
|---|---:|---:|---:|---:|---:|---:|
| Reference forest | — | — | .048459 | .097894 | — | — |
| Measured gains | 20.496 | 249.18 | .047897 | .082656 | 26 | 25 |
| Integrated distribution | 11.175 | 167.30 | .046541 | .086176 | 39 | 39 |
| Residual transfer | 15.882 | 235.55 | .046999 | .083671 | 33 | 30 |
| Fixed half | 10.521 | 173.54 | .047087 | .082596 | 32 | 28 |
| Fixed inverse square root | **9.729** | **161.58** | .046649 | .084836 | 38 | 36 |
| **Predictable, quarter budget** | **10.078** | **163.75** | **.046725** | **.084127** | **37** | **35** |
| Predictable, original budget | 10.844 | 166.01 | .046555 | .085802 | 40 | 40 |
| Paired estimate | 11.078 | 166.33 | .046560 | .086535 | 40 | 39 |

A joint pass lowers high-label MAE while leaving overall MAE no higher than for the reference. On each repeat separately the quarter budget gave overall .046799 and .046650 and high .083754 and .084568. Using the reference as one end of each gain difference gave high MSE 10.128 vs 20.909 for direct observation and 9.795 for the fixed inverse square root. [Means and both repeats](../results/ctr/means_95_32.csv) · [Upper direction](../results/ctr/tasks_95_32_all_high.csv) · [Lower direction](../results/ctr/tasks_95_32_all_low.csv).

## How dependent is this on the datasets?

Use paired differences of the candidate minus each control. Negative values favor the candidate. The middle columns give empirical percentiles of means under 19,999 dataset resamples, with both orientations kept together. MSE differences are multiplied by one million. The last column counts direct two-error wins and losses in 50 directions using the forecasts actually selected. Other directions contain ties or trade-offs.

| Control | Difference | Datasets won / 25 | 2.5% to 97.5% | One-sided 99% | Forecast wins / losses |
|---|---:|---:|---:|---:|---:|
| Measured | −10.418 | 24 | −18.448 to −3.960 | −3.038 | 26 / 2 |
| Integrated | −1.097 | 19 | −3.996 to +.695 | +.848 | 7 / 9 |
| Residual transfer | −5.804 | 19 | −11.240 to −1.699 | −1.220 | 19 / 3 |
| Fixed half | −.443 | 19 | −2.571 to +2.286 | +2.913 | 21 / 3 |
| Fixed inverse square root | +.349 | 10 | −.069 to +.819 | +.910 | 9 / 7 |

Only the observed and residual-transfer comparisons clear zero at the declared stronger limit. Omitting any one dataset retained the disadvantage against fixed inverse square root, between +.209 and +.463. Equal weighting of the 20 named families gave 8.622 vs 8.217. Excluding Moneyball, SARCOS and video transcoding gave 11.379 vs 10.983. The direct comparison also shows how counting wins can be misleading. Against measured gains there were 26 wins and just two losses, yet the selected forecasts increased mean high MAE by .001471. [Direct comparisons](../results/ctr/direct_95_32.csv) · [Resampling](../results/ctr/primary.csv) · [Omissions](../results/ctr/deletion.csv).

## Calibration size and missing high labels

| Cutoff | Nominal groups | Measured | Integrated | Fixed half | Inverse square root | Predictable quarter | Joint passes / 50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 95% | [32](../results/ctr/means_95_32.csv) | 20.496 | 11.175 | 10.521 | 9.729 | 10.078 | 37 |
| 95% | [128](../results/ctr/means_95_128.csv) | 6.776 | 9.544 | 5.480 | 8.434 | 5.313 | 38 |
| 95% | [Full](../results/ctr/means_95_full.csv) | 3.978 | 9.192 | 4.614 | 8.639 | 3.747 | 42 |
| 99% | [32](../results/ctr/means_99_32.csv) | 11.067 | 7.311 | 5.977 | 6.105 | 6.236 | 29 |
| 99% | [128](../results/ctr/means_99_128.csv) | 3.877 | 6.669 | 3.381 | 5.806 | 3.129 | 40 |
| 99% | [Full](../results/ctr/means_99_full.csv) | 2.504 | 6.459 | 2.965 | 6.075 | 2.040 | 42 |

The five estimation columns again use high pair MSE × 10⁶. The constant formula becomes **less** responsive to the data as more labels are obtained. Its small-sample advantage reverses at larger sizes. At 32 groups and 95%, 44 directions have at least one panel with no rare labels. Restricting to those panels, the quarter-budget candidate gave 5.717, measured gains 17.877, the fitted distribution 5.691 and the fixed inverse square root 5.736. Among the 44, the candidate passed on 34 against the reference. The composition changes with budget. At 99% with the full sample only nine such directions remain, seven with evaluable high loss.

[Simulation correction](excess.md) on the primary setting gave 13.016 against 21.029 for the very same sampled representatives. The naive ratio gave 13.452, with both prediction errors lower than with the correction, .046743 and .084675 vs .046773 and .085096. The stratified raw average gave 11.044. Simulation was never used to add to the test support.

These sources are a convenience sample. The resampling intervals are sensitivity checks. Dependence between datasets, shared inputs and overlapping folds, as well as the different units of the predictive questions, preclude a claim about the earthquake effect based on these numbers.

## Reproduction

Use the [source preparation](protocol-168.md) and the environment in the [project](../README.md). With the inputs in place run

~~~sh
python -m experiments.ctr_sources prepare --download
python -m experiments.ctr_sources fit
python -m experiments.ctr_eval pair
python -m experiments.ctr_eval simulated
python -m experiments.ctr_eval report
~~~

Two separate evaluation paths checked the same nine controls at absolute tolerance $2\cdot10^{-11}$. The report refuses incomplete primary directions. The input files, fitted probabilities and repeated observations stay outside the repository.
