# Does a better estimate of gain produce a better decision?

[Protocol P147](protocol-147.md) · [Implementation](../experiments/exchange_numeric.py) · [Direct tests](../tests/test_exchange_numeric.py) · [Complete summary](../results/exchange_numeric/summary.csv)

The [P145 idea](exchange.md) has a specific testable prediction. Borrowing normalized forecast errors might improve the estimate of a high-label gain when there are few or no actual high labels in calibration. The comparison below examines a fixed set of point forecasts. The calibration data only determine which ones we use. There is no refitting of the forest or candidate list. The 28 familiar regression datasets provide a stress test for the statistical idea. They cannot confirm an earthquake result.

We used two orientations per task, two repeated five-way splits, tied-input groups, the [earlier forest forecasts](benchmark.md) and thresholds estimated in training only. We used 32 groups, up to 128 groups and whole calibration panels. Eight draws per small-panel condition and one full-panel draw give 19,040 panel evaluations across both thresholds. The reference is the first forest. All selectors see the same 23 forecasts. The posterior control directly integrates each candidate's absolute loss under the pooled histogram. The crossed control uses the full residual substitution without estimating a coefficient. Equal record weights make the observed control an ordinary sample average. Each reported decision error averages by recording inside a task direction, then equally across directions. Errors use units of one training-label range.

## Primary test

The high cutoff is the 95th percentile in the chosen direction. Calibration uses up to 32 distinct inputs. The first two columns below are mean squared discrepancies between estimated and held-out gains in units of one millionth of the squared range. High gains here are **numerators**, including zeros for every ordinary observation. The corresponding evaluation of the selected point uses **conditional** high MAE. The MSE calculation excludes the zero-gain reference column and weights each panel equally within a task.

| Selection rule | Overall gain MSE × 10⁶ | High gain MSE × 10⁶ | MAE | High MAE | Both errors pass / 56 | Both repetitions pass / 56 |
|---|---:|---:|---:|---:|---:|---:|
| Reference | — | — | .04323 | .09707 | — | — |
| Observed | 188.88 | 11.73 | .04255 | .08064 | 30 | 27 |
| Full substitution | 177.82 | 9.08 | .04176 | .08689 | 46 | 44 |
| Fixed half | 173.42 | 7.53 | .04192 | .08178 | 40 | 36 |
| P145, high level alone | 177.02 | 8.25 | .04197 | .08560 | 42 | 39 |
| P145, five levels | 177.02 | 8.16 | .04192 | .08318 | 43 | 42 |
| Integrated posterior | 132.41 | 6.95 | .04160 | .08532 | 46 | 45 |

P145 reduced mean squared discrepancy relative to observed-only in 51/56 overall and 53/56 high comparisons. It directly beat observed-only on the two MAE criteria in 23 directions and lost both in none. Yet the mean **high MAE** of observed-only is smaller. That procedure sometimes gets large high-label gains at an ordinary-error cost. A count of passes and a mean are answering different questions. Held-out gain measurements also have sampling variance.

Against full substitution P145 had smaller squared discrepancies in only 22/56 and 17/56 directions. Its average MSE is slightly lower, but it met both decision criteria head to head in 5 cases and lost both in 10. With equal weight per each of 23 dataset families, the rates of passing against the reference were 78.3% for P145, 54.7% for observed-only, 83.7% for full substitution and 82.2% for the integrated posterior. Direct win and loss rates for P145 were 41.7% and 0% against observed, and 9.4% and 18.1% against full substitution. Remaining cases include ties or tradeoffs. The underlying dataset families contribute multiple highly dependent comparisons.

When no calibration label was high, 53 directions had at least one such draw. P145 passed in 38, compared with 17 for observed-only, 15 for fitting the high coefficient on the target threshold alone, 41 for full substitution and 44 for the integrated posterior. The high MAEs were .08594, .09768, .09958, .08744 and .08073 respectively. Lower levels help with missing support here. They do not justify preferring P145 to every simpler alternative.

## Sensitivity

The entries are counts out of 56, with direct links to the underlying scores. Each requires a strict high gain and nonincreasing overall error against the reference.

| Threshold | Calibration groups | Observed | P145 | Full substitution | Half | Posterior |
|---|---:|---:|---:|---:|---:|---:|
| 95th | [32](../results/exchange_numeric/tasks_95_32.csv) | 30 | 43 | 46 | 40 | 46 |
| 95th | [128](../results/exchange_numeric/tasks_95_128.csv) | 44 | 47 | 48 | 48 | 46 |
| 95th | [Full](../results/exchange_numeric/tasks_95_full.csv) | 50 | 51 | 48 | 49 | 46 |
| 99th | [32](../results/exchange_numeric/tasks_99_32.csv) | 29 | 39 | 43 | 37 | 43 |
| 99th | [128](../results/exchange_numeric/tasks_99_128.csv) | 41 | 46 | 48 | 48 | 45 |
| 99th | [Full](../results/exchange_numeric/tasks_99_full.csv) | 49 | 50 | 48 | 49 | 45 |

The more convincing result is the value of bringing external predictive information into a small calibration sample. The learned amount of borrowing has not demonstrated a general advantage over a fixed choice. A fair next statistical question is how much protection one must pay for when standardized errors cannot safely be transferred between inputs.

Reproduce after [preparing the benchmark](benchmark.md) by running `python -m experiments.exchange_numeric`. The retained per-draw output contains 171,360 rows, including nine methods per evaluation. The public summary provides direction-level results and direct family-balanced comparisons. Tests verify integration by quadrature, ties, empty cells, orientation, deterministic sampling and handling of unequal family sizes.
