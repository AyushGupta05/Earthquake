# Does the interval decision generalize to other regression tasks?

[P207 plan](protocol-207.md) · [P206 in seismology](coarse-results.md) · [28 tasks](../results/coarse_numeric/ird) · [25 tasks](../results/coarse_numeric/ctr)

**No.** The original robust interval rule lost to the separately priced full-resolution median on both errors in 51 of 56 directions on the first panel and 47 of 50 on the other. There were no joint wins against that baseline. Its finite optimization and its application to a single subsequent signal differ enough to reverse even the calculated gains on small calibration panels.

## Forecasts

Each dataset is evaluated in its original and reflected directions, with five out-of-sample folds and two repeats. The primary comparisons use the training 95th percentile, eight draws of 32 calibration groups and the same forests and test cases as [P200](cycle-results.md). Reported errors are in units of the training range. Lower is better. A pass means that ordinary MAE does not increase and high MAE falls against the first forest. The second number in the final column requires these directions in both repeats. The panels have a long history of use for development.

| Tasks | Decision | Overall MAE | High MAE | Passes / in both repeats |
|---|---|---:|---:|---:|
| 28 | Reference | .043233 | .097069 | — |
| 28 | P153 | .041616 | .084920 | 47 / 46 |
| 28 | P206 | .043040 | .090414 | 24 / 23 |
| 28 | Half-width classes | .042310 | .089225 | 31 / 31 |
| 28 | Full-resolution median, P206 prices | .041630 | .086682 | 47 / 45 |
| 28 | Full-resolution median, own prices | .041599 | .085322 | 46 / 45 |
| 25 | Reference | .048459 | .097894 | — |
| 25 | P153 | .046555 | .085802 | 40 / 40 |
| 25 | P206 | .047877 | .091310 | 21 / 18 |
| 25 | Half-width classes | .047194 | .089784 | 34 / 28 |
| 25 | Full-resolution median, P206 prices | .046573 | .087310 | 39 / 38 |
| 25 | Full-resolution median, own prices | .046539 | .086167 | 39 / 39 |

P206 won both measures against P153 zero times and lost 50 times in the first panel, then won once and lost 47 times in the second. Against the median at its own P206 prices, P206 won zero and lost 50, then won zero and lost 46. All six adverse comparisons of the two mean errors to P153 and the two median variants survived deleting any single dataset, equal family weighting and using each repeat on its own. The 99th percentile comparison also gave larger mean errors than all three alternatives. Results with sparse measured high cases require caution. The tables separate fits without a high label in the calibration draw.

## Where did the estimated gains go?

These next counts describe the **same calibration examples**. The first value uses the weighted combination of fitted lower bounds on the gains of the selected prices. The second reissues the policy on those examples and directly computes the worst gains of that point under the fitted model. Passing means that both gains have the prescribed signs. No outcomes are drawn from the model for this check.

| Tasks | Groups | Fits | Fitted passes | Reissued passes |
|---|---:|---:|---:|---:|
| [28](../results/coarse_numeric/ird/diagnostics.csv) | 32 | 4,480 | 4,241 | 386 |
| 28 | 128 | 4,480 | 4,456 | 1,447 |
| 28 | Full | 560 | 557 | 392 |
| [25](../results/coarse_numeric/ctr/diagnostics.csv) | 32 | 4,000 | 3,758 | 550 |
| 25 | 128 | 4,000 | 3,974 | 1,794 |
| 25 | Full | 500 | 500 | 400 |

With 32 groups the mean fitted ordinary gains were +.001748 and +.002622 in the internal units where a training range is 10. Reapplying the rule gave −.007821 and −.006295. The original [P205 rule](interval-sweep.md) uses a midpoint at jumps of an estimated inverse curve. The finite optimal action can require a precise fraction at that location. For two signals with weights 1 and .1, references 1 and .1 and scores .3 and .1 on the unit interval, the finite optimum is +.018 and the original midpoint application gives −.269. [P212](protocol-212.md) asks for a rule with exact reproduction of the fitted value. Even perfect reproduction could still fail on the actual test distribution.

[Source](../experiments/coarse_numeric.py) · [First panel contrasts](../results/coarse_numeric/ird/contrasts.csv) · [Second panel contrasts](../results/coarse_numeric/ctr/contrasts.csv) · [First deletions](../results/coarse_numeric/ird/deletion.csv) · [Second deletions](../results/coarse_numeric/ctr/deletion.csv)
