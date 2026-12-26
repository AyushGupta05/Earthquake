# Does P248 transfer to other regression problems?

[Protocol](protocol-250.md) · [Earthquakes](grid-results.md) · [Code](../experiments/grid_transfer.py) · [28 datasets](../results/grid_transfer/ird) · [25 datasets](../results/grid_transfer/ctr)

The full method improved **both mean errors** over its initial quarter step on each of two panels and more often beat two references together than its unprotected proposal. But the **quarter step won one more task** against both references. Removing the residual constraint or starting halfway gave lower average errors. These results support a tradeoff between the size of the gain and how consistently one can obtain it.

## What changed?

We used the forest forecasts in [P220](bridge-transfer.md) and all groups reserved for calibration. A task is one dataset and one direction. Repeat the analysis after reversing the label to study low extremes. One of five folds provides calibration, three provide model fitting, and the last provides testing. Rotate the folds and repeat with a second seed. Fit thresholds to training labels only. Errors are in units of each training range. P248 receives no waveform features or tabular predictors, only probability summaries and the reference forecasts. The reporting resolution depends on the transformed label scale.

All 1,272 previous comparator rows matched their identifiers, counts and scores to absolute tolerance $10^{-10}$. The primary cutoff is the training 95th percentile of the oriented label. There were 106 tasks with some test data above threshold, and 1,060 calibrations. None had zero high labels. Only 66 selected a nonzero grid. No optimization fallback occurred. The projection retained 19.02% of the available additional movement after the quarter step on average.

## Primary cutoff

The means weight the 106 tasks equally. A win requires smaller high MAE and no larger all-record MAE. **Both** requires a win against each of the original forest reference and the equal pool of different forests. **Repeat** applies that test to each seed separately. **Band** adds the requirement of no increase in mean loss in the worst p fraction for every p from 1% through 5% against both references on the combined predictions. These are overlapping comparisons.

| Method | All | High | Wins vs original | Wins vs pool | Both | Repeat | Band |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | .045698 | .097458 | — | 9 | — | — | — |
| Equal pool | .044009 | .095291 | 58 | — | — | — | — |
| More trees of the original kind | .045524 | .097391 | 57 | 17 | 11 | 6 | 5 |
| P153 | .043789 | .083913 | 89 | 65 | 60 | 52 | 31 |
| P145 observed | .043874 | .079243 | 92 | 54 | 49 | 41 | 25 |
| Corrected ordinary median | .043384 | .086066 | 69 | 57 | 57 | 49 | 41 |
| Unprotected proposal | .043678 | .077432 | 67 | 54 | 54 | 49 | 38 |
| Rounded quarter step | .043290 | .090027 | 87 | 92 | **82** | **77** | **71** |
| P248 | .042992 | .087490 | 87 | 88 | 81 | 75 | 67 |
| P248 continuous | .043003 | .087534 | 87 | 88 | 81 | 75 | 67 |
| Start halfway | .042926 | .084499 | 85 | 78 | 77 | 68 | 59 |
| No residual constraint | .042839 | .085722 | 88 | 85 | 77 | 72 | 62 |
| No class constraints | .043156 | .084269 | 84 | 75 | 75 | 66 | 62 |

For P248, 40 of 53 upper and 41 of 53 lower directions passed against both. **38 of 53 datasets passed both directions**. The corresponding counts for the quarter step and P153 were 39 and 22. P248 made 24,286 true and 6,843 false high predictions on 931,652 row–orientation–repeat combinations including 71,136 high labels. The quarter step made 22,937 and 5,939, the original 18,547 and 4,940. More extreme forecasts carry a cost. Ties at a cutoff mean the observed high fraction can exceed 5%.

## Paired changes

These are direct P248 changes in all / high MAE. A negative change is favorable.

| Comparator | [First 56 tasks](../results/grid_transfer/ird/comparisons.csv) | [Next 50](../results/grid_transfer/ctr/comparisons.csv) | P248 wins / comparator wins |
|---|---:|---:|---:|
| Reference | −.002678 / −.010634 | −.002738 / −.009222 | 87 / 2 |
| Equal pool | −.001205 / −.009054 | −.000808 / −.006398 | 88 / 3 |
| Quarter step | −.000353 / −.003269 | −.000237 / −.001717 | 66 / 15 |
| P153 | −.000890 / +.002568 | −.000694 / +.004707 | 18 / 21 |
| Unprotected proposal | −.000352 / +.010865 | −.001059 / +.009154 | 10 / 30 |
| Corrected ordinary median | −.000112 / +.002149 | −.000706 / +.000614 | 33 / 29 |

Every single dataset deletion within each panel kept the signs of both changes versus the quarter step and P153. Giving equal weight to each of 43 families within the combined panel yielded .043837 / .090042 for P248, .044161 / .092786 for the quarter step and .044756 / .086395 for P153. These conclusions also survived the direction split for both errors versus the quarter step. See the [first](../results/grid_transfer/ird/tasks.csv) and [second](../results/grid_transfer/ctr/tasks.csv) task tables for the failures. On anacalt both errors actually worsened in both directions against both references. On the geographic quake table the high MAE improved but the overall MAE worsened in both directions. This table has no waveform inputs.

## Sensitivity at the 99th percentile

Of the same 1,060 calibration panels, 52 had no high labels. All 106 aggregate tasks still had some. P248 achieved .042988 / .144046 against .043296 / .151761 for the quarter step, .043876 / .137537 for P153 and .043728 / .128417 for the unprotected proposal. P248 passed against both references 78 times, compared with 80 for the quarter step, 54 for P153 and 53 for the proposal. It beat the quarter step directly in 66, losing 6. The mean improvements versus the quarter step again held in each panel, for each direction separately and after any one dataset deletion within the panel.

These are random-split development studies. The two orientations reuse observations, family labels do not guarantee independence, and the 53 datasets had been used to evaluate other choices. There is no universal superiority or guarantee of transfer.

## Reproduce

After generating [P220](bridge-transfer.md) and its forecast inputs, run the following commands. In each output directory the tables named means, comparisons and deletion summarize tasks. The checks file records each calibration.

~~~sh
python -m experiments.grid_transfer ird
python -m experiments.grid_transfer ctr
~~~
