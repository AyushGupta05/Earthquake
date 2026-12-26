# Getting the fitted gain right did not rescue test accuracy

[P215 plan](protocol-215.md) · [Earlier interval test](coarse-transfer.md) · [Earthquake results](rank-results.md) · [28 tasks](../results/rank_numeric/ird) · [25 tasks](../results/rank_numeric/ctr)

The first panel has 28 regression datasets, the second 25. We evaluated the original and reflected label, five folds, two repetitions and eight draws of 32 calibration groups at the training 95th percentile. Errors use training-range units. These panels were used in earlier development. The results below use the same forecasts, labels and evaluation cases. The code verified 4,608 and 4,059 aggregate control rows against P207 by key, including both repeat errors. No waveform features or probe were used.

## Primary tests

| Panel | Decision | Overall MAE | High MAE | Passes / in both repeats |
|---|---|---:|---:|---:|
| 28 | Reference forest | .043233 | .097069 | — |
| 28 | P153 | .041616 | .084920 | 47 / 46 |
| 28 | P206 | .043040 | .090414 | 24 / 23 |
| 28 | P212 tie repair | .043018 | .090448 | 24 / 23 |
| 28 | P214 rank uncertainty | .041774 | .091901 | 43 / 37 |
| 28 | Center at own prices | .041732 | .084563 | 44 / 43 |
| 28 | Continuous at P214 prices | .041630 | .089046 | 46 / 45 |
| 28 | Continuous at own prices | .041599 | .085322 | 46 / 45 |
| 25 | Reference forest | .048459 | .097894 | — |
| 25 | P153 | .046555 | .085802 | 40 / 40 |
| 25 | P206 | .047877 | .091310 | 21 / 18 |
| 25 | P212 tie repair | .047865 | .091388 | 22 / 18 |
| 25 | P214 rank uncertainty | .046609 | .091529 | 38 / 35 |
| 25 | Center at own prices | .046671 | .085466 | 40 / 34 |
| 25 | Continuous at P214 prices | .046540 | .088643 | 39 / 38 |
| 25 | Continuous at own prices | .046539 | .086167 | 39 / 39 |

A pass means no increase in ordinary MAE with a strict decrease in high MAE relative to the reference. The [first panel contrasts](../results/rank_numeric/ird/contrasts.csv) and [second panel contrasts](../results/rank_numeric/ctr/contrasts.csv) fail the stricter added-value question.

| P214 against | Joint wins / losses, 28 | Joint wins / losses, 25 |
|---|---:|---:|
| P153 | 3 / 35 | 4 / 27 |
| Center at own prices | 2 / 29 | 3 / 19 |
| Continuous at matched prices | 4 / 39 | 5 / 28 |
| Same band with uniform center | 35 / 4 | 28 / 6 |

The centered model helped compared with centering the **same band** on uniform ranks. Allowing uncertainty then hurt compared with using that estimated center on its own. After each individual task deletion, high MAE was still larger for P214 against each of the first three comparisons. Against P153 the smallest remaining high-MAE excess was .006426 and .005369 respectively. Both repeats and family weighting also favored P153 on both means.

## Did the rule give back what the optimization promised?

The earlier rule sometimes failed when reissued on the **very signals used for fitting**. This is distinct from the effects of holding out a dataset. Here a modeled pass requires both positive high gain and nonnegative ordinary gain.

| Calculation over the primary calibration draws | 28 tasks, 4,480 fits | 25 tasks, 4,000 fits |
|---|---:|---:|
| P206 modeled passes at selected plans | 4,241 | 3,758 |
| P206 after reissuing the rule | 386 | 550 |
| P212 after reissuing the rule | 4,241 | 3,758 |
| P214 at selected plans and after reissuing | 4,475 | 3,994 |

The [physical tie repair](physical-transfer.md) recovered the selected support on all the calibration designs. Across both cutoffs and all calibration budgets, P212 had 35,028 modeled passes upon reapplication, versus 9,795 before the repair. It retained the old prices. Against P206 on actual held-out labels, P212 had [14 wins and 19 losses](../results/rank_numeric/ird/repair.csv) and [14 wins and 20 losses](../results/rank_numeric/ctr/repair.csv) on the primary comparisons. Correcting a real optimization bug made only a small change to held-out accuracy.

## Other conditions

* No observed high calibration labels occurred in 707 and 574 primary fits. Every one gave a modeled P214 pass. On this subset its mean high test error was .09147 and .08931 compared with .08068 and .08157 for P153. These cases have different evaluation support from the full primary panels.
* At 128 calibration groups, P214 had 48/56 and 39/50 passes. Using all calibration groups it had 48/56 and 41/50. Mean high errors at these two budgets were .08974 and .08907 in the first panel, .08988 and .08887 in the second.
* At the training 99th percentile with 32 calibration groups, P214 high MAE was .15631 and .14629 compared with .13847 and .13328 for P153. Increasing the calibration budget to all available groups gave P214 high MAE of .15122 and .14264.

The estimated band is a heuristic model. These comparisons give no evidence that its conditional rank uncertainty accurately describes the variation on new outcomes. [A follow-up design](protocol-220.md) will measure the gain of moving to the median separately.
