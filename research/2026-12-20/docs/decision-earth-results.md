# Five catalogues at 1, 3 and 5 seconds

[Decision](decision-report.md) · [Design](decision-protocol.md) · [Larger fits](decision-scale-results.md) · [Time splits](decision-shift-results.md) · [Reproduction](decision-release.md)

**Both candidates lowered high-target MAE without increasing overall MAE in 15 of 15 pilot comparisons against each waveform baseline. Both passed in only 4 of 15 against the expanded CatBoost MAE model.** The original waveform result survives deletion of any single earthquake sequence in each comparison. Twenty-one of the 77 recorded outputs, counting related controls and individual seeds, also meet the point criterion against both waveform baselines at all deadlines. The pilot establishes an opportunity to improve the neural references. It gives little reason to attribute that opportunity uniquely to either proposed component.

These are **development records**. The two procedures and many controls used these catalogues in earlier work. Freezing the [final protocol](https://github.com/AyushGupta05/Earthquake/commit/c1d162c632b5bec7d77c07f7634e9e0219b6b5c0) and [code](https://github.com/AyushGupta05/Earthquake/commit/5d639ebe753e0eab53f0b206ed77d38db1c10787) protects the comparisons from further selection. It cannot undo the previous search. The new time splits are separate evidence.

## Who contributes to the tail?

One station supplies a prefix ending at a specified duration after an available P arrival pick. Estimating that pick and detecting the event are outside the test. We use neither a second station's waveform nor true distance at inference. Source processing, archived picks and the retrospective duplicate screen limit any interpretation as live warning performance.

| Catalogue | High cutoff | Recordings | High records | High events | High sequences | Largest high sequence share |
|---|---:|---:|---:|---:|---:|---:|
| GEOFON | 7 | 31,020 | 562 | 50 | 46 | 7.65% |
| Chile | 6 | 505,666 | 103 | 12 | 8 | 27.18% |
| INSTANCE | 5 | 1,159,249 | 1,757 | 31 | 11 | 28.29% |
| STEAD | 5 | 996,894 | 1,676 | 718 | 456 | 2.98% |
| Taiwan CWA | 5 | 1,189,768 | 82,763 | 317 | 103 | 7.40% |

The [support table](../results/decision/tables/earthquake_support.csv) covers 3,882,597 recordings per deadline, of which 86,861 are high. These counts include multiple stations per event. The entire test cohort appears once at each deadline across five held-out folds. The same recording at three deadlines is still one recording. Local magnitude conventions differ by catalogue. Taiwan contributes **95.28% of high recordings**. Pooled high error therefore measures a very different population from an average that weights the 15 cells equally.

### Overall MAE / high-target MAE

A high target equals or exceeds the cutoff. A pass is a nonpositive overall change and a strictly negative high change in unrounded paired absolute loss. All values below are in the catalogue's magnitude units. The three-network mixture is a subset of the 15-network equal pool. Tree is CatBoost with absolute loss on spectral, motion and station inputs, using both fitting and calibration labels. A uses the P248 projection. B uses the P274 distance score and its original choice among point reports. The approaches differ in representation, training objective and compute. Each candidate is fixed across the table.

| Catalogue | s | Mixture | Pool | Tree | A | B |
|---|---:|---:|---:|---:|---:|---:|
| GEOFON | 1 | 0.57520 / 1.71743 | 0.57597 / 1.66984 | 0.49215 / 1.51833 | 0.54594 / 1.37600 | 0.56435 / 1.35076 |
| GEOFON | 3 | 0.51077 / 1.52639 | 0.51072 / 1.47651 | 0.42002 / 1.19687 | 0.47621 / 1.12799 | 0.47667 / 1.08761 |
| GEOFON | 5 | 0.48337 / 1.43169 | 0.48015 / 1.36664 | 0.39101 / 1.00244 | 0.44780 / 1.00275 | 0.43995 / 0.89553 |
| Chile | 1 | 0.24881 / 2.26791 | 0.25023 / 2.10319 | 0.23796 / 1.44313 | 0.24525 / 1.61227 | 0.24001 / 1.37167 |
| Chile | 3 | 0.22071 / 2.15054 | 0.21839 / 1.75999 | 0.20376 / 0.96554 | 0.21026 / 1.04423 | 0.20717 / 0.88462 |
| Chile | 5 | 0.21821 / 2.13622 | 0.21518 / 1.69369 | 0.19651 / 1.19895 | 0.20577 / 0.77643 | 0.20220 / 0.64543 |
| INSTANCE | 1 | 0.37724 / 1.77386 | 0.37516 / 1.66051 | 0.37881 / 1.25986 | 0.36286 / 1.24337 | 0.37116 / 0.85258 |
| INSTANCE | 3 | 0.34945 / 1.61430 | 0.34313 / 1.49983 | 0.35479 / 1.15932 | 0.32705 / 1.07693 | 0.33960 / 0.67962 |
| INSTANCE | 5 | 0.33709 / 1.57288 | 0.32840 / 1.45578 | 0.33340 / 0.99269 | 0.30759 / 1.07264 | 0.31998 / 0.53044 |
| STEAD | 1 | 0.32076 / 1.37573 | 0.32154 / 1.25528 | 0.29315 / 0.83045 | 0.30068 / 0.73746 | 0.29823 / 0.60928 |
| STEAD | 3 | 0.28378 / 1.29831 | 0.27920 / 1.13095 | 0.26879 / 0.80180 | 0.26181 / 0.58845 | 0.26933 / 0.41785 |
| STEAD | 5 | 0.26990 / 1.29203 | 0.26332 / 1.10688 | 0.25064 / 0.78786 | 0.24389 / 0.55069 | 0.25046 / 0.39827 |
| Taiwan CWA | 1 | 0.51116 / 1.09437 | 0.51162 / 1.09519 | 0.49823 / 0.95208 | 0.50244 / 1.05238 | 0.49666 / 0.96532 |
| Taiwan CWA | 3 | 0.45242 / 0.87312 | 0.45165 / 0.89117 | 0.42982 / 0.76324 | 0.43712 / 0.83929 | 0.43150 / 0.77043 |
| Taiwan CWA | 5 | 0.43388 / 0.82900 | 0.43412 / 0.84454 | 0.40745 / 0.71782 | 0.41758 / 0.77309 | 0.41049 / 0.72520 |

[Full scores](../results/decision/tables/earthquake_metrics.csv) · [Unrounded paired differences and bounds](../results/decision/tables/earthquake_headline.csv) · [Per-cell decisions](../results/decision/tables/earthquake_decision.csv)

### Which conclusions hold across all deadlines?

Each count is out of 15. Deletion requires a pass after removing any single sequence. Event and sequence columns reweight those groups equally. The limits column requires both one-sided upper bounds to meet the signs, with Bonferroni adjustment over 15 cells and two errors for one fixed method pair. Equal-cell changes average percentages. Pooled changes sum original-unit errors before dividing by the corresponding reference sum. The order is always **overall / high**. Negative is better.

| Method | Reference | Pass | Deletion | Event | Sequence | Limits | Equal-cell change | Pooled change |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | Mixture | 15 | 15 | 15 | 14 | 13 | −5.50% / −32.52% | −5.02% / −7.25% |
| A | Pool | 15 | 15 | 15 | 13 | 10 | −4.80% / −28.22% | −4.28% / −7.71% |
| A | Expanded tree | 4 | 3 | 4 | 2 | 2 | +2.16% / −4.70% | −1.11% / +8.46% |
| A | Quarter step | 15 | 15 | 15 | 14 | 9 | −2.70% / −20.41% | −2.40% / −3.45% |
| B | Mixture | 15 | 15 | 15 | 14 | 11 | −5.08% / −44.04% | −4.48% / −15.29% |
| B | Pool | 15 | 15 | 15 | 12 | 8 | −4.36% / −40.75% | −3.74% / −15.72% |
| B | Expanded tree | 4 | 3 | 3 | 5 | 0 | +2.56% / −22.08% | −0.54% / −0.95% |
| B | CRPS | 4 | 2 | 5 | 3 | 0 | +0.04% / −1.36% | −0.01% / −0.02% |

* **A** passed all three references on INSTANCE at 1 and 3 seconds and STEAD at 3 and 5. Deleting one sequence on INSTANCE at 1 second could turn −0.016493 high into +0.004892. Both STEAD passes cleared the two simultaneous limits relative to all three references.
* **B** passed all three on INSTANCE at every deadline and STEAD at 5 seconds. That last overall gain against the tree was **0.000184735**. Dropping one sequence could turn it into a loss of 0.000832455. No B comparison to the expanded tree cleared both simultaneous limits. It did lower high MAE in 12 of 15 comparisons with the tree. It kept overall MAE nonincreasing in five. The overlap is four.
* **GEOFON, Chile and Taiwan** provided zero joint passes relative to the expanded tree for either candidate. On GEOFON at 5 seconds A's high loss was just 0.000308130 higher. Its overall loss was 14.53% higher. In Chile at that deadline B cut high MAE by 46.17% and increased overall MAE by 2.90%. On Taiwan it increased both by 0.75% / 1.03%. B's small improvement in both record-pooled figures hides those misses.
* **Folds and exclusions.** Across 75 separate fold and duration combinations A passed 71 against mixture, 70 against pool and 16 against tree. B passed 71, 69 and 24. Training roles overlap. Three of five INSTANCE test folds have just one high sequence apiece. Excluding the 2,479 [P67](protocol-67.md) flagged recordings, including 101 high, changed none of the 120 primary paired decisions. The same exclusion changed [one larger-fit decision](decision-scale-results.md). The [fold results](../results/decision/diagnostics/earthquake_folds.csv) record both cohorts.

These descriptive intervals condition on the fitted models. They do not correct for the history of candidate selection. A small number of high sequences, especially in Chile and INSTANCE, makes the estimates of uncertainty imprecise.

## Did the extra component matter?

**Projection.** A passed against the rounded quarter step in all 15 cells, including all one-sequence deletions. The step itself already passed all 15 against both neural references. A passed against the ordinary corrected point five times and against its unprojected proposal just once. Only one of four [new chronological tasks](decision-shift-results.md) showed a paired advantage over the quarter step. That gain failed the deletion check. A calibration constraint on the starting point cannot promise the same advantage over another fitted reference on new observations.

**Distance score.** B used a positive weight on the distribution in 52 of 75 choices. The numbers by catalogue in table order were 4, 8, 15, 13 and 12. In 23 choices it issued exactly the P268 point-only forecast. In 20 it matched the CRPS-based procedure. Relative to the point-only selector B passed twice, with one pass surviving deletion. Relative to CRPS it passed four times, twice after deletion. Relative to the Brier and signed-response alternatives the counts were four and zero. The signed response has known theoretical limitations and still won five comparisons with the expanded tree. Finite performance and a worst-case score bound need separate tests. See the [choice ledger](../results/decision/diagnostics/earthquake_usage.csv) and [12-score analysis](distance-results.md).

**Cutoff ties.** The [cutoff diagnostic](../results/decision/diagnostics/earthquake_changes.csv) found 453 high INSTANCE records at exactly five, drawn from five sequences. STEAD had 438 in 148 sequences and Taiwan 835 in four. Neither of the other two catalogues had ties at its threshold. Excluding equal labels from just the high average reversed one of 120 high signs. B versus CRPS on STEAD at 5 seconds moved from −0.004241 to +0.005506. The primary comparison remains inclusive. A continuous margin assumption at the cutoff would fail on these three empirical distributions.

## Stronger and published alternatives

[Full comparison table](../results/decision/tables/earthquake_summary.csv) · [Implementation choices](decision-protocol.md) · [Published sources](competitor-audit.md)

These are **local adaptations**. Every point comparison uses the same test rows. The raw neural ensembles and summary ensembles each average three seeds. The latter use the same 50 calibration inputs as B. The target when counting wins in this table is the same expanded tree. Each entry lists **passes / lower high MAE / nonincreasing overall MAE** out of 15.

| Neural loss | Raw features | 50 summaries |
|---|---:|---:|
| Ordinary MAE | 4 / 7 / 9 | 0 / 2 / 8 |
| Ordinary MSE | 4 / 9 / 7 | 1 / 7 / 8 |
| Label distribution smoothing | 0 / 15 / 0 | 1 / 15 / 1 |
| Feature distribution smoothing | 3 / 4 / 5 | 0 / 1 / 5 |
| Both smoothing methods | 0 / 9 / 0 | 2 / 7 / 2 |
| Balanced MSE, batch Monte Carlo | 0 / 15 / 0 | 0 / 15 / 0 |

The raw MAE network alone passed 3, 0 and 0 cells for seeds 241, 251 and 261. Raw MSE passed 3, 1 and 2. The three summary LDS fits passed 0, 2 and 0. A full retraining across seeds of every primary backbone was outside this comparison. The residual-zero mechanism lowered high MAE all 15 times and raised overall MAE all 15 times. It omits parts of TailMender. There is no full TailMender or TC-DRO comparison. No one output among the 76 alternatives passed more than five cells against expanded CatBoost.

* Against the fit-only CatBoost MAE reference A passed 5 times and B 8. Against the 50-input residual CatBoost MAE they passed 3 and 4 times. Even a common representation can support a strong ordinary model.
* Bonferroni testing kept the pool 68 times in 75, and Pareto Testing kept it 66 times. The resulting forecasts passed 5 and 6 cells against the pool respectively. Both kept overall MAE nonincreasing in all 15. Empirical calibration passed 11, with 10 surviving deletion. A fallback counts as no high improvement. These are adaptations of selection methods under assumptions the retrospective data may violate.
* Against MagNet, AMAG and CREIME adaptations, A passed 13, 15 and 11 cells. B passed 15, 15 and 12. These smaller waveform models lack the composite models' calibration and metadata advantages. They share a waveform horizon and fold, with different supervision and parameter budgets. The results cannot rank the original published systems.

## What a lower high MAE can conceal

B raised both hits and false positive threshold crossings relative to the expanded tree in **all 15** cells. At 5 seconds on INSTANCE it detected 1,419 of 1,757 high recordings, compared with 304 for the tree, and produced 8,595 false positives versus 176. Its mean signed error among high recordings was −0.406 versus −0.969. Its mean over the largest 1% of absolute errors rose from 1.647 to 1.714. The number of high recordings helped was 1,414 and the number harmed 343. These are individual-record threshold counts conditional on an earthquake and a pick. They are insufficient to estimate an operational false alarm rate.

Across the three deadlines A helped 105,761 high recording and deadline pairs and harmed 154,822 relative to the tree. B helped 127,296 and harmed 133,287. The upper 5% and 1% mean absolute errors improved in 5 and 3 cells for A and 8 and 8 for B. These residual summaries concern the largest errors at any true magnitude. All five-second signs, below-cutoff MAEs, upper residual means and high biases remain available alongside the shorter deadlines in the [metric table](../results/decision/tables/earthquake_metrics.csv).

## Verification

The [independent implementation](../experiments/decision_verify.py) reassembled each fold in original row order and recomputed both MAEs for **1,155** method and cell combinations, plus 120 planned paired comparisons, deletion extremes, equal-sequence differences and upper limits. The largest absolute discrepancy across these checks was below $8\times10^{-15}$. All 5,610 recorded paired decisions agreed across the three alternate arithmetic checks. This verifies arithmetic on the stored predictions. Recomputing the forecasts one station at a time can change individual predictions and is assessed [separately](station-stability.md).
