# When should observations override a model?

[Estimator and assumptions](predictable.md) · [Regression design](protocol-154.md) · [Earthquake design](protocol-155.md) · [Weaker assumption](paired-oracle.md)

The procedure starts from the gains implied by a distribution over labels. It credits each group of observed prediction errors according to the evidence **before** that group. This timing matters for the theory. The best setting for the theory need not give the most accurate forecasts. The following are development experiments.

## Small cases where the answer is known

The [enumeration](../results/predictable_checks/exact.csv) includes every possible path for six independent groups of two correlated signs, five correlations including both singular endpoints and an exactly dependent third coordinate. With correctly specified marginal laws the maximum absolute bias norm over all predictable variants was below $3.1\times10^{-16}$. The smallest eigenvalue of the difference between the covariance budget and the actual error matrix was above $-1.1\times10^{-17}$. A diagnostic using the final evidence to weight **all** the signs gave bias as large as .07477 and a minimum eigenvalue of −.00811. It can fail even when the model is right.

In a [signed simulation](../results/predictable_checks/simulation.csv) a nonzero sign occurs with probability $\pi$, with conditional mean $\rho$. The supplied distribution has $\rho=0$. The main rule is given $\pi$ and uses a covariance budget of $1/n$. We varied the prevalence and the departure, including values that move toward zero as n grows. [Maximum simulated MSE](../results/predictable_checks/grid_max.csv) across this finite grid, divided by $\pi/n$, illustrates the price of tight null protection.

| Groups | Prevalence | Use model | Observed | P153 | Budget 1/4 | Plug-in |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 5% | 1.60 | 1.05 | 1.52 | 1.18 | 1.09 |
| 512 | 5% | 25.60 | 1.02 | 12.12 | 2.54 | 1.42 |
| 32,768 | 5% | 1,638.40 | 1.04 | 16.97 | 2.64 | 1.53 |
| 32,768 | 100% | 32,768 | 1.06 | 15.90 | 2.44 | 1.47 |

For the last row, at $\rho=0$ the plug-in's normalized error was .354 and the observed mean's was 1.043. P153 was below .00001. At $\rho=.5$ the same three errors were .784, .785 and .835. The large peak occurs nearer zero. The simulations have 2,048 repetitions through 2,048 groups and 1,024 above that. They illustrate a constrained estimation problem. A method that does not have to meet the same constraint can be much better away from zero.

## Which estimates and decisions improve on 28 regression datasets?

The [primary comparison](../results/predictable_numeric/summary.csv) uses 32 distinct calibration inputs and the training 95th percentile. We average results on the upper and lower orientations of 28 datasets. High-gain MSE measures the squared error of estimating the **reduction in loss multiplied by the high-label indicator**, in training-range units. The denominator includes all examples. High MAE instead averages absolute errors **among high test labels**. A good estimate of the first quantity need not lead to the best value of the second.

| Gain estimate | Overall MSE × 10⁶ | High MSE × 10⁶ | Overall MAE | High MAE | Joint wins / 56 | Both repeats |
|---|---:|---:|---:|---:|---:|---:|
| Observed | 188.88 | 11.732 | .04255 | .08064 | 30 | 27 |
| Integrated model | 132.41 | 6.946 | .04160 | .08532 | 46 | 45 |
| P145 | 177.02 | 8.162 | .04192 | .08318 | 43 | 42 |
| P150 | 175.28 | 7.289 | .04186 | .08238 | 43 | 40 |
| P153 | 131.55 | 6.352 | .04162 | .08492 | 47 | 46 |
| Budget 1/4 | 131.24 | 5.443 | .04167 | .08281 | 46 | 43 |
| Budget $1/\sqrt n$ | 130.82 | 5.605 | .04164 | .08346 | 46 | 44 |
| Fixed $1/\sqrt n$ observed share | 130.10 | 5.807 | .04160 | .08334 | 46 | 42 |
| Fixed half | 139.53 | 5.929 | .04191 | .08034 | 41 | 38 |
| Plug-in | 147.43 | 6.923 | .04183 | .08733 | 44 | 39 |

Wins in this table require lower high MAE and no higher overall MAE vs the reference forest. Both repeats means meeting the same condition separately in each. The **budget** changes the full adaptive rule. Only the two rows marked fixed apply the same fraction to all observations. The original 342,720 results from P151 reproduced exactly after reading the saved decimal values for all shared columns and matching the order. The observed row uses every grouped record as in P145.

P153 estimated high gains with 45.9% less error than direct observation, 22.2% less than P145 and 8.6% less than the integrated model. Each comparison retained its direction after [dropping any one dataset](../results/predictable_numeric/leave.csv). Against the integrated model, P153 improved this estimate in 46 directions and lost in ten. It won both **forecast** criteria in 19 directions, lost both in five and made a trade or tied in the rest. Against the fixed $1/\sqrt n$ share, these last counts were eight wins and 14 losses. [Direct comparisons](../results/predictable_numeric/direct.csv) report the other baselines.

When calibration had no high examples, P153 and the integrated model each passed 44 of the 53 represented directions, P145 passed 38, direct observation 17 and the plug-in 16. These are selected subsets of repeated draws. Each uses the original reference and the original fallback. They are not 53 independent tests.

**Calibration size changes the conclusion.** At 128 groups in the 95th-percentile task, observed, P145, P153 and the 1/4-budget rule gave 4.021, 3.646, 4.239 and 2.979 in the same high-MSE units. With full calibration they gave 2.768, 2.584, 2.743 and 2.261. At the 99th percentile with 128 groups the figures were 2.150, 1.785, 2.718 and 1.637. P153 typically placed very little weight on a high-label residual. The [mean weight](../results/predictable_numeric/precision.csv) at the primary setting was .02674. Full activation occurred on 2.14% of orders.

## Earthquake evidence

[Small retraining](../results/predictable_risk/pilot) uses the same deadline-specific candidates as P145. The three independent training, calibration and evaluation roles repeat across folds. The high cutoffs, reference of three mixture networks and order of comparisons are unchanged. These are fitted applications of a theory with stronger conditions.

* **GEOFON**. At 1, 3 and 5 seconds, high MAE fell by 15.23%, 22.48% and 26.18%, and overall MAE by 4.95%, 6.03% and 6.85%. All three passed the simultaneous descriptive check. P145 reduced the high error further, at a cost to the overall error relative to P153. Mean weight on actual high-gain discrepancies was .0075. The corrected distribution alone gave 20.41% high and 5.99% overall reductions on average.
* **Chile**. High MAE fell by 51.44%, 69.41% and 74.07%, and overall MAE by 1.06%, 4.92% and 7.42%. P153 passed against P145 and the tilted endpoint at each deadline, against the observed-only choice twice. The corrected distribution alone gave 63.37% high and 3.64% overall reductions on average. Mean high weight was .0302. All three gains against the original reference survived equal event weighting and every single-sequence deletion. None passed the simultaneous check. There were eight high sequences.

Across those six comparisons P153 increased error on 175 high recordings counted separately per deadline. It added 404 correct and 955 incorrect crossings of the high cutoffs and removed none. These are changes in point predictions at known arrivals. They are not estimated early-warning rates.

On **[INSTANCE](../results/predictable_risk/pilot/instance_ledger.csv)** high MAE fell by 38.83%, 44.24% and 51.81%, and overall MAE by 3.74%, 5.43% and 6.61%. Both changes survived simultaneous limits at 3 and 5 seconds. The separate worst-error band failed at 5 seconds. The method won both objectives against the tilted endpoint, P58 and P66 at all three deadlines and against P145 at none. It added 4,353 false threshold crossings and made 246 high-label errors worse across deadlines.

The main caveat is **conflicting predictions for the same event**. If stations disagree, they cannot all give the true law of their common label conditional on every station. [A new estimator](paired-oracle.md) asks only for agreement in the mean of each measured contrast. That condition can still fail under model error or location shift.

## Complete smaller retraining comparison

P153 met both point targets against the three-mixture reference in **15/15** comparisons. It did so against the equal pool, the distance-supervised estimator, the ordinary comparison and fifteen ordinary mixtures in all 15. The comparison to [P145](exchange-results.md) was five joint wins and two joint losses. Against P145 with all substitutions removed, it was two wins and two losses. Other outcomes include ties and tradeoffs. Archive and later-year tests are separate.

| Deadline | Overall MAE, equal datasets | High MAE, equal datasets | Overall MAE, pooled records | High MAE, pooled records |
|---|---:|---:|---:|---:|
| 1 s | −3.42% | −31.77% | −3.22% | −11.62% |
| 3 s | −5.19% | −40.07% | −4.65% | −13.41% |
| 5 s | −6.48% | −44.00% | −5.71% | −14.26% |
| All deadlines | **−5.03%** | **−38.61%** | **−4.47%** | **−12.96%** |

Each deadline includes 3,882,597 test recordings, with 86,861 high. The pooled changes are ratios of summed errors. Taiwan contributes 82,763 high recordings. The per-deadline table averages the five individual percentage changes in the two equal-dataset columns. The bottom pooled row pools over deadlines too.

* On [STEAD](../results/predictable_risk/pilot/stead_ledger.csv) high MAE fell 43.62%, 53.48% and 56.87% and overall MAE fell 5.02%, 6.63% and 8.17%. All three passed the simultaneous limits.
* On [Taiwan CWA](../results/predictable_risk/pilot/cwa_ledger.csv) high MAE fell 9.72%, 10.71% and 11.07% and overall MAE fell 2.31%, 2.92% and 3.35%. Only the five-second estimate passed those limits.
* Across all five, 15/15 passed under equal event weighting and removal of any one sequence, 9/15 passed the simultaneous descriptive limits and 14/15 the separate worst-residual band. Over all recording–deadline pairs, 198,093 high errors improved and 62,490 worsened. There were 44,635 additional false crossings and 34,353 additional true crossings of the catalogue cutoffs. Repeated views of one earthquake are not independent trials.

### What did the new part add?

Compare with the corrected histogram alone. P153 changed the recorded constituent pair or interpolation weight by more than numerical tolerance in 58 of 75 fold–deadline fits. It won both point criteria in nine of 15 comparisons and lost both in none. The histogram alone also passed 15/15 against the reference, averaging 4.69% less overall and 36.31% less high error. The plug-in rule of [P154](protocol-154.md) passed all 15 as well, averaging 4.86% less overall and 39.55% less high error. P153 had two wins and two losses against it. The proposed estimator is not a universal winner.

High-label weights on the measured discrepancy averaged only .0102 on STEAD and .0476 on CWA across calibration blocks and deadlines. On the 75 outer test folds, mean squared error for high pair differences was 18.38 for P153, 18.45 for the corrected histogram, 17.54 for P145 and 14.45 for observed gains, in millionths of squared magnitude. Ordinary pair differences gave 1,861, 1,832, 2,535 and 2,531 in the same units. The observed high comparison was **better** on average, unlike the small numerical panels. Fold-to-fold changes in the refitted candidates and small high counts matter. Do not credit the gain estimation theory for all of the predictive improvement.

## Reproduction

After [setting up the common numerical benchmark](benchmark.md), the [P145 inputs](exchange-results.md) and the [earlier models](yardstick.md), run the following commands. Individual prediction tables and repeated per-draw arrays stay local. Summary files include the orientation-level values, direct comparisons, leave-one-dataset-out and weighting diagnostics.

~~~sh
python -m experiments.predictable_checks
python -m experiments.predictable_numeric
python -m experiments.predictable_audit geofon chile instance stead cwa --scale pilot --study "$STUDY"
~~~
## Later events and full training

These comparisons were specified in [P155](protocol-155.md) after examining earlier versions on these sources. A pair in the table gives percentage changes in overall and high MAE against the three mixture networks, in that order. Each entry passed both point criteria. The last column counts the simultaneous descriptive checks for each set of networks. Overlapping records make these rows dependent.

| Test | 1 second | 3 seconds | 5 seconds | Simultaneous |
|---|---:|---:|---:|---:|
| [Full GEOFON](../results/predictable_risk/full/geofon_ledger.csv) | −3.80 / −15.12 | −5.61 / −21.95 | −5.90 / −23.76 | 3/3 |
| [Later Japan](../results/predictable_risk/time/knet_ledger.csv) | −15.49 / −12.14 | −23.48 / −32.71 | −24.83 / −38.56 | 2/3 |
| [Japan rotation](../results/predictable_risk/rotate/knet_ledger.csv) | −8.39 / −11.71 | −13.84 / −26.60 | −15.93 / −33.56 | 3/3 |
| [Later USGS, capped](../results/predictable_risk/primary/mlaapde_ledger.csv) | −2.82 / −3.97 | −2.93 / −7.16 | −3.17 / −10.99 | 1/3 |
| [Same fits, enlarged USGS test](../results/predictable_risk/enlarged/mlaapde_ledger.csv) | −3.27 / −6.55 | −3.14 / −6.56 | −3.44 / −9.27 | 2/3 |

The [plug-in control](../results/predictable_risk/time/knet_other.csv) gave larger mean reductions in later Japan, 24.98% overall and 33.15% high vs 21.27% and 27.80%. In the rotation P153 added 571 false crossings and 890 true crossings. The later Japanese sample added 77 false and 350 true crossings. On full GEOFON the integrated model alone reduced overall MAE slightly more on average, 5.17% vs 5.11%, and high MAE slightly less, 19.52% vs 20.27%.

The capped USGS calibration period contained zero M6+ cases. Among the new M6 crossings, two at each deadline, **all six were false** in the primary evaluation. The [expanded evaluation](../results/predictable_risk/enlarged/mlaapde_alerts.csv) added 34 false and four true above the same threshold across deadlines. Lower high MAE alone is insufficient evidence of reliable alerts.
The [corrected California catalogue](../results/verified/predictable_risk/archive/ceed_local_ledger.csv) has 196 M5+ recordings of 21 earthquakes. P153 reduced overall MAE by 2.64%, 3.33% and 4.07% and M5+ MAE by 44.91%, 53.99% and 51.53%. All three passed against the equal pool as well as the original three mixtures and passed the simultaneous descriptive limits against the mixtures. The worst-residual band failed at one second. There were 825 additional false crossings and 43 individual increases in high-label error across deadlines. Against the same mixtures, using the [corrected histogram alone](../results/verified/predictable_risk/archive/ceed_local_other.csv) reduced average overall and high MAE by 3.34% and 50.23% vs 3.34% and 50.14% for P153. This is the within-catalogue comparison, separate from the future and transfer tests.
## Earlier fits and the larger chronological study

The [historical replay](../results/predictable_risk/archive) passed 15 of 15 against the original three mixtures, including at equal high-event weights and after deleting any individual sequence. Twelve passed the simultaneous descriptive limits. The worst-error band passed twelve as well, failing at all three deadlines in Italy. Against equal pooling the joint count was **six of fifteen**. These fits can have training overlap with the later decision calibration. They supplement the separate smaller retrainings.

| Historical comparison | Overall MAE change | High MAE change | Simultaneous passes |
|---|---:|---:|---:|
| [GEOFON](../results/predictable_risk/archive/geofon_ledger.csv) | −3.65% | −13.26% | 3 |
| [Chile](../results/predictable_risk/archive/chile_ledger.csv) | −3.62% | −49.03% | 3 |
| [INSTANCE](../results/predictable_risk/archive/instance_ledger.csv) | −1.98% | −39.95% | 1 |
| [STEAD](../results/predictable_risk/archive/stead_ledger.csv) | −2.29% | −35.51% | 3 |
| [CWA](../results/predictable_risk/archive/cwa_ledger.csv) | −.99% | −7.62% | 2 |
| Equal comparison weights | −2.51% | −29.07% | 12 |
| Pooled records | −1.72% | −9.04% | — |

P153 reduced 177,985 individual high-magnitude errors and increased 82,597 over all deadlines. It introduced 36,644 false and 25,111 true threshold crossings. The variant with a fixed quarter **budget** achieved −2.96% overall and −29.99% high on average, beat the primary estimate in four cells and lost in zero with two ties. The plug-in estimate gave −2.92% and −29.61%. The same menu with direct integration achieved −2.52% and −28.74% and passed 15/15. The extra mechanism has little supporting evidence from these data.

In the [full USGS time split](../results/predictable_risk/uncapped/mlaapde_ledger.csv), P153 gave −1.11% / −4.57%, −1.84% / −9.83% and −1.97% / −13.64% at 1, 3 and 5 seconds. It improved both errors against equal pooling throughout and passed two simultaneous descriptive checks vs the original mixture. It passed no direct joint comparison against P137 or P145. Across deadlines it added 128 false and 18 true M6 crossings. The [plug-in method](../results/predictable_risk/uncapped/mlaapde_other.csv) gave −1.66% / −12.34% on average.
