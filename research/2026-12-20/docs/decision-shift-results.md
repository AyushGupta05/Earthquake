# What happened on four new time splits?

[Design](decision-protocol.md) · [Data and limitations](shift-data.md) · [Code freeze](https://github.com/AyushGupta05/Earthquake/commit/5d639ebe753e0eab53f0b206ed77d38db1c10787) · [Run instructions](decision-run.md) · [Full errors](../results/decision/tables/time_metrics.csv) · [Paired comparisons](../results/decision/tables/time_headline.csv)

**Both candidates reduced rare-target MAE on all four tasks against the ordinary CatBoost MAE model fitted with the same available labels. Both increased overall MAE on three.** Only Beijing passed the two criteria against all three fixed references. The projection in P248 improved both metrics over its quarter-step starting point on just one task. The new distance score in P274 did so over CRPS on none. The empirical claim fails the frozen test regardless of the outcome of the earthquake comparisons.

These are four public UCI datasets first used in this project after fixing the protocol. All chronological predictions were [sealed](../results/decision/time/seal.json) before the shuffled-block diagnostic was trained. That diagnostic was [sealed](../results/decision/shuffle/seal.json) before computing test errors for either design. No model, threshold or split was selected from these outcomes. The tables preserve full precision and include all controls. A pass requires a strict decrease in high-target MAE and no increase in overall MAE on the same rows.

## Where the errors changed

High means at or above the 99th percentile of the fitting outcomes. The first forest contains 64 trees. The pool takes the median after averaging five such predictive histograms. The expanded CatBoost uses fit and calibration labels with an ordinary absolute-loss objective. The procedures use different features and compute. The initial forest and its pool use only fit labels.

| Held-out period and units | Cutoff | High / test | High blocks / all | High prevalence in fit → calibration → test |
|---|---:|---:|---:|---:|
| Beijing 2014, µg/m³ | 411 | 96 / 8,661 | 12 / 53 | 1.01% → 1.56% → 1.11% |
| Metro 2017 onward, vehicles per hour | 6,729.2 | 139 / 15,246 | 61 / 92 | 1.00% → 0.66% → 0.91% |
| News, last fifth of publication days, shares | 31,500 | 96 / 9,112 | 21 / 21 | 1.01% → 0.99% → 1.05% |
| Turbine 2014–15, CO in mg/m³ | 9.652546 | 235 / 14,542 | 49 / 87 | 1.00% → 2.36% → 1.62% |

Blocks are seven-day periods or consecutive groups of 168 observations by year for turbine. The [support table](../results/decision/tables/time_support.csv) includes exact cutoffs, all role sizes and largest block shares. Weather and turbine variables are contemporaneous. Older news articles have had longer to accumulate shares. Time order alone does not establish covariate shift or a common forecasting horizon.

Each entry gives **overall MAE / high-target MAE** in the task's original units. The comparisons use unrounded losses.

| Method | Beijing | Metro | News | Turbine |
|---|---:|---:|---:|---:|
| First forest | 43.199 / 253.860 | 240.436 / 383.891 | 2,307.82 / 59,695.66 | 0.8760 / 4.3542 |
| Pooled forest | 42.526 / 243.440 | 239.020 / 381.574 | 2,288.31 / 59,611.49 | 0.8712 / 4.3236 |
| Expanded CatBoost MAE | 43.072 / 248.852 | 227.575 / 426.544 | 2,108.12 / 59,030.42 | 0.8360 / 4.0514 |
| Quarter step | 41.927 / 240.159 | 237.519 / 373.988 | 2,217.09 / 59,349.61 | 0.8543 / 3.9554 |
| **A · P248** | **41.554 / 242.847** | **238.716 / 359.402** | **2,217.30 / 58,563.97** | **0.8526 / 3.2375** |
| CRPS alone in B's selector | 41.404 / 225.909 | 257.926 / 379.009 | 2,214.88 / 58,450.72 | 1.1222 / 2.9952 |
| **B · P274** | **42.184 / 192.994** | **257.926 / 379.009** | **2,214.88 / 58,450.72** | **1.1222 / 2.9952** |

### The cost of helping the rare group

Let $p$ be the observed high fraction and let each difference be candidate minus reference. Then $\Delta_{all}=(1-p)\Delta_{below}+p\Delta_{high}$. If high MAE falls, the maximum increase in below-cutoff MAE compatible with the primary constraint is $-p\Delta_{high}/(1-p)$. This is an identity on the scored sample. No change to the pass rule or fitted forecasts is involved.

| Against expanded CatBoost | Overall change | High change | High helped / harmed | Actual change below | Maximum allowed below |
|---|---:|---:|---:|---:|---:|
| Beijing · A | −3.52% | −2.41% | 57 / 39 | −1.468 | +0.067 |
| Beijing · B | −2.06% | −22.45% | 89 / 7 | −0.271 | +0.626 |
| Metro · A | +4.90% | −15.74% | 80 / 59 | +11.861 | +0.618 |
| Metro · B | +13.34% | −11.14% | 91 / 48 | +31.068 | +0.437 |
| News · A | +5.18% | −0.79% | 78 / 18 | +115.300 | +4.967 |
| News · B | +5.06% | −0.98% | 87 / 9 | +114.068 | +6.172 |
| Turbine · A | +1.99% | −20.09% | 167 / 68 | +0.03025 | +0.01337 |
| Turbine · B | +34.24% | −26.07% | 168 / 67 | +0.30826 | +0.01735 |

The two rightmost columns use original units. On Metro, A saved 67.14 vehicles per high hour on average, but only 139 of 15,246 hours were high. The remaining hours lost 11.86 on average, over 19 times what the high improvement could offset. Beijing was the only task where *both* strata improved for both methods.

The largest residuals tell a different story. Turbine B reduced high-target MAE by 26.07%, yet the mean of its largest 1% of absolute errors rose from 7.862 to 10.779. At the threshold it correctly crossed on 211 of 235 high cases versus 147 for the reference, with 415 false positives versus 84. Metro A had 29 hits and 97 false positives versus 2 and 1. Beijing A registered no hits despite its two MAE gains. These are threshold diagnostics, with no validated operational alarm policy.

## Do the proposed components help?

| Comparison | A passes | B passes | A after each block deletion | B after each block deletion |
|---|---:|---:|---:|---:|
| First forest | 4 | 2 | 4 | 2 |
| Pooled forest | 4 | 2 | 2 | 2 |
| CatBoost MAE, fit labels alone | 2 | 1 | 2 | 0 |
| CatBoost MAE, fit and calibration | 1 | 1 | 1 | 1 |
| CatBoost MAE, residual using 50 summaries | 1 | 1 | 1 | 1 |
| All three primary references together | 1 | 1 | 0 | 1 |
| Own ablation, quarter step or CRPS | 1 | 0 | 0 | 0 |

Counts are out of four. Equal-task percentage changes against the pool were −1.91% / −8.23% for A and +8.18% / −13.52% for B. Against expanded CatBoost they were **+2.13% / −9.76%** and **+12.64% / −15.16%**. No MAE in one physical unit is combined with MAE in another.

* **Projection.** The unmodified quarter step passed all four tasks against both forests, including every single-block deletion. A beat that step only on turbine. Its overall difference of −0.00175 there became +0.00128 under one deletion. A's advantage against the pool also reversed on one deletion in Beijing for high MAE and in Metro for overall MAE. Calibration constraints on changes from an anchor do not bound the test change from an independent tree.
* **Scored distribution.** B's output hashes matched both the point-only P268 and the CRPS version in seven of eight task and split combinations. Only in chronological Beijing did it use an action from its new distribution, about 70.13% of the zero-premium median and 29.87% of the anchor. Relative to CRPS, overall MAE increased by 0.781 while high MAE fell by 32.915. The traffic and turbine time splits used the ordinary absolute-loss and 64-fold high-weighted point fits. These forecasts would have been issued without the new score. The scored-grid response clipping counts were 6 in Beijing, 40 in Metro and zero in the other two time splits. The shuffled turbine fit clipped two. Point fits, selection and evaluation used unclipped outcomes.
* **Forest representation.** In news, a single bin spans about 8,433 shares. Taking the unbinned first-forest leaf median reduced overall MAE from 2,307.82 to 2,114.29. Both candidates lost the overall comparison to this control while reducing high MAE. The control is useful for identifying a weakness of the original reference.

## Published ideas and simpler controls

We adapted training and decision rules to the same role assignments. The [audit](competitor-audit.md) describes the original methods and [protocol](decision-protocol.md) records the adaptations. No published score from another data split enters the table.

* The raw and summary MLP ensembles for LDS, FDS, both together and Balanced MSE with batch Monte Carlo each posted **zero joint wins against expanded CatBoost**. They fell on the overall criterion in every task, though summary BMC and summary LDS plus FDS improved high MAE in all four. The same tradeoff occurred for the residual-zero mechanism. That control implements one part of TailMender. It is insufficient for a claim against the full method.
* On the same comparison the raw MAE network won in Beijing for all three seeds. Summary MAE won on turbine for two of three. Those were the only five wins among the 36 individual neural controls across four chronological tasks. The ensemble results include both three-seed MAE controls. Of the 74 other outputs including individual seeds, no single one passed more than one task against expanded CatBoost on either design. Those outputs share data, components and sometimes exactly the same forecasts.
* Both the Bonferroni and Pareto Testing adaptations returned the unchanged pool in all eight evaluations. Tying the pool fails the strict high criterion. The empirical choice passed against the pool once in chronological order. A conservative calibration rule can avoid many changes while failing to make useful ones. Neither these observations nor the descriptive confidence bounds imply control after distribution shift.

## Verification and randomized diagnostic

The [independent scorer](../experiments/decision_verify.py) recomputed both MAEs for all 75 outputs per task and the eight primary paired comparisons per task, including single-block deletion extremes and limits. Its [largest absolute discrepancy](../results/decision/verification/shift.csv) was $2.92\times10^{-11}$ or less. No comparison changed sign under the three alternate arithmetic checks, including rounding predictions to float32. Neither candidate cleared both one-sided simultaneous limits against expanded CatBoost on any chronological task. The few independent time periods supporting some high averages limit precision. These sensitivity checks condition on the fitted forecasts.

With [shuffled whole blocks](../results/decision/tables/shuffle_decision.csv) A still passed four tasks against both forests, and B passed two. **Neither passed any task against all three references.** Their mean changes against expanded CatBoost were +2.09% / −0.02% and +1.71% / +1.94%. Different training periods, prevalences and thresholds make this a diagnostic on the same source records. It supplies no extra independent testing tasks.

[Time decisions](../results/decision/tables/time_decision.csv) · [All time contrasts](../results/decision/tables/time_summary.csv) · [Randomized contrasts](../results/decision/tables/shuffle_summary.csv) · [Randomized errors](../results/decision/tables/shuffle_metrics.csv)
