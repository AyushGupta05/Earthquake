# Can rare-target MAE improve without increasing overall MAE?

23 December 2026 · [Working paper](../artifacts/decision.pdf) · [Frozen criteria](decision-protocol.md) · [Reproduction](decision-release.md) · [Prior work](decision-related.md)

**Decision for NeurIPS or ICML — no-go on the empirical methods claim.** Both procedures passed every one of the 15 pilot earthquake comparisons against each neural reference. Each passed only four against an ordinary tree with the same available training labels. On four previously unused chronological tasks, each reduced high-target error in all four but increased overall error in three. The universal claim fails. A new experiment on the remaining large models could not undo these failures.

**Worth independent review — a narrower theoretical result.** An accurate distribution forecast can identify a near-optimal decision under an exact overall error constraint, yet leave it impossible to know whether that decision improves on a particular baseline. We derive rates, give an algorithm that can decline to change the baseline and study when independent validation data could supply its required error bound. The fitted earthquake methods have no such guarantee. Novelty and proof correctness still require independent assessment.

## What passed

A cell passes if its unrounded paired MAE change is **at most zero overall and strictly negative on high targets**, using the same test observations as the reference. High means an observed target at or above a fixed cutoff. It is distinct from selecting the largest prediction errors. The same procedure must work across every cell.

* **A, [P248](protocol-248.md)** starts a quarter of the way from a pooled median to a proposal for high targets, rounded to the inferred label precision. It learns how much farther to move subject to calibration constraints. Its simpler control stops at the rounded quarter step.
* **B, [P274](protocol-274.md)** trains a distribution with an added weighted loss on distance to the cutoff. A calibration rule can also use ordinary point fits. Its simpler control drops the added loss, keeping the continuous ranked probability score (CRPS) and the same selection rule.

The first and pooled references use three and 15 neural networks for earthquakes, and one forest and five pooled forests on the public tasks. The tree uses CatBoost with absolute loss, a fixed budget and the fit and calibration labels. It matches access to labels. The feature representations and training costs differ. “All three” counts passes against all three references within a cell. “After deletion” requires those passes to hold after deleting each single sequence or time block. The last column measures the added component separately.

| Panel | Method | First | Pool | Tree | All three | After deletion | Own control |
|---|---|---:|---:|---:|---:|---:|---:|
| [Earthquake pilot](decision-earth-results.md), 15 | A | 15 | 15 | 4 | **4** | 3 | 15 |
| | B | 15 | 15 | 4 | **4** | 3 | 4 |
| [Chronological](decision-shift-results.md), 4 | A | 4 | 4 | 1 | **1** | 0 | 1 |
| | B | 2 | 2 | 1 | **1** | 1 | 0 |
| [Larger fits](decision-scale-results.md), 6 | A | 6 | 5 | 3 | **2** | 1 | 4 |
| | B | 5 | 3 | 3 | **1** | 0 | 1 |
| [Shuffled blocks](../results/decision/tables/shuffle_decision.csv), 4 | A | 4 | 4 | 0 | **0** | 0 | 1 |
| | B | 3 | 2 | 0 | **0** | 0 | 0 |

The [decision file](../results/decision/tables/joint.csv) requires one procedure to pass all 15 pilot cells and all four chronological tasks against all three references, survive block deletion and beat its own control in at least eight and three cells respectively. The larger fits and shuffled blocks reuse observations. They do not increase the number of independent tests. Neither method met the first two requirements or the component requirement. No replacement was selected from the controls.

## Earthquakes at one station

At 1, 3 and 5 seconds after the supplied P arrival, the pilot covers 3,882,597 recordings per deadline. The 86,861 high recordings include many stations observing the same events. Taiwan alone supplies 95.28% of high records. [Both MAEs for every cell](decision-earth-results.md) and [unrounded paired differences](../results/decision/tables/earthquake_headline.csv) are available separately.

| Catalogue | High magnitude | A passed all references at | B passed all references at |
|---|---:|---|---|
| GEOFON | ≥7 | None | None |
| Northern Chile | ≥6 | None | None |
| INSTANCE | ≥5 | 1 s, 3 s | 1 s, 3 s, 5 s |
| STEAD | ≥5 | 3 s, 5 s | 5 s |
| Taiwan CWA | ≥5 | None | None |

Against the neural pool, averaging the 15 relative changes equally gives **−4.80% overall / −28.22% high** for A and **−4.36% / −40.75%** for B. Against the tree these become **+2.16% / −4.70%** and **+2.56% / −22.08%**. Pooling all recordings can disguise those losses. B's pooled changes versus the tree are −0.54% and −0.95% despite eleven failed cells. Only A on STEAD at three and five seconds cleared both simultaneous upper limits against all three references. The limits condition on fitted predictions and are descriptive after search.

The experiment shows an improvement over the neural baselines on these records. Its cause is less clear. Twenty-one of 77 recorded outputs, including the two candidates and simpler controls, passed all 15 point comparisons against both neural references. A's correction improved on its starting step in all 15. B improved on a point-only procedure in only two. In 23 of 75 assignments B issued exactly the point-only forecast.

Operational effects can point in opposite directions. At five seconds on INSTANCE, B increased correct high identifications from 304 to 1,419 out of 1,757 relative to the tree. False positives rose from 176 to 8,595. These are threshold crossings on selected earthquake recordings with a pick. They do not estimate the rate of false alerts in a live network.

## What changes with time and scale?

**Chronological transfer.** Beijing PM2.5 was the only task where either candidate cleared all three references. Both lost overall to the tree on Metro traffic, news shares and turbine emissions. In Metro the high subset was just 0.91% of test cases. A's roughly 67-unit improvement there could offset at most 0.62 units of extra error on the other cases. The actual increase was 11.86. This follows from the [exact decomposition](decision-diagnostics.md) of overall MAE. Severe imbalance makes a very large visible tail improvement compatible with a poor overall result.

B matched the simpler point and CRPS alternatives exactly in seven of eight public task and split combinations. In chronological Beijing it used its new distribution and gained on high error over CRPS, but lost overall. The rounded quarter step by itself already passed all four chronological comparisons to both forests.

**Larger networks.** In Chile, both candidates improved on the tree at every deadline. Neither did so in GEOFON. In Chile at one second, A reduced high MAE against the pool by 0.15723 but increased overall MAE by **0.00002175**. A small miss still counts. At five seconds B lost on both. The larger runs changed network width and epochs, and in Chile also training size.

**Numerical sensitivity.** We replayed 2,063,112 calibration and test prefixes individually on CPU. A's one-second Chile increase persisted at 0.00001954 with the original correction and 0.00000983 on refit. Removing 36 all-zero waveforms changed the batch increase to a 0.00005384 decrease. Even that apparent success reversed when one sequence was omitted. The original cohort stands. The [station audit](station-stability.md) also documents large changes in some individual outputs despite stable average comparisons.

## What may be publishable?

A correction that protects a teacher, a calibrated choice among candidate predictions and a cost-sensitive distribution loss each have close precedents. The [competitor audit](competitor-audit.md) and [priority assessment](decision-related.md) cover the closest comparisons and what they rule out. The study includes matched neural LDS, FDS and Balanced MSE controls, ordinary and reweighted trees, and adaptations of Learn then Test and Pareto Testing. The residual-zero experiment tests one idea in [TailMender](https://doi.org/10.1016/j.asoc.2026.116733). The complete TailMender and TC-DRO methods were not benchmarked. The local MagNet, AMAG and CREIME adaptations use matching waveform horizons but differ in supervision and architecture.

The strongest proposed contribution is an information limit for a particular constrained regression problem. Suppose a proposed action reports zero at two kinds of station. The reference reports −1 on the first and zero on the second, in units relative to the high cutoff. High labels occur exactly at zero. Other labels lie just below it. If all high labels occur at the first kind, the proposed action gains one on them. If all occur at the second, the gain is zero. With the same prevalence, the same forecast can be arbitrarily accurate in the integrated score in both populations. Reporting zero is optimal on high targets and feasible overall in both. **Choosing an optimal action can be easier than establishing its benefit.**

The [paper](../artifacts/decision.pdf) pursues this observation in three steps.

1. [Regret](constrained-regret.md), [cutoff mass](constrained-margin.md) and [certification](constrained-gain.md) give upper bounds and matching adverse examples under four forecast discrepancies. A supplement measuring distance to the cutoff can give vanishing decision regret while the worst missed gain stays of constant order. A probability term at the cutoff changes that conclusion.
2. An [observable condition on the reference](constrained-baseline.md) explains how the difference can close. The [finite algorithm](constrained-exact.md) tightens the ordinary loss budget, optimizes high loss within it and prices uncertainty where the high indicator jumps. If a positive improvement cannot be established, the certification rule returns the baseline. [Constructed checks](constrained-checks.md) cover 1,455 settings, including 135 also solved using rational arithmetic. Six differences in positive certificates came from tied optima with different penalties.
3. An [independent validation sample](constrained-validation.md) can bound excess forecast error for known finite input probabilities under stable conditional outcomes. Even a perfect forecast can require many observations. The order of the worst-case bound grows with the square root of the number of input types at fixed sample size until it saturates. The procedure needs independent repeated inputs, known design probabilities and a credible shift model. Grouping similar waveforms would change the problem.

This result is separate from empirical P274. The training grid, tagged labels and fitted score terms do not establish the theory's assumptions. Raw test loss includes outcome variability and cannot simply be inserted as an excess-score budget.

## Evidence and limits

* The [25-hour window](decision-window.md) opened on 22 December 2026 at 20:12:02 IST with a hard stop on 23 December at 21:12:02 IST. The planned analyses finished early. The [protocol](https://github.com/AyushGupta05/Earthquake/commit/c1d162c632b5bec7d77c07f7634e9e0219b6b5c0) and [implementation](https://github.com/AyushGupta05/Earthquake/commit/5d639ebe753e0eab53f0b206ed77d38db1c10787) preceded the new comparisons. All five earthquake panels had been explored repeatedly. [Both larger fits](decision-scale.md) reused their evaluation recordings. The separate Chile test partition stayed closed.
* The [UCI time splits](shift-data.md) were new to the project. All four chronological prediction sets were sealed before fitting the shuffled diagnostic. Both panels were sealed before test-error scoring. The shuffled fits reuse some chronological test records. None of the post hoc analyses changed a model, split, cutoff or decision.
* A second implementation checked both MAEs and eight primary contrasts per cell from individual predictions. The [public checker](../experiments/decision_public.py) verifies 1,920 score rows and 9,281 paired comparisons in the aggregate. A same-machine repetition matched 600 public prediction digests and 49 files exactly. This establishes repeatability on this platform. Independent scientific replication remains open.
* The final comparison launched no new accelerator or paid jobs. All 75 larger primary networks were available in each of GEOFON and Chile. Only eight of 60 extra ordinary mixture networks were available in Chile. The remaining 52, full-scale INSTANCE, STEAD and CWA, and a full single-record refit of B are missing. The public release omits waveforms, individual predictions and trained weights. [Reproduction instructions](decision-release.md) separate the public and data-dependent checks.

## Recommended next decision

Close the current empirical search. Do not use the reserved Chile test to tune a repair or purchase more compute to rescue the failed claim. The next investment with a clear decision attached is independent scrutiny of Theorems 1 and 2, their lower bounds and the closest constrained prediction literature. Drop or narrow the theory claim if an earlier result implies the separation or a counterexample breaks a stated rate.

If that review succeeds, a useful test of practical value would require a separately justified validation design where the score budget is estimable and a positive gain can be certified. Compare with direct paired validation of the same fixed decisions. A future general empirical claim would require new, untouched earthquake assignments at every deadline, the same strong ordinary and waveform references, prespecified treatment of silent signals, repeated training seeds and unrelated time splits. Preserve the full matrix of successes and failures. Further averaging or selecting a different output per cell would answer a different question.
