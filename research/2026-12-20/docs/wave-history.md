# What the waveform experiment inherits

26 December 2026 · [Protocol](wave-protocol.md) · [Five controlled experiments](wave-controls.md) · [Closest prior work](wave-priority.md)

**The strongest historical failure came from changing the reference model.** Two calibrated methods met both error criteria in all 15 cases against the original neural models. Each met them in just four against expanded CatBoost MAE. The new experiment asks whether learning from other stations during training can change that result when inference still uses one station.

The project calls its older finalists A and B in several reports. Here **P248** and **P274** identify those methods, reserving A and B for the new waveform routes. The model results below all predate these routes. **X** contains the original spectral, motion and station features. **F** adds fixed waveform shape measurements.

## How the evidence changed

| Earlier work | Finding that matters for the current study |
|---|---|
| [October study](https://github.com/AyushGupta05/Earthquake/blob/fa20323025f8ff9c94b0fde744bf6b30f0d8f03f/tailrisk/README.md) and [ablation review](https://github.com/AyushGupta05/Earthquake/blob/fa20323025f8ff9c94b0fde744bf6b30f0d8f03f/tailrisk/NOVELTY.md) | A waveform-dependent log-amplitude slope, a magnitude prior and distance marginalization already existed. Tail gains varied across catalogues. The free mixture won on Taiwan. In the capped tests, amplitude augmentation remained competitive. Supplying true distance or combining live stations changes the information available at inference. |
| [Sensor analysis](protocol-33.md), [P43](site-contraction.md) and [shared-label risk](event-transport.md) | Earlier work already learned station offsets from other recordings of the event. For the isolated quarter correction on historical Chile records, access to contemporaneous peers reduced overall MAE by 0.016642, averaged across deadlines. Imitating them from station and instrument alone saved 0.000010. P43’s convex-loss bound uses a shared event label and a specific averaging operation that leaves station weights invariant. It does not transfer to estimated offsets. |
| [21 December paper](../paper/opening.tex) and [evidence](../paper/evidence.tex) | The three-network deadline rule reduced overall and high MAE by 1.73% and 18.82% on average against the neural reference. A simple schedule gave 1.70% and 18.42%. The paper’s representation theorem concerns encoding many decisions in one probability law. It does not show that a waveform separates source from path. |
| [Tree comparisons](tree-reference.md) and [23 December decision paper](../artifacts/decision.pdf) | P153 passed 7/15 against all three earlier histogram boosters together. The later decision added CatBoost with access to the same fitting and calibration labels as the calibrated competitors. Of 77 outputs, 21 met both criteria against both neural references in every case. No alternative beat expanded CatBoost MAE on both criteria in more than five. |
| [Larger fits](decision-scale-results.md), [single-record replay](station-stability.md) and [transfer](decision-shift-results.md) | Both finalists beat the expanded tree in all three larger Chile comparisons and none in GEOFON. Neither passed all six against the pool. Small changes in numerical implementation mattered near the boundary. On four chronological UCI tasks, both reduced tail MAE against CatBoost in all four and increased overall MAE in three. Only Beijing passed all three references. Those tasks have now been examined. |
| [Information limits](direction-plan.md), [failed tests](direction-evidence.md) and [correction decision](correction-decision.md) | The information-distance selector passed against all references in 8/15, with five material gains. Studentized slack matched those counts. In a separate [worst-case calculation](direction-floor-results.md) on six projected suggestions × 15 cases, supplying the residual distribution and aggregate ordinary saving certified a 5% high improvement in 0/90. Adding a high-movement summary raised this to 2/90. Those limits concern specified summaries and uncertainty sets. |

The [first pull request](https://github.com/AyushGupta05/Earthquake/pull/1) merged the decision study. The [second pull request](https://github.com/AyushGupta05/Earthquake/pull/2) contains the follow-up. The [pre-waveform snapshot](https://github.com/AyushGupta05/Earthquake/tree/560a609797872be1a5b9a6fcf9d07e64e64cc8f8/research/2026-12-20) fixes the historical record. The [project index](experiment-index.md) and [reproduction guide](direction-reproduce.md) retain the earlier experiments.

## What the 4/15 means

The [unrounded pilot summary](../results/decision/tables/earthquake_summary.csv) compares each method to the same expanded CatBoost MAE. Each comparison needs overall MAE no higher and high-label MAE strictly lower. The deletion check repeats both requirements after every single-sequence omission, keeping fitted models fixed.

| Earlier output | Overall protected | Tail lower | Both | Both after every deletion |
|---|---:|---:|---:|---:|
| P248, calibrated projection | 5 | 8 | 4 | 3 |
| P274, distance-to-cutoff loss and selection | 5 | 12 | 4 | 3 |
| Expanded CatBoost RMSE | 11 | 4 | 2 | 2 |
| Raw-feature neural label distribution smoothing (LDS) | 0 | 15 | 0 | 0 |
| Raw-feature neural feature distribution smoothing (FDS) | 5 | 4 | 3 | 1 |
| Raw-feature neural Balanced MSE, batch Monte Carlo | 0 | 15 | 0 | 0 |

The controls are [local implementations](decision-protocol.md). Here the mixture uses three networks and the pool uses 15. P248 uses the original batch implementation. Raw features mean 54 engineered channels and station descriptors. MagNet, AMAG and CREIME were adapted to the available prefix and trained with different supervision and compute. The paired wins against them cannot rank the original published systems. The residual-zero control omits parts of TailMender. Learn then Test and Pareto Testing were adapted to selection among fixed predictions. See the [competitor review](competitor-audit.md) and [per-case results](decision-earth-results.md).

There is also a cost to shifting forecasts upward. On INSTANCE at 5 s, P274 increased high-label hits from 304 to 1,419 and false crossings from 176 to 8,595 relative to the expanded tree. These [counts](../results/decision/tables/earthquake_metrics.csv) are conditional on detected records with supplied picks. They cannot estimate live false-alert frequency.

### What hindsight could buy

A fixed 5% step from CatBoost toward P274, found during exploration, passed both criteria against the tree in 15 cases, against all three historical references in 12 and the additional 5% tail-gain screen in zero. Choosing the best fraction separately in each case **with test outcomes** reached 15 joint passes and eight material passes. Allowing different upward and downward fractions reached nine material passes. Neither family reached the material target on GEOFON or Taiwan at any deadline. These [ceilings](../results/correction/ceiling.csv) constrain those two blending families on those predictions. A fitted model could perform differently.

All 15 tail wins for the two-fraction optimum survived every single-sequence omission. **None of the 15 overall protections survived every omission.** At a binding cap, dropping any sequence that made a net saving can expose a loss elsewhere. False crossings rose in 13/15 cases against the tree. See the [deletion and numerical checks](../results/correction/verification.csv).

The proposed [group-based sample bound](correction-theory.md) cannot justify a guarantee for the old CatBoost–P274 pair. A [necessary condition](correction-scope.md) fails in 10/15 cases. Seven have excessive ordinary deterioration and three have an unusually large ordinary improvement outside the theorem’s assumed absolute range. The other five remain undecided.

## How much training correspondence is actually available?

The first columns use the [entire evaluation cohort](../results/decision/tables/earthquake_support.csv). The last columns describe **only E**, the uniform fitting role used to learn the representation at full pilot support. The disjoint **P** role supplies extra labels for fitting the final trees. Ranges run over the five outer assignments. High sequences in E count sequences with any sampled high record. Percentages count distinct event–station visits whose event has at least two or three sampled stations in E, divided by all distinct visits in that role. They include ordinary and high events. Triples are required for the directional distance targets.

| Catalogue | Cutoff | High records | High events | High sequences | High sequences in E | ≥2 stations in E | ≥3 stations in E |
|---|---:|---:|---:|---:|---:|---:|---:|
| GEOFON | 7 | 562 | 50 | 46 | 27–28 | 99.70–99.97% | 98.70–99.76% |
| Northern Chile | 6 | 103 | 12 | 8 | 2–5 | 53.14–60.30% | 17.36–22.96% |
| INSTANCE | 5 | 1,757 | 31 | 11 | 3–9 | 66.56–76.76% | 39.12–53.54% |
| STEAD | 5 | 1,676 | 718 | 456 | 35–50 | 14.13–15.85% | 2.18–2.52% |
| Taiwan CWA | 5 | 82,763 | 317 | 103 | 58–64 | 96.76–97.88% | 93.24–95.40% |

Each deadline has 3,882,597 records and 86,861 high records. Taiwan supplies 95.28% of the latter. Chile has only eight high sequences, and the largest accounts for 27.18% of high records there. Repeating the evaluation at three deadlines does not triple the number of independent earthquakes. In the quarter-budget experiment, four of the five Chile E samples retain just one rare sequence each. Spreading the same number of records across sequences cannot always increase that count.

The [STEAD preparation notes](https://github.com/AyushGupta05/Earthquake/blob/fa20323025f8ff9c94b0fde744bf6b30f0d8f03f/tailrisk/STEAD_DATA.md) distinguish original network labels from the merged catalogue magnitude. Across the sampled E and P roles in all four budgets, the range of the prepared target within each event was zero **after selecting one visit per station**. The check uses actual maxima and minima, including negative magnitudes. A preliminary maximum initialized at zero produced a spurious spread of 0.42 on STEAD. It is excluded here. Consistency of the assigned label cannot establish a perfect physical match. See the [source checks](protocol-55.md) and [exposure audit](exposure.md).

## Reuse and checks

* [P67 assignments](protocol-67.md), [code](../experiments/fresh_split.py) and [tests](../tests/test_fresh.py) bind disjoint sequence roles. The [waveform amendment](wave-controls.md) records the five split digests. To reproduce the support columns, use the full-budget E summaries from the function `support` in `experiments/wave_design.py`, taking `paired / distinct_rows` and `triples / distinct_rows` within each fold before taking extrema.
* The [prefix provider](../experiments/prefix_check.py) truncates at each deadline. The [spectral](../experiments/spectral.py) and [motion](../experiments/weak_motion.py) features supply the old 54 channels. The new views inherit the [sensor conventions](../tests/test_weak_motion.py) and station descriptors. Comparing X to F measures the fixed feature expansion. The ordinary and shuffled encoders are also needed to attribute any additional gain to grouping.
* The [expanded controls](../experiments/decision_controls.py), [control tests](../tests/test_decision_controls.py) and [forecast verifier](../experiments/decision_verify.py) define the historical reference. The [previous audit](correction-results.md) reconciled 1,920 scores and 9,281 comparisons and verified 38 prepared input files. The [public check](../tests/test_decision_public.py) works on aggregates. Re-scoring saved predictions on these panels remains exploratory. The separate Chile partition is outside this study.
