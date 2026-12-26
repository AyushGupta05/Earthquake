# Learning with a shared uncertain magnitude

[Plan before scoring](https://github.com/AyushGupta05/Earthquake/blob/bea6941da705071f0d2e43fa3d3da4c07f7c5ae6/research/2026-12-20/docs/protocol-261.md) · [Inputs](transport-inputs.md) · [Theory](event-transport.md) · [Algorithm](../experiments/transport_fit.py) · [All tables](../results/transport_fit)

**P261 does not replace P248.** It reduced the mean error on large events more aggressively but missed the overall target. The strongest of its planned variations removed the offsets. Against the original three networks that version met the paired MAE requirement at every deadline in all five catalogues, both in a smaller retraining and on the historical models. Against equal pooling it passed all 15 smaller comparisons and only 10 historical ones. [P248](grid-results.md) passed all 30 against both references.

## Accuracy on all recordings and on high magnitudes

The first four numbers are percentage changes, averaged equally across the 15 catalogue and deadline pairs. Each entry gives overall / high MAE. Pass counts require nonincreasing overall and strictly lower high MAE against **each** of the original three-mixture reference and the equal pool of 15 networks. The stress columns repeat this after allowing every event its own worst common label within half the calibration label step, including threshold crossings. GEOFON had no detected grid and zero movement in that check.

| Rule | Smaller vs three | Historical vs three | Smaller passes | Historical passes | Smaller stress | Historical stress |
|---|---:|---:|---:|---:|---:|---:|
| P248 | −5.50 / −32.52 | −3.16 / −15.99 | 15 | 15 | 15 | 11 |
| Rounded quarter step | −2.90 / −16.68 | −2.56 / −12.97 | 15 | 15 | 15 | 11 |
| P261 | −3.46 / −45.04 | −2.60 / −23.53 | 14 | 8 | 14 | 4 |
| No offsets | −5.33 / −41.79 | −2.96 / −21.45 | 15 | 10 | 15 | 7 |
| First stage only | −5.63 / −21.81 | −3.19 / −11.59 | 15 | 11 | 15 | 9 |
| Independent station labels | −3.45 / −45.02 | −2.60 / −23.47 | 14 | 8 | 14 | 5 |
| Fixed high membership | −3.46 / −45.01 | −2.60 / −23.53 | 14 | 9* | 14 | 5* |
| Observed labels only | −3.42 / −45.22 | −2.56 / −28.22 | 14 | 6 | 14 | 4 |
| One weight vector and one offset | −3.59 / −43.44 | −2.64 / −21.78 | 14 | 8* | 14 | 6* |
| No rounded or prior actions | −3.46 / −45.04 | −2.60 / −23.53 | 14 | 9* | 14 | 5* |
| Offset alone | −.55 / −8.43 | −2.03 / −7.18 | 1 | 0 | 0 | 0 |
| Offset alone, observed labels | −.53 / −8.55 | −2.03 / −7.27 | 0 | 3 | 0 | 0 |
| Ordinary correction | −6.08 / −18.91 | −3.08 / −12.29 | 15 | 9 | 15 | 9 |
| High proposal alone | −5.48 / −42.31 | −2.82 / −26.51 | 15 | 8 | 15 | 7 |

\* Raw unrounded counts include a numerical tie on historical INSTANCE in those cells. Subtract one from each starred count if at least one affected high forecast must move by more than $10^{-9}$. Full P261 also made no material change there at one second and failed the paired comparison. The fitted weights and all scores are retained. The frequencies above describe explored data and include no adjustment for developing the methods on these outcomes.

### What did the extra complexity buy?

**Sharing one label** made a real difference to the mathematical decision problem in [constructed examples](transport-checks.md). Its added value for the earthquake task looks small. Compared with independent station labels the pass counts were unchanged, and the high MAE changes against the three networks differed on average by under .07 percentage point on each panel. This experiment provides weak support for a paper centered on an empirical advantage from shared labels.

**Allocating more of the gains to high labels** came at a cost. Relative to P248, P261 lowered high MAE in all 15 smaller and 12 historical comparisons. It raised overall MAE in all 15 comparisons on each panel. The version without offsets lowered both errors relative to P248 in only 5 smaller and zero historical comparisons. On full [GEOFON](../results/transport_fit/full/geofon_scores.csv) that version won both directly against P248 at all three deadlines, averaging −1.05% overall and −4.05% high. It is important that these are the same earthquakes seen with different training budgets.

**Pooled effects are much smaller.** Against the three mixtures, the no-offset change in total error divided by baseline total error was −4.84% overall and −14.88% high on the smaller fits, and −2.11% and −3.84% historically. Taiwan dominates the high recordings. Its high error reductions are smaller than Chile's. For a fixed reporting policy, equal-cell and pooled error changes answer different questions.

**The residual tail is separate.** Against the three mixtures the no-offset version passed the MAE tests and avoided increases in the mean of the worst 1–5% of errors in 13/15 smaller and 15/15 historical comparisons. The misses were smaller INSTANCE at 3 and 5 seconds. Requiring both baselines leaves 12/15 and 4/15. The corresponding P248 counts are 15/15 and 5/15. Sequence jackknife upper limits against the original mixtures supported both no-offset changes in 10 smaller and 12 historical comparisons. They treat the fits as fixed.

### Where did it fail?

No-offset changes in MAE against equal pooling in **magnitude units**, overall / high. Negative values favor the proposed correction.

| Historical | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| [GEOFON](../results/transport_fit/archive/geofon_scores.csv) | −.02584 / −.17044 | −.01950 / −.23184 | −.02064 / −.23562 |
| [Chile](../results/transport_fit/archive/chile_scores.csv) | −.00009 / −.40883 | **+.00004** / −.21179 | −.00024 / −.22650 |
| [INSTANCE](../results/transport_fit/archive/instance_scores.csv) | **0 / 0** | −.00001 / −.02908 | −.00001 / −.00832 |
| [STEAD](../results/transport_fit/archive/stead_scores.csv) | −.00016 / −.15730 | −.00037 / −.14887 | −.00041 / −.14630 |
| [CWA](../results/transport_fit/archive/cwa_scores.csv) | **+.00064** / −.02017 | **+.00104** / −.02495 | **+.00069** / −.02353 |

P261 with offsets lost on [smaller Chile](../results/transport_fit/pilot/chile_scores.csv) at 1 second. In historical CWA even the first stage raised all-record MAE against equal pooling at all three deadlines. That points to a calibration-to-test discrepancy that was already present before the tail objective. A fit that can pass its training constraints does not ensure a population improvement.

## Calculation

Use two sets of convex weights on the six [reports](transport-inputs.md), with a bounded shift on each, and interpolate based on the location of the pool relative to the threshold. The [plan](protocol-261.md) specifies the interpolation. Subtract the pool from each alternative to write every forecast as $p_i+x_i^T\beta$, with $\beta$ in a product of capped simplexes and intervals. All mass left over goes to the pool. In the version without offsets remove the last coordinate of each group.

For each calibration record the adversary chooses a possible catalogue, holding all reports of the same event to the same outcome. Let $A$ be the largest paired excess MAE against p and $H$ the largest paired excess on high labels with membership recomputed. These convex functions have separate maximizing catalogues. Use the [event sweep](event-interval.md) to find one maximizing label assignment for each. With weights renormalized over its selected set the gradient of one active linear piece uses $\sum_i w_i x_i\,\mathrm{sign}(a_i-y_i)$. Zero at a tie is a valid subgradient. Add the corresponding supporting plane to a small linear program.

First minimize $A$ under $H\le0$. Retain half the achieved gain and then minimize $H$ under this all-record cap. In the relaxation the nonnegative weights on the minimized objective's planes sum to one, with additional nonnegative weights on the constraint planes. The resulting weighted average plus the weighted constraint violations lower bounds the objective on every feasible point. Minimize that affine function directly by taking the most negative coefficient or zero in each simplex and the signed endpoint in each box. Compare with the exact worst risk of the incumbent. This yields a numerical bracket on each optimum.

### Numerical issue and verification

The first implementation stopped on the no-offset historical INSTANCE calibration at 3 seconds in fold 4. A cap overshoot of about $9.03\times10^{-9}$ had passed the initial tolerance. The marginal cost of the cap exceeded 4,000 and the resulting inversion of the objective bound was material. Some initial pilot and full GEOFON results were already visible. We retained the plan, scaled the optimization, checked the dual value directly over the weight set, interpolated toward a feasible solution and required slack of at most $10^{-13}$ for accepting a new point. We [recorded the change](../results/audit/corrections.json) and reran every comparison. All numbers here use the corrected implementation.

The maximum discrepancy on [512 independent small programs](../results/transport_fit/checks.csv) was below $1.3\times10^{-15}$ for both stages. Across 2,970 calibration stages the largest optimization gap was below $10^{-7}$ and the maximum measured constraint violation was below $2.1\times10^{-16}$. The 1,353 matched comparisons replayed the worst labels to within $1.8\times10^{-15}$. Every refitted station estimate was reproduced exactly from the serialized coefficients before scoring.

### Reproduction

After [P260](transport-inputs.md) run

~~~sh
python -m experiments.transport_checks
python -m experiments.transport_audit --scale pilot geofon chile instance stead cwa
python -m experiments.transport_audit --scale archive geofon chile instance stead cwa
python -m experiments.transport_audit --scale full geofon
~~~

The [comparison script](../experiments/transport_audit.py) stores both stages, the directions and weights, the measured endpoints and sign counts for high records and threshold crossings. The [next question](protocol-262.md) is whether any choice in this class could pass the stress criterion.
