# How to navigate the experiments

The original study and its checkpoints are read-only inputs. This folder contains the new decisions, auxiliary networks, matched controls, analyses and reproducing code. The protocol numbers mark development order. They include controls, sensitivity studies and failed hypotheses.

[P267](threshold-means.md) studies which weighted squared-error regressions are sufficient for a changing high-label cost. See the [checks](threshold-checks.md), [matched point controls](protocol-268.md) and [station test](protocol-269.md).

[P263](radial.md) calculates relative conditional MAE under a central probability constraint. [Numerical checks](radial-checks.md) include an example where averaging conditional differences gets the sign wrong. [P264](radial-fit.md) tests fitted steps from the rounded starting point. [P265](radial-line.md) tests the simpler rule's ingredients. [P266](tree-reference.md) repeats the comparison against three boosted tree models on the same smaller splits.

[P261](transport-fit.md) uses one unknown label per event when choosing the weights and offsets of a station forecast. [P262](descent-results.md) asks whether those weights can improve the comparison at all.

[P259](event-transport.md) relates paired excess loss under one common label to a convex-order projection and ordered matching. [Numerical comparisons](transport-checks.md) use independent coupling and flow solvers. [P260](transport-inputs.md) reconstructs the earlier calibration decisions for learning with this loss.

[P257](event-interval.md) checks when moving one shared label per earthquake reverses either MAE. [P256](interval-tail-results.md) evaluates a separate upper-tail criterion with interval labels. Its [sweep and converse](interval-tail.md) lead to [P258](label-spectra.md) on comparing spectral risks under randomized labels. See the [sharp gap and algorithm](label-gap.md) and [numerical checks](label-checks.md).

[P255](hull-results.md) asks which gains required moving beyond every family median, with test-label access for the challenger and separate checks for offsets and fold-specific weights.

[P253](shortfall-library.md) studies an optimized reference under mixing and a range of upper tail sizes. See the [one-reference inverse](shortfall-inverse.md), [worst-case query error](shortfall-complexity.md) and [checks](tail-query-checks.md). [P254](hindsight.md) checks whether an oracle could recover P248's gains with a simpler blend and measures shortfall against optimized references.

[P251](grid-run.md) is the shortest route from the prepared inputs or saved network states to P248. [P252](protocol-252.md) fixes a separate earlier USGS cohort for the same method. The [earlier-period guide](earlier.md) reports all three primary passes on 55,588 recordings, the loss in worst residuals against equal pooling and the reproduction steps.

[P248](grid-results.md) starts from a rounded quarter step toward the proposed correction, then uses both types of protection. [P249](paired-learning.md) gives statistical bounds for changes in extreme error and [numerical checks](paired-learning-checks.md). [P250](grid-transfer.md) evaluates the method on 53 tabular datasets.

[P245](class-results.md) introduces separate protections for smaller and larger earthquakes. [P246](pool-results.md) uses the stronger equal-pool reference instead. [P247](sequence-radius.md) gives the exact sequence reweighting limits and both reference comparisons. Run these after [P243](projected-results.md) using the same input files.

[P244](common-mixture-results.md) measures the price of using a fixed predictive mixture over a menu of costs. See [the algorithm](common-mixture.md) for the small obstruction argument and the [general bound](mixture-price.md).

[P240](paired-shortfall.md) studies paired shortfall across a continuum of tail masses and possible population mixtures. The [checks](shortfall-checks.md) compare independent linear programs. [P241](shortfall-results.md) protects the band of residuals on calibration while targeting high-magnitude error in the original comparison. Run `python -m experiments.shortfall_replay geofon chile instance stead cwa --scale pilot --study "$STUDY"` after P235, then repeat with archive. [P243](protocol-243.md) allows different retained fractions within one fit.

[P238](regret-symmetric.md) gives a sharp example for symmetric norms. [P239](regret-geometry.md) studies the exact cost of ordering for a given norm. [P242](mixture-price.md) asks how much model regret may be lost when every user must get a quantile of the same mixture of the original laws.

[P237](regret-repair.md) studies the cost of issuing reports in the same order as their relative price on large outcomes. [Independent programs](repair-results.md) reproduce the comparisons and measure the price of sorting and running maxima. [P236](regret-reversals.md) gives movement limits and a line-segment theorem. The [sample and code](reversal-results.md) test heads before correction.

[P234](regret-order.md) asks when the robust report increases with the cost of missing a large event. See the [converse](regret-converse.md), [single proxy](regret-proxy.md) and [independent checks](regret-checks.md). [P235](regret-results.md) fits the competing models and equalizes their regrets. After P233 run `python -m experiments.regret_replay geofon chile instance stead cwa --scale pilot --study "$STUDY"` and repeat with archive.

[P233](refit-results.md) estimates the size of the ordinary distribution correction on separate sequences and uses a second batch of prices. Run `python -m experiments.budget_replay geofon chile instance stead cwa --scale pilot --study "$STUDY"` after P228, then repeat with archive. See the [calibration and grid code](../experiments/refit_grid.py). [P232](report-sequential.md) studies sequential partitioning. The [enumeration](sequential-checks.md) runs with `python -m experiments.two_query_checks --trials 1024 --divisions 128`.

[P229](coverage-design.md) studies the simultaneous loss of choosing one decision from a library. [P230](report-grid.md) proposes optimal fixed fitting costs. [P231](report-batches.md) derives an optimal conditional last batch and a proposed asymptotic minimax constant for two batches. See the [checks and prior work](report-results.md). Run `python -m experiments.report_checks --trials 2048`.

[P228](protocol-228.md) fits a histogram update using losses of decisions under two candidate distributions. See the [learner](../experiments/secant.py) and [replay](../experiments/secant_replay.py). The [derivation](secant.md) allows misspecification. In [tests](secant-results.md) a simpler control gave lower overall MAE in all 15 smaller comparisons.

[P225](price-coordinates.md) uses probabilities indexed by physical cutoffs to represent a family of ordered forecasts. [P226](price-design.md) chooses an averaging distribution for the sharpest worst-price guarantee. Run [the checks](price-checks.md) with `python -m experiments.design_checks`. [P227](class-design.md) gives each class its own conditional MAE. The [continuous optimum](class-proof.md) uses a correction near both endpoints.

[P216](universal-rank.md) computes a surrogate distribution per signal for all price choices. See the [universality limits](universal-limits.md) and [direct checks](universal-checks.md). [P211](rank-learning.md) and [P218](rank-population.md) separate estimation of the value from transfer of the decision. [P221](path-learning.md) learns a complete price path. [P222 and P223](path-population.md) test its transfer to known populations. [P224](price-aggregation.md) optimizes over a convex combination of rules.

~~~sh
python -m experiments.universal_checks
python -m experiments.rank_population
python -m experiments.path_population
python -m experiments.aggregate_checks
python -m experiments.aggregate_population
~~~

[P209](rank-game.md) models uncertainty in the probabilities of ranks that correspond to different physical magnitudes across signals. [P212](physical-transfer.md) solves the common physical case with exact application on the fitting panel. [P214](rank-results.md) and [P215](rank-transfer.md) measure issued decisions on observed outcomes. [P219](bridge-results.md) and [P220](bridge-transfer.md) measure the change to the ordinary median separately. The bridge commands require the preceding rank results.

~~~sh
python -m experiments.rank_checks
python -m experiments.interval_transfer
python -m experiments.physical_checks
python -m experiments.rank_replay geofon chile instance stead cwa --scale pilot --study "$STUDY"
python -m experiments.rank_replay geofon chile instance stead cwa --scale archive --study "$STUDY"
python -m experiments.rank_numeric ird
python -m experiments.rank_numeric ctr
python -m experiments.bridge_replay geofon chile instance stead cwa --scale pilot --study "$STUDY"
python -m experiments.bridge_replay geofon chile instance stead cwa --scale archive --study "$STUDY"
python -m experiments.bridge_numeric ird
python -m experiments.bridge_numeric ctr
~~~

[P202](coarse.md) uses signal ordering to decide what part of an existing forecast to keep. [P204](conditional-cuts.md) treats uncertain dependence between signal and true label. The [fast solver](interval-sweep.md) is checked against linear programs. The [seismic](protocol-206.md) and [regression](coarse-transfer.md) comparisons test its predictions.

~~~sh
python -m experiments.coarse_checks
python -m experiments.interval_transfer
python -m experiments.interval_checks
python -m experiments.order_witness
python -m experiments.coarse_audit geofon chile instance stead cwa --scale pilot --study "$STUDY"
python -m experiments.coarse_numeric ird
python -m experiments.coarse_numeric ctr
~~~

The [stronger converse](point-converse.md) uses only deterministic forecasts. The earthquake and regression commands require the fitted input probabilities and preceding controls. For the latter, add `--reuse` to aggregate completed task shards.

[P191](three-benchmarks.md) changes the final decision using separate comparisons on small and large events. [P192](protocol-192.md) specifies the [numerical checks](strata-checks.md), [P193](protocol-193.md) the earthquake comparisons and [P194](protocol-194.md) the external regression tests.

[P190](fast-recovery.md) examines how to combine a nearly optimal switch with recovery from a severely biased model. Its [numerical checks](fast-checks.md) include a failure for the unmodified response.

[P186](resolvent.md) uses all the factors of a test product and derives an exact threshold. [P187](resolvent-computation.md) analyzes the cost. The [checks](resolvent-checks.md) include a rational optimizer. [P188](protocol-188.md) and [P189](protocol-189.md) define the downstream comparisons.

[P183's derivation](switch.md) and [numerical checks](switch-checks.md) concern how much evidence of model error should trigger a full switch to measured comparisons. [P184](protocol-184.md) and [P185](protocol-185.md) test the resulting rules on [regression](switch-results.md) and earthquake data.

The latest tests distinguish gains on [a larger USGS sample](usgs-results.md#separate-fit-on-all-eligible-records), [estimation on 28 tasks](restart-results.md) and [a new 25-task comparison](ctr-results.md). Read the last one for a prespecified failure against a simpler baseline. The proposed covariance results are collected in [the leave-one-out calculation](leave-out.md), [evidence products](evidence-products.md) and [a rule based on measured energy](leave-guard.md).

## Primary question

Use the magnitude estimate from one three-component station record at 1, 3 or 5 s after the assigned P pick. Each reference prediction is the median of the original **mix_nll** distribution averaged over three independent initializations in the held-out sequence fold. Retain the archive’s magnitude grid, preprocessing and row weights for the historical comparison. Training may include distance as an auxiliary label. Inference may not use event location, a true distance, a later window or another station.

The high-label endpoint is MAE restricted to actual catalogue magnitude at least 5 in INSTANCE, STEAD and CWA, 6 in northern Chile, and 7 in GEOFON. The other endpoint is MAE on **all** records. Both are absolute errors in that catalogue's magnitude units. Differences throughout are method minus reference unless marked otherwise. An exact point pass requires a negative high-label difference and a nonpositive all-record difference **in the same cell**. A method passes the project if all 15 cells pass. The older +0.002 allowance is a secondary comparison.

For absolute errors among the worst predictions, the secondary criterion tests the whole 95–99% CVaR range with fractional inclusion at the boundary. That is a different meaning of tail from a large observed earthquake. Also inspect extreme-event weights, threshold crossings, changed-event counts, the frequency of individual large-event harm, effects just below the cutoff and uncertainty by sequence. Main analyses use the original folds. Alternate labels and independently cropped waveforms are distinct sensitivity tests.

## Main branches

| Test | What changes | Networks per prediction | Why it matters |
|---|---|---:|---|
| [P1](protocol-01.md) | Limit an upward movement with a pointwise CDF allowance | 15 | Provides a deliberately conservative local alternative |
| [P2](protocol-02.md) | Spend a share of estimated MAE improvement at a fitted tail price | 15 | Has a robust objective with a common least-favourable distribution |
| [P3](protocol-04.md) | Add a stop-loss constraint relative to the original prediction | 15 | Tests protection for large residuals as well as large labels |
| [P4](protocol-05.md) | Learn the sign probability and stress the two conditional magnitudes separately | 15 | Isolates directions where the median tends to underpredict |
| [P5](protocol-05.md) | Combine evidence from P3, P4 and a free-model floor | 15 | Tests stability when the statistical model is wrong |
| [P6](protocol-06.md) | Optimize worst-case conditional improvement under uncertain tail prevalence | 15 | Distinguishes unnormalized tail savings from conditional risk |
| [P7](protocol-07.md) | Learn an ordered amplitude likelihood and blend its tilted median with the reference | 6 | Tests whether improving the evidence itself moves the frontier |
| [P8](protocol-08.md) | Infer lower bounds on bounded positive residual moments and optimize a grouped correction | 6 | Reduces reliance on the entire posterior density |
| [P9](protocol-09.md) | Average the reference with tilted static and distance-supervised estimates | 9 | Simple complementary-model control |
| [P10](protocol-10.md) | Compete with all calibrated high-event rates respecting a specified ordering over groups | 6 | Separates score ranking from probability calibration |
| [P11](protocol-11.md) | Use quantile constraints to allocate separate movement lengths at each input | 15 | Exact worst-ordered-gain allocation with a small lookup table |
| [P12](protocol-12.md) | Use a running balance at each station and require competitiveness at each arrival | 15 | Replaces a fixed-distribution constraint with a sequential modeled expense constraint |

These counts include the reference. The catalogue-trained classifier or regression fit, table lookup, numerical transform and hardware latency have different costs. A 15-model probability pool contains 3 copies of each of mix, mixgr, eqgr, mixdgr and eqdgr. P11's **static** version uses 6 models and its **joint** version uses 18. P7–P10 include experimental smaller-width models with different inputs from the archived models. Comparisons with homogeneous ensembles are available on two smaller retraining runs, [GEOFON and CEED](protocol-03.md). Historical 15-model and 3-model comparison alone does not identify the value of a new loss or architecture.

## Later experiments

The first and second columns link to the local plans and the implementations or mathematical notes. Three and fifteen are counts of neural inferences per station prefix. Auxiliary regressions, training costs, model size and device latency are separate. Entries labelled “audit” score forecasts already fitted. P13 and P26 splits and their descendants use extra calibration labels and should always be marked as such.

| Test | Question and implementation | Neural inferences |
|---|---|---:|
| [P13](protocol-13.md) | Can a [measured expense](../experiments/ordered_budget.py) protect an entire set of possible rankings? | 15 |
| [P14](protocol-14.md) | Can a [gate](exposure-policy.md) protect different ways of weighting events by coverage? | 15 |
| [P15](protocol-15.md) | Does the waveform help estimate the cost of an [upward probe](probe.md)? | 15 |
| [P16](protocol-16.md) | What happens to the [probe](single.md) on the free mixture alone? | 3 |
| [P17](protocol-17.md) | Learn a [decision tree ensemble](coverage-curve.md) robust to changes in station counts | 15 |
| [P18](protocol-18.md) | Can [signed movements](signed-surplus.md) improve both endpoints of P15? | 15 |
| [P19](protocol-19.md) | [Adjust the whole posterior](coverage-tilt.md) to account for possible count weights | 15 |
| [P20](protocol-20.md) | Select a point or a complete schedule of [weighted medians](lattice.md) | 15 |
| [P21](protocol-21.md) | Choose between calibrated and original medians with [order constraints](../experiments/landmark.py) | 15 |
| [P22](protocol-22.md) | Can [separate high-cost regressions](../experiments/menu_projection.py) be put in order safely? | 15 |
| [P23](protocol-23.md) | Combine the [two lists](../experiments/cost_lists.py) with [price-specific projections](price-projection.md) | 15 |
| [P24](protocol-24.md) | [Approximate all trade-offs](frontier-certificate.md) with one bank of forecasts and measured gaps | 15 |
| [P25](protocol-25.md) | [Train ordered trees](../experiments/student.py) with a larger teacher available during training | 3 or 15 |
| [P26](protocol-26.md) | Optimize the geometric mean of [two worst-case gains](../experiments/robust_gain.py) | 15 or 3 |
| [P27](protocol-27.md) | Extract [prefix geometry](../experiments/directional.py) invariant to nonsingular channel mixing | features |
| [P28](protocol-28.md) | Evaluate [distance and attenuation](../experiments/geometry_fit.py) with and without invariant features | varies |
| [P29](protocol-29.md) | Could a [hindsight-tuned deterministic mixture](../experiments/benchmarks.py) match each decision? | audit |
| [P30](protocol-30.md) | [Select one family](../experiments/routing.py) before evaluating a network | 3 |
| [P31](protocol-31.md) | Follow a family of cost preferences with [delayed feedback](feedback.md) | 15 |
| [P32](protocol-32.md) | Protect both large earthquakes and [extreme residuals](../experiments/profile_stops.py) | 15 |
| [P33](protocol-33.md) | Compare measured [velocity and acceleration](../experiments/weak_motion.py) over a finite prefix | audit |
| [P34](protocol-34.md) | Can a station anticipate [agreement with another sensor](../experiments/peer.py)? | features |
| [P35](protocol-35.md) | [Correct around the pooled median](../experiments/centered.py) and compete with two baselines | 15 or 3 |
| [P36](protocol-36.md) | [Put all prices in order](finite-order.md) while protecting each user's expected loss | 15 |
| [P37](protocol-37.md) | [Balance local gains](../experiments/local_direction.py) in a quadratic approximation | 15 or 3 |
| [P38](protocol-38.md) | Add [stronger scalar controls](../experiments/strong_controls.py) on numeric regression tasks | audit |
| [P39](protocol-39.md) | [Freeze external comparisons](../experiments/paired_profiles.py) and assess station and sequence dependence | audit |
| [P40](protocol-40.md) | Separate [selection, relabelling and severity](../experiments/severity.py) | audit |
| [P41](protocol-41.md) | Learn with [joint uncertainty in labels, coverage and tail membership](revision-envelope.md) | 15 |
| [P42](protocol-42.md) | Incorporate the training panel's [magnitude resolution](../experiments/resolution.py) | 15 |
| [P43](protocol-43.md) | Distil [within-event movements](../experiments/site_diffusion.py) into a station correction | 15 or 3 |
| [P44](protocol-44.md) | Find the [first adverse revision radius](../experiments/joint_stress.py) for each frozen decision | audit |
| [P45](protocol-45.md) | Separate [station and waveform corrections](../experiments/site_steps.py) at two inference budgets | 15 or 3 |
| [P46](protocol-46.md) | [Revision tests on numeric tasks](../experiments/revision_benchmark.py) | transfer |
| [P47](protocol-47.md) | Favor inputs enriched for large earthquakes when interpolating between two forecasts | 15 |
| [P48](protocol-48.md) | [Independent earthquake calibration](../experiments/disjoint_audit.py) with a different learner | trees |
| [P49](protocol-49.md) | Estimate a [shared movement fraction](useful-vote.md) from useful distance on training labels | 15 |
| [P50](protocol-50.md) | Delete training sequences and test feasibility of a common interpolation fraction | audit |
| [P51](protocol-51.md) and [P52](protocol-52.md) | [Transfer](../experiments/transport_predict.py) to two older California panels | 15 |
| [P53](protocol-53.md) and [P54](protocol-54.md) | Recover [true source locations](../experiments/ceed_origins.py), repair the California grouping and check the other catalogues | audit |
| [P55](protocol-55.md) | Measure alarm, coverage and error changes on the original five | audit |
| [P56](protocol-56.md) and [P57](protocol-57.md) | Simplify P49 and [hold out sequences](../experiments/vote_split.py) for the final coefficient | 15 |
| [P58](protocol-58.md) | [Compact two-endpoint estimator](../experiments/compact.py) for one station | 15 |
| [P59](protocol-59.md), [P61](protocol-61.md) and [P62](protocol-62.md) | [Chronological transfer](../experiments/forward_predict.py) to the official 2024–25 California release | 15 and controls |
| [P60](protocol-60.md) and [P63](protocol-63.md) | Hold out whole sequences for **all** decision fitting, using a specified fallback on unsupported folds | 15 |
| [P64](protocol-64.md) and [P65](protocol-65.md) | Determine [optimal parallel depth](parallel.md) of the repair | theory |
| [P66](protocol-66.md) | Weight the specialist by [event–station connectivity](../experiments/connectivity.py) | 15 |
| [P67](protocol-67.md) | [Retrain](fresh.md) with separate training, calibration and evaluation sequences and [all five pilot results](pilot-results.md) | 3 or 15 |
| [P68](protocol-68.md) | [One clipped cutoff per pair](clipped-order.md) and a lower bound for a finite alphabet | theory and 15 |
| [P69](protocol-69.md) | [Three different likelihoods](../experiments/triplet.py), matching the network count of the free reference | 3 |
| [P70](protocol-70.md) | Evaluate all [monotone reporting rules](reporting-time.md) with shared scores | audit |
| [P71](protocol-71.md) | [Optimize against adaptive reporting](../experiments/time_game.py) with a computable upper bound | 3 or 15 |
| [P72](protocol-72.md) | [Integrate the upper probability directly](../experiments/survival_tree.py) and test numerical sensitivity of the trees | 3 or 15 |
| [P73](protocol-73.md) | [Finite messages](communication.md) for ordered forecasts under continuously varying prices | theory and audit |
| [P74](protocol-74.md) | [Test both endpoint choices](../experiments/endpoint_gates.py) before splitting | audit |
| [P75](protocol-75.md) | [Worst reporting policy](report-evidence.md) with independent clusters and evidence bounds | inference |
| [P76](protocol-76.md) | [Characterize classes](class-order.md) allowing ordered optimal forecasts, [enumerate witnesses](../experiments/class_audit.py) | theory |
| [P77](protocol-77.md) | [Combine two estimates](grid-fields.md) using a common rounding threshold and exact cuts | 3 or 15 |
| [P78](protocol-78.md) | [Schedule](interval-results.md) from conservative to full by time | 3 or 15 |
| [P79](protocol-79.md) | [Convex potential](interval-rule.md) for forecasts with different widths | 3 or 15 |
| [P80](protocol-80.md) | [Limit the width](interval-results.md) by training sequence concentration | 3 or 15 |
| [P81](protocol-81.md) | [Two directions of 28 regression tasks](interval-results.md#beyond-seismology) | 5 forests |
| [P82](protocol-82.md) | [Learn with a deadline constraint](interval-results.md) | 3 or 15 |
| [P83](protocol-83.md) | [Protect thresholds or every high label](boundaries.md) | 3, 5 or 15 |
| [P84](protocol-84.md) | Transfer of the deadline restriction to earlier and later California | 15 |
| [P85](protocol-85.md) | [One distribution across prices](posterior.md) and three-query contradictions | 3 or 15 |
| [P86](protocol-86.md) | [Full menu feasibility](menu-law.md) with median ties | 3 or 15 |
| [P87](protocol-87.md) | [Minimum number of distributions](menu-size.md) when the cutoff is known first | 3 or 15 |
| [P88](protocol-88.md) | [Conflict as a correction signal](menu-results.md) | 3 or 15 |
| [P89](protocol-89.md) | [Minimax mixtures and sharp relative compression](mixture.md) | theory |
| [P90](protocol-90.md) | [Can fitted residual corrections beat a fixed quarter step?](mixture-results.md) | 3 or 15 |
| [P91](protocol-91.md) | [No constant rules assumed, with integer certificates](compact-prices.md) | theory |
| [P92](protocol-92.md) | [Can a smaller step rescue the result?](mixture-results.md) | diagnostic |
| [P93](protocol-93.md) | [Two triplets with one shared member](five-results.md) | 5 |
| [P94](protocol-94.md) | [Greatest upward rule protecting every scale interval](scale.md) | theory |
| [P95](protocol-95.md) | [Test interval protection at three budgets](scale-results.md) | 3, 5 or 15 |
| [P96](protocol-96.md) | [Transfer to 28 numeric datasets](scale-transfer.md) | 5 or 9 forests |
| [P97](protocol-97.md) | [Protection from changes in recording counts](scale-coverage.md) | No new training |
| [P98](protocol-98.md) | [Joint coverage and scale tests](continuum-results.md) | 5 or 15 |
| [P99](protocol-99.md) | [Matched five-member controls and single replacements](../results/matched/) | 3 or 5 |
| [P100](protocol-100.md) | [All scales and largest-class characterization](continuum.md) | No new training |
| [P101](protocol-101.md) | [All-threshold test and observed collapse](continuum-results.md) | 5 or 15 |
| [P102](protocol-102.md) | [Allowance relative to missed outcomes and sensitivity](miss-budget.md) | Theory |
| [P103](protocol-103.md) | [How much error can a miss allowance recover?](allowance-results.md) | 5 or 15 |
| [P104](protocol-104.md) | [Hindsight constant with equal or better high-label error](constant-control.md) | Matched |
| [P105](protocol-105.md) | [Test against that oracle outside seismology](allowance-results.md#does-the-method-need-an-earthquake-signal) | 5 or 9 forests |
| [P106](protocol-106.md) | [Floating-point diagnostics and corrections](precision-106.md) | Recheck |
| [P107](protocol-107.md) | [The entire curve of flat fractions and its area](rank-curve.md) | Theory |
| [P108](protocol-108.md) | [Transfer the ordering to held-out earthquakes](movement-results.md) | 5 or 15 |
| [P109](protocol-109.md) | [Reallocate the correction on 28 other datasets](movement-results.md#does-reallocation-ever-help-against-a-scalar) | 5 or 9 forests |
| [P110](protocol-110.md) | [Exact worst-case deterioration under a priority shift](priority-shift.md) | Theory and audit |
| [P111](protocol-111.md) | [Six assignments for two ordinary and one specialist network](seeds.md) | 3 |
| [P112](protocol-112.md) | [Compare a single station to a batch](seeds.md#one-station-versus-a-batch) | 3 |
| [P113](protocol-113.md) | [Which relative-improvement paths are nested?](rays.md) | Theory and enumeration |
| [P114](protocol-114.md) | [Calibrate on one set of sequences and correct the other](../experiments/ray_split.py) | 5 or 15 |
| [P115](protocol-115.md) | [Protected rules in earlier and later California](../experiments/protected_transfer.py) | 15 |
| [P116](protocol-116.md) | [Design corrections to reduce the risk of a harmful split](balanced.md) | Theory and enumeration |
| [P117](protocol-117.md) | [Pool predictions and audit a single event split](balance-results.md) | 5 or 15 |
| [P118](protocol-118.md) | [Test all convex averages with a free offset in each fold](blend-results.md) | Hindsight comparison |
| [P119](protocol-119.md) | [Uncertain inputs and the exact gap for integral pairings](robust-pairs.md) | Theory and numerical checks |
| [P120](protocol-120.md) | [Test every increasing recalibration of a single score](monotone.md) | Hindsight comparison |
| [P121](protocol-121.md) | [How much of each individual gain can be retained?](retained.md) | Theory and numerical checks |
| [P122](protocol-122.md) | [Learn a stable protected adjustment from the training data](retained-results.md) | 5 or 15 |
| [P123](protocol-123.md) | [Check the individual guarantee after a region or year change](retained-results.md#transfer-across-time-and-region) | 15 |
| [P124](protocol-124.md) | [Test the same principle in both tails of 28 other regressions](retained-results.md#different-tasks) | Forests |
| [P125](protocol-125.md) | [Can a different constant in each fold explain the gain?](fold-fractions.md) | Hindsight comparison |
| [P126](protocol-126.md) | [Robust learning from groups, solution and limits](bag-frontier.md) | Theory and numerical checks |
| [P127](protocol-127.md)–[P129](protocol-129.md) | [Can the fifth second help train earlier decisions?](bag-results.md) | 6 and 15, transfer and 28 numeric tasks |
| [P130](protocol-130.md)–[P132](protocol-132.md) | [Japan temporal split](protocol-131.md), [reproduction](protocol-132.md) | Additional independent catalogue |

## Additional analyses

| Topic | Explanation or design | Code |
|---|---|---|
| External tests | [California results and corrected grouping](california.md) | [Aggregate checks](../experiments/temporal_tables.py) |
| Literature and collisions | [Prior art](related-work.md) | Additional citations appear in each theory note |
| Conditional mean limit | [When the goal is impossible](limits.md) | [Slope check](../experiments/active.py) |
| Density and error tails | [P2](method.md), [P3](stoploss.md), [P6](conditional.md) | [Dominance](../experiments/dominance.py), [guard](../experiments/guarded.py), [fractional objective](../experiments/conditional.py) |
| Empirical controls | [Sign and decrease tests](signed.md), [boosting](residual-control.md), [polarity](orbit.md) | [Signed audit](../experiments/signed_audit.py), [residuals](../experiments/residual.py), [polarity](../experiments/orbit.py) |
| Waveform models | [Amplitude response](response.md), [ablations](ablation.md), [path mixture](path.md), [causal decoder](decoder-results.md) | [Response](../experiments/response.py), [variants](../experiments/ablation.py), [decoder](../experiments/decoder.py) |
| Allocation | [Moments](moments.md), [group ranks](rank-budget.md), [quantile ranks](quantile-budget.md), [online reserve](online.md) | [P8](../experiments/moment.py), [P10](../experiments/rank_budget.py), [P11](../experiments/quantile_budget.py), [P12](../experiments/online.py) |
| Matched error | [Exact price curve](price-path.md) | [Direct comparison](../experiments/comparison.py), [fold-specific price envelope](../experiments/price_envelope.py) |
| Data integrity | [Grid resolution](grid.md), [revised labels](revisions.md) | [Shared traces](../experiments/overlap.py), [overlapping events](../experiments/event_matches.py), [independent readback](../experiments/check_windows.py) |
| Statistical uncertainty | [Paired analysis](inference.md), [label budget](active.md) | [Group resampling](../experiments/paired.py), [label sampling](../experiments/active_audit.py) |
| Other domains | [Transfer](transfer.md), [harder shifts](transfer-extension.md), [28-task benchmark](benchmark.md) | [Numeric score](../experiments/ird_score.py), [P11](../experiments/ird_quantile.py), [P12](../experiments/ird_online.py) |

## External comparisons and repeated evidence

[P130–132](japan.md) test the frozen learner in Japan. [P133](yardstick.md) fits supervised controls with the same predictions and covariates. [P134](pairing.md) derives sharp constraints on agreement with two crossed sources of repeated evidence. [P135](pairing-results.md) compares the resulting coefficient with the original rule, unrestricted pairs and pair deletion.

[P136](trim-theory.md) and [P144](protocol-144.md) investigate how much paired forecast disagreement must be removed to obtain dominance across thresholds and deadlines. [P137](trim-vote.md) uses the resulting statistic as a floor in the original decision. [P138–P143](usgs-data.md) define a chronological USGS test, an expanded test panel and a full-data sensitivity. The first P67 full-width comparison is in [GEOFON](full-geofon.md).

[P145](exchange.md) estimates risk differences by substituting normalized errors across sequences and charges for dependence between the original and substituted estimates. [P146](protocol-146.md) restricts the selectors to three neural predictions. [Three networks](three-networks.md) brings together the five historical and smaller retraining comparisons and Japan's chronological test.

## Status of the fixed tests

The protocol files state what had already been seen at each choice. They are local records, not independently timestamped public registrations. The earlier project already examined historical aggregate results on all five catalogues. Treat all these data as development evidence, even for methods specified before some reconstructions finished. Keep the original tests and the most informative later results side by side. Many rules were explored. A narrow interval for a selected result is not evidence of independent replication.

The files named **freeze** under results record selected design and code hashes. [Verification](../experiments/check_freezes.py) checks either the original files or their preserved initial versions plus [documented changes](../results/audit/corrections.json). The validation catches drift relative to those local records. It cannot prove when a choice was made.

[P147](exchange-numeric.md) tests the quality of the estimated gains and selected actions on 28 nonseismic problems. [USGS results](usgs-results.md) compare P137, P145 and the three-network procedures when no high calibration label survives the sequence separation.
[P148](pairing-guard.md) and [P149](block-guard.md) study dependence between transferred residuals. [P150–152](menu-covariance.md) extend them to all contrasts with [initial results](gain-results.md). [P153–155](predictable.md) treat the model as a source of conditional information. [Exact, simulated and fitted comparisons](predictable-results.md) examine how much to borrow.

[P156–158](paired-oracle.md) give a weaker assumption where different stations can have different beliefs about the same label. [Small systems](paired-checks.md) isolate the effect of the assumptions and failures under drift. [P159](protocol-159.md), [P160](protocol-160.md) and [P161](protocol-161.md) propose averaging assignments of recorded labels and testing a separate fallback when there are none above the cutoff.
[P156 empirical tests](paired-results.md) compare paired smoothing, observation and model averaging. [The full reassignment study](assignment-results.md) finds an incorrect prediction of improvement on 28 familiar problems. [P162–163](origin.md) protect the starting estimate along an assignment path. [P164–166](excess.md) exploit a known conditional mean, with [finite checks](excess-checks.md) and [P167](stratified-quantiles.md) on stratification.

[Testing the simulation correction](excess-results.md) improved the primary regression comparison but missed the one-second Chile earthquake criterion.

[P168](protocol-168.md) and [P169](protocol-169.md) define an independent set of 25 regression problems. The [source roles](../results/ctr_sources.csv) and [input summaries](../results/ctr_index.csv) give the pinned versions. After the environment and native code setup in the project guide, run the following in order.

~~~sh
python -m experiments.ctr_sources prepare --download
python -m experiments.ctr_sources fit
python -m experiments.ctr_eval pair
python -m experiments.ctr_eval simulated
python -m experiments.ctr_eval report
~~~
[P170](protocol-170.md) asks whether the observed size of the gains themselves can give a covariance reduction adjusted for unknown rarity. [P171](protocol-171.md) asks which distributions have the same expected differences in absolute error over a finite menu. [P172](protocol-172.md) uses the largest variance compatible with those means. [P173](protocol-173.md) and [P174](protocol-174.md) specify the general regression and earthquake tests.
The [statistical argument](restart.md) uses random ordering to cover each direction of a possibly singular covariance matrix without knowing the second moment of the measurements. The [identification argument](menu-geometry.md) uses only a fixed list of loss differences and their means. Use the following commands after the [standard setup](benchmark.md) and the P145 fit.

~~~sh
python -m experiments.restart_core
python -m experiments.restart_numeric
python -m experiments.restart_audit geofon chile instance stead cwa --scale pilot --study "$STUDY"
~~~
[P175–179](leave-results.md) test data-dependent weights computed without the current group. [P180](ctr-transfer.md) transfers those rules to 25 additional tasks. [P181](power-bounds.md) gives proposed sharp inequalities for every real normalization power from one half upwards. [P182](power-recovery.md) addresses the price of recovering from a wrong model. Its [numerical checks](power-trials.md) include costly failures at small sample sizes. [P183](switch.md) asks how much evidence of error should be required before switching entirely to the measurements.
### Running the two evidence comparisons

Prepare the existing P174/P179 inputs including the fitted histograms and model control scores. Build the native kernels listed in the [main guide](../README.md). P188 reads P184's aggregate scores for independent agreement tests. The control check for the original 28 datasets restores integer group totals from their 12-digit CSV averages before comparing mean group counts. The first evaluation stopped on the published decimal 198.333333333 for 595 groups in three draws. The [change record](../results/audit/corrections.json) preserves this check and the original files.

~~~sh
shasum -a 256 -c results/current-188.sha256
for study in ird ctr
do
    python -m experiments.switch_numeric "$study" --program switch
    python -m experiments.switch_numeric "$study" --program resolvent
done
for program in switch resolvent
do
    python -m experiments.switch_audit geofon chile instance stead cwa --scale pilot --program "$program" --study "$STUDY"
done
~~~

The native implementation uses bounded odds in [1/16,16]. It multiplies prefixes and suffixes separately with base-two rescaling, and includes a complete-panel diagnostic requiring an extra polynomial degree. Each integral is capped at a hundred million. The code checks that even the smallest nonzero coefficient gives a clipped response for a capped integral. In the control averaging after clipping this applies to each response inside the average. No uncapped evidence values are inferred from these. The [independent implementation](../experiments/resolvent.py) uses log sums and allows zero factors.
### Running the three benchmark comparisons

After the earlier P145 and P153 fits, keep the same inputs, calibration assignments and final refits. The two regression panels reuse the existing forest predictions. The first panel checks the old results in the repository. The second panel needs the local P180 studies including the cached task summaries. For a fresh check leave the optional `--reuse` argument out. Use it to resume previously completed tasks on the same software and inputs.

~~~sh
python -m experiments.strata_checks
python -m experiments.strata_audit geofon chile instance stead cwa --scale pilot --study "$STUDY"
python -m experiments.strata_numeric ird
python -m experiments.strata_numeric ctr
~~~

## Pairings and restrictions on what can change

* [P188–P189](resolvent-results.md) tested a theoretically faster full switch and a different order of clipping. [The P195 obstruction](binary-switch.md) and its [small quadratic programs](binary-checks.md) address arbitrary mixtures.
* [P191–P194 results](strata-results.md) show how rarely the new decision moved. [P196](strata-collapse.md) identifies a sharp condition under which the previous objective value cannot be improved.
* [P197](pair-averages.md) uses two distinct decompositions of one predicted magnitude. [Sparse-risk analysis](sparse-risk.md) separates the cost of a Jensen bound from information in the measured absolute losses. Checks are specified for [small examples](protocol-198.md), [earthquakes](protocol-199.md) and [other regression tasks](protocol-200.md).

~~~sh
python -m experiments.binary_switch
python -m experiments.strata_collapse
~~~

After the P191 runs above, the [midpoint checks](cycle-checks.md) and [forecast comparisons](cycle-results.md) use the same fitted candidates. The two numeric panels read their corresponding saved estimates for consistency checks.

~~~sh
python -m experiments.pair_cycles
python -m experiments.midpoint
python -m experiments.cycle_audit geofon chile instance stead cwa --scale pilot --study "$STUDY"
python -m experiments.cycle_numeric ird
python -m experiments.cycle_numeric ctr
~~~

[P201](protocol-201.md) asks what is possible for several distinct sets of loss weights.
