# P261 · Learn a correction against all admissible event labels

[Motivation](event-interval.md) · [Projection identity](event-transport.md) · [Inputs](protocol-260.md)

This is a development comparison after inspecting P248 and the historical failure cases. Freeze the fitting rule and controls before inspecting their new held-out errors. The aim is to retain the nominal two-MAE passes and improve worst-case all-record MAE when a catalogue has limited precision. Improvements on the smaller and historical fits concern the same recordings. We cannot count them as independent replications.

## Parameterization

At each station use the equal family pool median $p$, the three-mixture median, the ordinary corrected median, the proposal selected by the high-label cost menu, the rounded quarter step, and P248. All are [existing](grid-results.md) predictions. Use their out-of-block calibration values and their refitted versions at issuance as in P260. In particular, choosing the price and the coefficients of P248 already used the calibration labels. Do not interpret the design matrix as independent of those labels.

There are two sets of convex combination weights for the six reports. Include an additive offset for each set, bounded in absolute value by one quarter of the calibration MAE of $p$ with a loss scale floor of .0001. Interpolate the two adjusted reports with weight $g=\min(1,\max(0,p-T+2))$ on the second. T is the specified catalogue high threshold. A station sees these six reports and T at one time only. No test-set event membership, other stations, known magnitude, post-deadline features or other deadlines enter this calculation. The interpolation and offset bound are proposals, fixed across catalogues.

## Two optimization steps on the calibration assignments only

Each event has a label in the observed magnitude plus or minus half the calibration grid step. If no common decimal precision was detected, use zero movement. Use stored magnitudes as centers. Let $A$ and $H$ be the worst excess all-record and conditional high MAE relative to $p$, with the positive calibration weights already assigned to these rows. The high group is recomputed after choosing each target. Use every scenario with at least one included recording. Different criteria can have different worst scenarios.

1. Minimize $A$ with $H\le 0$. Reporting the pool unchanged is feasible. Let $a\le0$ be the best verified feasible all-record value to numerical tolerance.
2. Minimize $H$ with $A\le a/2$ and $H\le 0$. Thus the policy must preserve half of the attainable worst-case all-record improvement. Reuse the first-stage decision as a feasible incumbent.

Use finite cutting planes from maximizing target assignments, recording the attained and relaxed objective, constraint error and solution coefficients. Aim for at most $10^{-7}$ gap and $10^{-8}$ feasibility error in magnitude units and flag failures. In an empty high calibration set with no possible high labels, return the pool unchanged. Use no held-out data to choose a point on the frontier. Report agreement against direct small linear programs, including partial membership and ties.

## Comparators

* **P261** uses one shared event label, the two sets of weights, offsets and the half-improvement constraint.
* Use separate labels per recording, the same uncertainty but fixed high membership, and zero uncertainty. These separate the effect of sharing targets, moving membership and introducing uncertainty.
* Use a single set of weights and a single offset, the original gates without offsets, and an offset alone on the pool with and without label uncertainty. These probe the shift mechanism seen in P255.
* Omit P248 and the rounded step from the menu to test dependence on those inputs. Fit directly to the two baseline reports, the ordinary correction and the high proposal.
* Also evaluate the first-stage decision alone. Compare with stored P248, the rounded quarter step, the ordinary corrected median, the high proposal and both raw references.

## Reporting

Use every original catalogue and deadline, then the completed full retrainings when compatible inputs exist. The primary criterion is lower high MAE with nonincreasing all-record MAE against both raw reference forecasts on the matched test recordings. The key stress criterion requires this for every alternative catalogue at the half-step radius using one shared target per event and allowing threshold crossings. Require consistency of the fitted grid across folds for this particular evaluation. Compare the full rule and ablations on both criteria. Report actual changes and strict wins against P248, not only pass counts. Retain per-catalogue and deadline tables. Measure the residual upper tail separately. Use the clustered comparisons for promising fits. Archive failed variants, including zero movements or negligible gains.

These optimization constraints apply to the calibration vectors only. The method has no guarantee of improving either held-out MAE. Report a failure even if the observed increase is very small.
