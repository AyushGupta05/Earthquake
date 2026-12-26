# P98. Estimating with unequal earthquake coverage

21 December 2026 at 05:17 UTC. I have seen the P95 and P96 outcomes for the original catalogues, the first GEOFON and Chile pilots, and the other-domain benchmark. In the five-member results all 15 historical comparisons passed under equal recording weights, while only 6 passed under equal earthquake weights. No further pilot or corrected California prediction errors have been inspected.

## Choice and comparisons

Retain P95's pairs of predictions, T cap, .5-unit knots, K=2 and contamination .05. Use the [P97 solver](scale-coverage.md) with its full set of count multipliers. No event ID, sequence ID, magnitude label, coverage count or other station is supplied at test time. The count of all retained records of a calibration event comes from that event's own fold. Apply the multiplier in addition to the stored sampling weight. The five-member estimator is primary, the fifteen-member estimator a second budget. Use small disjoint retraining pilots and the corrected California 15-network set when available.

Compare with P95 on the same endpoints and assignments, guarding rows and events only, the full family with locked boundaries at 3.95, 4, T−.05 and T, contamination zero, .1 or .2 and a finer .1-unit grid. Also report a fixed half step and the full allowed step. Check the pointwise hierarchy against the endpoint-only and row-only alternatives. An exact tie in tail MAE still fails.

## Evaluation

Use the usual two original point errors on each cell and the stricter count requiring both errors at all admissible exposure profiles. Retain equal-event, leave-one-sequence, coverage, residual, uncertainty and alarm summaries for the main, locked, two-endpoint and original P95 readouts. Directly recheck the empirical constraints from the issued calibration values. Report the worst change in held-out interval cost over coverage profiles including both equal-weight choices. On the common half-unit grid, also check whether the original overall MAE gain survives **both** an unknown admissible coverage profile and arbitrary slope ratios up to two within an increasing piecewise linear rescaling. Use an exhaustive search over the rescaling vertices for the main comparisons. Keep small numerical checks and held-out point decisions separate. No switching to a more favourable weight after evaluation.
