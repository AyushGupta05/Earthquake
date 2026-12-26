# P262 · Can the available forecasts improve at all?

After P261 the historical INSTANCE estimates at one second were indistinguishable from the pool. The gains at the other deadlines were sensitive to label uncertainty. I have also seen the trade-offs for historical Chile and CWA. P262 asks a feasibility question for a class of reports. It does not select another forecaster from test outcomes.

## Mathematical and computational question

Keep the affine [P261](protocol-261.md) decision class and the same pooled reference. For a radius r can any coefficients make conditional high MAE strictly lower while keeping all-record MAE no higher, for all admissible event labels, including any allowed high membership? Analyze the directional problem at the unchanged reference. Use a maximum over signed, event-specific order cuts and allow arbitrary sign choices at tied forecasts. Give a dual bound on the size of a possible gain. Identify the finite breakpoints of the directional question as r varies. Distinguish strict membership at the boundary from the right limit.

Test on small bounded cases with ties, positive weights, multiple reports per event, variable entry and exit at T, and separate-label controls. Compare to independent optimization with every sign option and allowed high-event subset, and to the actual finite step. Independently verify the radius search at each breakpoint and each intervening interval in small problems. Resolve numerical uncertainties explicitly.

## Earthquake measurements

On all available P260 calibration assignments, use the original scale, event grouping and half the calibration grid step, zero when none was detected. Compare the directional conditional gain at zero and half step for the P261 coefficients against a separate-label control. Report a tolerance of $10^{-7}$ in magnitude for normalized gains. Separate a sufficiently small gain bound from a mathematical proof of exact equality. Locate the critical radius on the historical INSTANCE calibration panels. Keep a record of optimality gaps and active scenarios.

For the five historical and five smaller tests, grant the optimizer all held-out labels for an **upper bound only**. Allow a separate set of parameters in each of the five folds. The comparison pools the folds before evaluating each endpoint, so improving in every fold separately is unnecessary. Evaluate the half-step test on the same paired recordings as P261. Use the P260 per-fold calibration loss for the scale of each intercept bound. Where practical include a separate-label control. Use no resulting parameters or radii in any station estimate. For this exercise the constraints concern the pool only. Infeasibility against the pool rules out satisfying both references. Feasibility against the pool alone does not imply feasibility against both.
