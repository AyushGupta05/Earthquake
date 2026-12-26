# P265 · How much is the fitted step doing?

The [P264 experiment](radial-fit.md) showed the planned single direction passing both MAEs against both references across the smaller and historical panels. This is a follow-up on the same recordings. It cannot confirm the selection independently.

Use $a=b+\alpha(h-b)$ with $\alpha\in[0,1]$ and the same high proposal h as [P248](grid-results.md). The primary comparison is the existing P264_direct with b equal to the rounded quarter step. Rerun it. Verify against the saved coefficients, forecasts and MAE tables. Report everything on the 165 calibration assignments and corresponding held-out recordings, plus additional full runs when available.

## Mechanism controls

1. Vary label uncertainty between observed labels, the central concentration bound and hard intervals. For each, compare sequence multipliers between 1 and 1.25 with no reweighting. For the concentration bound also include 1.10, 1.5 and 2 as sensitivity checks. Label setup, the two classes and denominator use [P263](protocol-263.md). Keep the baseline quarter step fixed.
2. Compare separate station labels with common event labels. Protect overall in place of low MAE. Include a control minimizing nominal high loss subject only to nominal overall nonincrease with unperturbed weights.
3. Test dependence on the starting forecast. Keep the original uncertainty and group stress. Compare starting at p, at the unrounded quarter step, at the rounded pooled report, at a rounded eighth or half step, and at P248. Aim at h in every case.
4. Compare the rounded quarter step without a new fit, the high proposal without shrinkage, the midpoint between b and h, and the linear interpolation between b and h fitted by least squares on calibration outcomes. Use bounded coefficients, calibration weights and zero when the step direction vanishes. Also include an ordinary absolute-error fit to that same line. No high labels receive a special price in these last two optimizations. No test labels enter any of the forecasts.

## Interpretation

Retain both references and both MAEs at all deadlines. Measure the effect on the step coefficient itself, its use across folds, the change in held-out forecasts, and actual paired differences from the original one-step rule. Use all-record MAE below the threshold as a diagnostic and keep the stress and upper-residual comparisons separate. Include all alternatives and identify simpler explanations when the results are close. In particular, distinguish an improvement in pass count due to starting at b from one learned through robust optimization. Do not choose a separate rule for each catalogue using these data.
