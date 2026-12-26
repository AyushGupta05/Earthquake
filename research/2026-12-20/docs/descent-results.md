# When a robust fit cannot improve on the pool

[Plan](protocol-262.md) · [Derivation](transport-descent.md) · [Optimizer](../experiments/transport_descent.py) · [Audit](../experiments/descent_audit.py) · [Tables](../results/transport_descent)

**Every historical INSTANCE calibration fold at one second lost the ability to make a material improvement when we asked for protection across the full rounding interval.** The [P261](transport-fit.md) optimizer made negligible or zero changes there. Reallocating its objective from overall MAE to high MAE could not have fixed this problem within its forecast family. The effect is specific to the available assignments, the reference, and the assumed uncertainty.

The calculation asks whether the six reports of P261 with two sets of weights and bounded offsets could improve conditional high MAE for every allowed assignment, without increasing all-record MAE for any assignment. The reference is the equal-weight pool of 15 distributions. At each radius we maximize a **directional** high gain under a nonpositive directional overall change. The [sign test](transport-descent.md) shows that any positive margin permits a sufficiently small change. The margin is an upper bound on achievable finite gain. It can be much greater than the improvement from actually taking a finite step.

## Calibration

We counted a margin above $10^{-7}$ as positive and a verified upper bound no greater than that as bounded. Each historical or smaller catalogue has 15 calibration comparisons from five folds and three deadlines. All 165 assignments had positive nominal margins. For the half-step stress we found the following numbers of positive margins.

| Calibration | Nominal | Shared event labels | Separate station labels |
|---|---:|---:|---:|
| Smaller, five catalogues | 75/75 | 75/75 | 75/75 |
| Historical, four excluding INSTANCE | 60/60 | 60/60 | 60/60 |
| [Historical INSTANCE](../results/transport_descent/archive/instance_calibration.csv) | 15/15 | 8/15 | 6/15 |
| Full GEOFON | 15/15 | 15/15 | 15/15 |

Half the detected label spacing is .05 on INSTANCE, .005 on CWA and STEAD, and .0005 on Chile. GEOFON stays at zero radius in this comparison. All calibrations used the original positive sampling weights. As in [P260](transport-inputs.md), some inputs used the same calibration labels during their own construction.

Each entry below is the first radius where the shared margin fell below the numerical criterion. We searched **both** each breakpoint and the open interval to its right, retaining the adjacency of the last positive and first bounded states. All 15 transitions occurred at the indicated breakpoint itself. Figures rounded for display.

| [Historical INSTANCE fold](../results/transport_descent/archive/instance_critical.csv) | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| 0 | .04809 | .06439 | .05375 |
| 1 | .04633 | .08203 | .05827 |
| 2 | .02180 | .05202 | .05450 |
| 3 | .03580 | .05718 | .04005 |
| 4 | .04853 | .05778 | .04447 |

At .05 the seven small shared bounds were all below $3.3\times10^{-14}$. Each used at most six weighted signed scenarios. At three and five seconds in fold 2, separate labels eliminated the improvement while shared labels left directional margins of .05626 and .08804. The finite P261 fit in this fold achieved worst high gains of just .00360 and .00547 in magnitude units. The all-record improvements were below .000001. This is a real change in the calibration problem, with little evidence so far of an advantage in [held-out scores](transport-fit.md).

## A hindsight question

Allow five separate coefficient vectors, each using its fold's calibration scale. Give an optimizer the test labels and ask it to meet both requirements after pooling all five folds. No predictions or fitted coefficients from this calculation are used for forecasting.

All 15 historical, 15 smaller and three full GEOFON comparisons had positive numerical margins at the half-step, even with separate labels. For [historical INSTANCE](../results/transport_descent/archive/instance_hindsight.csv) the shared directional margins were .22928, .22236 and .24022. With separate labels they were .20578, .19910 and .21515. The difference from calibration could arise from pooling, the sampling weights, the records and the forecasts available in each role. This test cannot distinguish those causes. The result does not say an implementable policy can find these directions, or that any large finite gain can be realized. A positive result for one reference also leaves the second reference open.

The [next experiment](protocol-263.md) asks what happens if a label can have many possible distributions inside its rounding interval, with a lower bound on concentration near the center.

## Checks and reproduction

The [independent check](../experiments/descent_checks.py) enumerated every active sign, including all combinations at ties, and every allowed high subset. It compared the solver to a direct LP, and the resulting derivatives to finite changes with step $2^{-12}$. It enumerated all breakpoints and intervening states on [256 small problems](../results/transport_descent/checks.csv), each with both label models, giving 3,928 queries. The largest discrepancy for the optimum or dual upper bound was below $2.1\times10^{-15}$ and for the finite-step check below $5.4\times10^{-13}$. The first bounded state was an open interval in 145 of the 512 searches. Omitting this distinction changes the endpoint convention.

During the first INSTANCE search an independent dual program missed the required tolerance by returning an upper value .00000134 above the achieved margin. The issue occurred at radius .0480656623840332 in fold 0 at one second. The [correction](../results/audit/corrections.json) scaled its objective to resolve small reduced costs where all-row multipliers were large. We recomputed each bound directly from the normalized nonnegative multipliers, retained the original acceptance test and reran all comparisons. Across the 495 calibration and 99 hindsight solves the largest absolute primal–dual difference was below $3.3\times10^{-14}$ and the largest measured positive overall slope below $8.7\times10^{-14}$. We report numerical evidence. Floating-point decisions near zero do not prove signs in exact arithmetic.

Starting after [P261](transport-fit.md), run

~~~sh
python -m experiments.descent_checks
python -m experiments.descent_audit --scale pilot geofon chile instance stead cwa
python -m experiments.descent_audit --scale archive geofon chile instance stead cwa
python -m experiments.descent_audit --scale full geofon
~~~
