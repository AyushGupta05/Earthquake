# When an accurate fit increases held-out error

[Algorithm and approximation rates](mixture.md) · [Design](protocol-90.md) · [Source](../experiments/mixture_audit.py) · [Results](../results/mixgame/)

A minimax fit to two predictions looks attractive because zero movement is available. We tried it with the compact forecast as the starting point and a learned residual as the alternative. The mixture can reduce its empirical objective without improving actual errors. This combination is **unsuitable as the main method**.

## Five historical catalogues

Each count is over 15 comparisons, requiring lower high-label MAE and no rise in ordinary MAE in the same catalogue at the same deadline. Historical here means the original checkpoints, using the prefix check. The three-member and 15-member fits start at P69 and P58 respectively. Every row compares with the same original three-member mixture median.

| Readout | Three | Fifteen |
|---|---:|---:|
| Start, before residual correction | 15 | 15 |
| Fixed quarter step toward the residual forecast | 15 | 15 |
| Fixed half step | 12 | 15 |
| Full residual forecast | 3 | 7 |
| Fitted scalar | 3 | 7 |
| Fitted scalar per orientation | 6 | 7 |
| One fitted rule, overall MAE | 4 | 8 |
| One fitted rule, fixed label price | 6 | 9 |
| P90, minimax mixture | 4 | 8 |
| P90 with one, four or sixteen equal-weight components after compression | 4 each | 8 each |

P90 decreased average high-label error by 24.78% with three networks and 25.12% with fifteen. The respective all-record averages decreased by 0.30% and 1.43%. Averaging these percentages across cells hides 11 and 7 failures. All the failures were increases in overall MAE. In both budgets, **only GEOFON** improved on its starting forecast at any deadline under the joint test, passing at all three. With fifteen networks, the largest overall increase against the reference was 0.00693 in Taiwan at 1 s. With three it was 0.00980 in Italy at 1 s. These are magnitude units. A smaller number can still fail the project criterion.

The failure is unlikely to be the optimization tolerance. Every one of the 150 fitted problems had a lower all-record and high-label MAE than its start on the calibration forecasts. Every solver stopped with a normalized gap below 0.0001. No fallback was used. The largest fitted support size was ten and the sampled single-record outputs matched the batches. The residual learner uses sequence splits, but the upstream forecast already used the panel for calibration. The objective is also evaluated on the same panel used to choose the mixture. These are not unbiased estimates of future benefit.

## Disjoint training pilots

In GEOFON and Chile with smaller models, P90 passed five of six comparisons with the matched three-mixture baseline at each budget. Chile at 1 s missed overall MAE by **+0.000176** at fifteen networks and **+0.004685** at three. The quarter step passed all six at fifteen networks and five at three. In both budgets the fitted rule beat its start in GEOFON at each deadline and in Chile at 3 and 5 s only. The simple controls make it particularly important to avoid attributing gains to the solver.

## Reproduction

After obtaining predictions through P82, run `python -m experiments.mixture_audit geofon chile instance stead cwa --stage prefix` and again with `--stage three-prefix`. Replace prefix with pilot for each newly trained dataset. California uses its own root and the archive stage. Per-fold values are in the design tables. Test scores, paired summaries and comparisons with simpler corrections are in the ledger, paired and controls tables.
## Wrong direction or excessive step size?

[P92](protocol-92.md) deliberately looks at test labels. It can **rule out** a proposed family of corrections on these cases. Its hindsight step cannot be used for prediction. Let the issued compact forecast be a, the output of P90 be b and d = b − a. Among forecasts a + sd with a **common** s between zero and one, every moving record contributes a constant plus |d| times the distance from s to the clipped position (y − a)/d. A weighted median of these positions minimizes the aggregate MAE. At s = 0 the right derivative contribution is sign(a − y)d, or |d| at equality.

| Historical result | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| GEOFON, fifteen networks | .931 | 1 | 1 |
| Chile, fifteen | .009 | .049 | .078 |
| INSTANCE, fifteen | 0 | 0 | 0 |
| STEAD, fifteen | .089 | .127 | .172 |
| CWA, fifteen | .032 | .085 | .103 |
| GEOFON, three | 1 | .996 | 1 |
| Chile, three | 0 | .019 | .095 |
| INSTANCE, three | 0 | 0 | 0 |
| STEAD, three | .075 | .155 | .169 |
| CWA, three | .013 | .094 | .144 |

All 75 historical calibration problems per budget estimated a strict all-record improvement over their starting forecasts. At each budget 60 of 75 corresponding test changes instead raised overall MAE. The initial derivative was already positive in 26 held-out folds at fifteen networks and 29 at three. In historical Italy, even pooled over the five folds, the best common step was zero at all deadlines in both budgets. This does not rule out a different move or a rule with different inputs.

After disjoint retraining in Chile, the best common P90 step at 1 s with fifteen networks was .328 and its change against the original baseline was −.001894. The full step produced +.000176. With three networks, P69 started at +.002751 and even the hindsight optimum of .225 produced **+.002563**. Shrinking the learned correction alone cannot rescue this specific cell. The [fold-level tables](../results/steps/) use −1 for the pooled row. The one-dimensional oracle uses the overall loss only. Its reported high-label change is descriptive.

Run `python -m experiments.step_audit geofon chile instance stead cwa --stage prefix` and use the same stage choices as P90. [Implementation](../experiments/step_audit.py) · [Breakpoint tests](../tests/test_step_audit.py).
