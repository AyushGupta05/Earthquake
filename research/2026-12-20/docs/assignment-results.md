# When exchanging labels predicts a gain that does not occur

[Estimator](assignment.md) · [Exact examples](assignment-checks.md) · [Regression design](protocol-160.md) · [Earthquake design](protocol-161.md)

The 64-state rule failed its primary test. At a calibration budget of 32 groups and the 95th percentile, the estimated reduction in high pair MSE from the trajectory was **3.366** in millionths. The actual reduction relative to the same observed representatives was **−.016**. Removing groups with repeated inputs did not explain it. In the 3,830 singleton panels the estimated reduction was 3.394 and the measured reduction was −.015. This is an important diagnostic for a wrong compatibility model. It cannot establish which assumption failed.

## 28 regression tasks

The [measure](paired-results.md) compares all ordered pairs on gain times the high indicator. No test label is exchanged. MSE entries use units of one millionth. Each joint win requires lower high MAE and no higher overall MAE than the first forest. The last column requires this in both repetitions.

| Estimate | Pair MSE | High pair MSE | MAE | High MAE | Joint / 56 | Both |
|---|---:|---:|---:|---:|---:|---:|
| Measured, all records | 272.20 | 12.456 | .04255 | .08064 | 30 | 27 |
| Initial representatives | 272.26 | 12.458 | .04255 | .08066 | 30 | 27 |
| Two states | 268.82 | 12.231 | .04247 | .08149 | 30 | 28 |
| Eight states | 266.39 | 12.239 | .04246 | .08432 | 34 | 27 |
| **P159, 64 states** | 271.16 | 12.474 | .04248 | .08805 | 35 | 32 |
| 256 states | 270.45 | 12.227 | .04250 | .08871 | 36 | 29 |
| Scaled transport | 272.27 | 12.187 | .04247 | .09015 | 36 | 30 |
| Constant compatibility | 605.88 | 43.978 | .04631 | .10539 | 4 | 1 |
| Square root | 307.96 | 13.782 | .04254 | .09445 | 33 | 21 |
| Cutoff insertion | 271.16 | 11.861 | .04239 | .08508 | 36 | 35 |
| Integrated histogram | 213.66 | 7.126 | .04160 | .08532 | 46 | 45 |
| P145 | 259.22 | 8.609 | .04192 | .08318 | 43 | 42 |

[Direct comparisons](../results/assignment_numeric/direct.csv) are more revealing than separate wins against the forest. P159 beat the initial assignment on high pair MSE in 26 directions and lost in 30. It won both actual errors against it in three and lost in 16. Against P145, it won both in none and lost in 45. Removing both orientations of each dataset in turn moved its mean high MSE difference vs initial from −.266 to +.250. All [omissions](../results/assignment_numeric/leave.csv) favored P145.

**An empty tail stays empty.** Of 4,480 calibration panels, 707 had no high observation. Within those panels the [estimated and actual high gain error reductions](../results/assignment_numeric/precision.csv) were both zero. Yet the 64-state decision passed both forecast objectives in only 4 of 53 represented directions vs 17 for the initial assignment. The two use different ordinary gains to break a tie. Inserting a hypothetical event at the cutoff for the decision alone brought this to 36. The integrated histogram gave 44. The insertion has no claim to estimate the unconditional frequency of high cases.

| Cutoff | Groups | Initial | 2 states | 64 states | 256 states | Transport | P145 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 95 | 128 | 4.270 | 4.180 | 4.834 | 4.910 | 4.966 | 3.807 |
| 95 | Full | 2.990 | 2.948 | 3.703 | 3.808 | 3.900 | 2.749 |
| 99 | 32 | 7.982 | 7.767 | 7.355 | 7.339 | 7.211 | 4.681 |
| 99 | 128 | 2.380 | 2.329 | 2.508 | 2.548 | 2.539 | 1.918 |
| 99 | Full | 1.522 | 1.554 | 1.830 | 1.912 | 1.942 | 1.346 |

Entries are high pair MSE. The deterioration with longer paths at larger budgets is consistent with bias from incorrect relative odds. This comparison involves fitted models and finite tests. The trajectory calculation only predicts a mean change at the specified law under its assumptions.

### Verification and reproduction

All 171,360 saved observations for the shared P145 and reference methods reproduced exactly. For the 19,040 comparisons against the P150 representative-only control all columns agreed to absolute tolerance $2\times10^{-11}$. One ordinary loss and two high losses on the concrete data differed, by at most $1.05\times10^{-11}$. The [tables](../results/assignment_numeric) include the directions and diagnostics.

Use `python -m experiments.assignment_numeric` and `python -m experiments.assignment_audit geofon chile instance stead cwa --scale pilot --study "$STUDY"` after [setup](benchmark.md).

## Earthquake applications

The [GEOFON pilots](../results/assignment_risk/pilot/geofon_ledger.csv) won all three point comparisons. The [Chile pilot](../results/assignment_risk/pilot/chile_ledger.csv) missed at 1 second, with **1.85% more** overall error and 33.13% less M6+ error. It passed the other two. [INSTANCE](../results/assignment_risk/pilot/instance_ledger.csv) passed three, reducing overall MAE by 4.91% and high MAE by 19.02% on average. The initial assignments reduced both by more there, 5.24% and 24.68%. A gain against three mixture networks does not isolate any benefit of reassignment.
The [STEAD pilot](../results/assignment_risk/pilot/stead_ledger.csv) lowered both errors at all three deadlines, by 5.56% overall and 51.51% for M5+ on average. Across those three evaluations 4,812 high-label errors went down, 216 went up, and there were 2,646 new true and 7,229 new false threshold crossings. Counts can repeat across deadlines.
The [CWA pilot](../results/assignment_risk/pilot/cwa_ledger.csv) missed at 3 seconds. High MAE fell by .13401 magnitude units while overall MAE rose by .00359. Both measures improved at 1 and 5 seconds. With Chile's 1-second failure the total is **13/15**.
