# How much did the evidence thresholds help in regression?

[P183 rule](switch.md) · [P184 protocol](protocol-184.md) · [P186 with individual observations](resolvent.md) · [P188 protocol](protocol-188.md)

**The primary empirical test of the positive floor failed.** The smallest evidence threshold in the product-only class requires giving some weight even when the evidence is weak. That improved the average high-gain estimates slightly on the 28 original datasets and made them slightly worse on the other 25. A simple fixed weight on measured gains won on both panels at the primary sample size.

## Direct comparison

Both panels were already familiar. There are two orientations per dataset, five folds, two seeds and eight draws of 32 calibration groups. Each fold's high labels are the upper 5% according to its training cutoff, with ties included. We average squared discrepancies for every ordered pair of changes in high-label absolute error from the same base forecast. A low label contributes zero and counts in the denominator. Units are millionths of the squared training range. Lower is better. The reported MAEs use the training range as their unit. High MAE uses high labels alone.

| Rule | 28 tasks, high pair MSE | Overall MAE | High MAE | 25 tasks, high pair MSE | Overall MAE | High MAE |
|---|---:|---:|---:|---:|---:|---:|
| Observations | 12.456 | .042548 | .080643 | 20.496 | .047897 | .082656 |
| Model integration | 7.126 | .041599 | .085321 | 11.175 | .046541 | .086176 |
| Fixed quarter | 5.718 | .041656 | .082468 | 9.519 | .046745 | .084180 |
| Predictable correction P153 | 6.543 | .041616 | .084920 | 10.844 | .046555 | .085802 |
| P172 | 5.358 | .041651 | .082683 | 9.784 | .046708 | .084269 |
| P177 | 5.609 | .041631 | .083277 | 10.034 | .046636 | .084362 |
| P184 with neutral evidence | 5.926 | .041602 | .083293 | 9.712 | .046653 | .084811 |
| P184 with zero floor | 6.141 | .041622 | .083707 | 10.844 | .046635 | .085095 |
| **P184 positive floor** | **6.124** | **.041621** | **.083643** | **10.853** | **.046638** | **.085071** |

Sources are the [28-task means](../results/switch_numeric/ird/means.csv) and [25-task means](../results/switch_numeric/ctr/means.csv). The computations reconciled 8,704 and 7,667 overlapping task records against the previous estimates. These checks cover both repeats.

Giving families equal weight, the high-pair discrepancies for P184 vs zero floor were 6.919 vs 6.942 and 9.148 vs 9.137. Either direction could reverse when one dataset was omitted. The difference after deletion ranges from −.0212 to +.0063 on the [first panel](../results/switch_numeric/ird/deletion.csv) and −.0013 to +.0191 on the [second](../results/switch_numeric/ctr/deletion.csv). The P184 disadvantage against fixed quarter survived every single deletion.

## Forecasts

P184 passed both goals against the first forest in 46/56 and 38/50 orientations, with 43 and 38 passing on both repeats. Against zero floor it won on both goals 14 times and lost 11 on the first panel. The counts were 10 and 15 on the second. It lowered mean high MAE on both panels but increased overall MAE on the second. Against fixed quarter the ordinary MAE was lower and high MAE was higher in both. See [first contrasts](../results/switch_numeric/ird/contrasts.csv) and [second contrasts](../results/switch_numeric/ctr/contrasts.csv).

The floor changed at least one decision in 51.2% and 49.7% of draws. Average absolute movements were only .000091 and .000138 of the training range. The high-end mean weight on observations increased from .209 to .221 on the first panel and from .254 to .264 on the second. Full switches differed by less than .02 percentage points on both. See [weight diagnostics](../results/switch_numeric/ird/diagnostics.csv) and the [second study](../results/switch_numeric/ctr/diagnostics.csv).

## Does the sample size matter?

The answer reverses against the fixed quarter at larger budgets. At 128 groups P184's high-pair errors were 3.275 vs 4.219 and 5.649 vs 6.842. On the full calibration fold they were 2.735 vs 4.043 and 3.909 vs 6.410. At the 99th percentile with 32 groups one difference went each way. At the primary cutoff in draws without any high calibration labels, P184 and the fixed quarter scored 3.770 vs 3.921 and 6.582 vs 6.020.

These differences motivate checking whether a rule can adapt to the number and quality of independent confirmations. Minimizing the amount of evidence needed for a switch solves a precise mathematical problem. Its empirical value still depends on how the tests and the variance budget are chosen.

## Earthquakes

[The separate earthquake study](protocol-185.md) met the original 15 point criteria on the five smaller retrainings. Against the three-mixture reference, the equal-cell reductions were 4.83% overall and 39.72% high. The pooled-record reductions were 4.94% and 12.89%. The same 15 point comparisons passed against the equal heterogeneous pool, fifteen ordinary mixtures and the supervised baseline labeled ordinary. Equal events and deleting any one sequence retained the primary direction against three mixtures in all 15. Eight simultaneous descriptive limits and 14 checks of the residual band passed. There were 64,999 increased high errors out of 260,583 high record-by-deadline outcomes, with 40,414 additional false and 32,781 additional true threshold crossings.

| Catalogue | Overall MAE change | High MAE change | Simultaneous passes |
|---|---:|---:|---:|
| Chile | −4.73% | −64.55% | 2/3 |
| CWA | −3.05% | −10.39% | 1/3 |
| GEOFON | −2.61% | −27.17% | 0/3 |
| INSTANCE | −5.45% | −43.27% | 2/3 |
| STEAD | −8.33% | −53.20% | 3/3 |

**The switching rule did not earn a preference over its controls.** Against predictable weighting P153, P184 won both goals in four cells and lost both in two. In the other nine the goals conflicted. Averaging the 15 relative changes gave +0.20% overall and −1.32% high. Pooling recordings gave −0.49% overall and +0.09% high. Compared with the same switching rule with its floor set to zero, there were no joint wins, five joint losses and two ties. The floor gave slightly worse means on both measures, under either aggregation. A theoretical advantage in how quickly a weight can switch need not translate to better forecasts.

[Smaller retrainings](../results/switch_risk/pilot) · [Uncapped USGS](../results/switch_risk/uncapped/mlaapde_ledger.csv) · [Implementation](../experiments/switch_audit.py). The uncapped USGS comparison passed all three point criteria against the original reference, with reductions of 1.64% and 9.83%. The same nominal results were available with earlier procedures.

### Historical weights

The [earlier fits](../results/switch_risk/archive) gave 15/15 point improvements against three mixtures, seven against pooling, 15 after equal event weighting and 15 after removal of any one sequence. Eleven simultaneous checks and twelve residual-band checks passed against three mixtures. Mean reductions were 3.07% overall and 30.21% high. Pooling records gave 1.79% and 9.13%. Across deadlines 82,527 high errors increased and there were 36,211 additional false and 25,190 additional true crossings. Against P153 there were three joint wins and one joint loss. Against the otherwise identical zero-floor rule there were no joint wins or losses and two exact ties in MAE. Historical decision calibration may overlap neural training. The primary test remains the smaller retrainings.
