# How much correction does the randomized audit retain?

[The design](balanced.md) spreads the available correction across events. It can make a statistical test easier to pass when a few events account for a large fraction of the change. It can also suppress the very changes most likely to help.

The [protocol and software](https://github.com/AyushGupta05/Earthquake/commit/189858f7ee36a60d74bce8ee531f01714ddc16bf) preceded the event split. The [realized assignments](https://github.com/AyushGupta05/Earthquake/commit/89eff2b5df865ce3796f0de2304b4b04931f2051) were saved before measuring the outcomes. One fair coin assigns all the stations of each event to an arm. For each deadline we examine both directions of transfer between the arms. A correction estimated on one side is tested on the other. Every forecast and possible movement is fixed before randomization. We pool the five historical held-out folds for this audit.

**What the split can show.** A bound for an unsafe decision on the hidden complement of a fixed batch, over the random allocation of events to arms. The allowance for the primary P117 method is .05 across the thirty directions. No independent-earthquake assumption is needed for that randomization statement. But members of the same sequence can be on opposite sides. The original neural predictions were trained in overlapping folds. A batch audit provides no assurance about future earthquakes, an unseen location, or a new neural training run. The calibration needs a batch of forecasts and labels. It cannot be run on a single incoming record.

## Primary evaluation

All entries use the original mixture as reference. Percent changes are unweighted means across the 15 catalogue and time pairs. Success requires an overall MAE change of at most zero with *strictly negative* high-label MAE change. The band column counts joint passes that also protected 95–99% residual CVaR. An active direction uses a nonzero fraction. The count check tests whether the observed number of events with movable high labels supports a separate strict gain on the complement. All rows except the last two use the new event assignments.

| Rule | Joint | Band | Below T no worse | Mean overall | Mean high | Active | Count check |
|---|---:|---:|---:|---:|---:|---:|---:|
| P117, designed by event | 12 | 12 | 15 | −1.05% | −8.72% | 24/30 | 18 |
| Proportional within each event | 12 | 12 | 15 | −1.06% | −8.72% | 24/30 | 18 |
| One utility score | 12 | 12 | 15 | −1.06% | −7.86% | 24/30 | 18 |
| Uniform shrinkage to the same volume | 15 | 14 | 15 | −1.14% | −9.15% | 28/30 | 22 |
| Unmodified capacities with the same test | 15 | 14 | 15 | −1.14% | −9.17% | 28/30 | 22 |
| Separate decisions for each fold | 9 | 9 | 15 | −0.88% | −5.88% | 79/150 | 30 |
| Earlier sequence split, designed | 9 | 9 | 15 | −0.32% | −4.56% | 18/30 | 6 |
| Earlier sequence split, unmodified | 3 | 3 | 15 | −0.22% | −1.90% | 6/30 | 6 |

Zero active directions caused a measured overall MAE increase in this table. Each of the 28 active transfers of the raw capacities improved some high-label observations, although only 22 passed the count check. At 5 s in GEOFON the worst change in the residual band was +.000035 with raw capacities. All protected rules preserve decisions at 3.95, 4, T−.05 and T and avoid increasing any high-label error. Removing the locks from P117 added 1,252 new false high-threshold crossings. It left the joint count at 12.

**Why the primary rule failed.** GEOFON has 2,212 events. The design increased the average effective number of events contributing movement from 558 to 1,211. It kept 61.0% of the original volume. The improvement near a zero step fell by more than the required safety threshold. At 3 s the two initial gains fell from 178.84 and 166.68 to 24.04 and 36.05. The required threshold dropped from 177.15 to 70.85. Both designed transfers consequently chose zero. The same thing happened at 1 and 5 s. Uniform shrinkage retained the same total volume and passed every deadline. This implicates **which events lost movement**. The other four catalogues retained over 99% each on average.

The test-free locked control takes the full step of up to .25 toward the compact estimate, restricted to upward moves and the next protected boundary. It passed 15 joint comparisons and the full residual band in all 15. Changes averaged −1.41% and −10.97%, ten equal-event comparisons passed, seven passed the family check and below-cutoff MAE rose by .000456 in Taiwan at 1 s. It gives a simple one-station comparator. Its success here did not hold across [California transfer panels](california.md#transferring-the-protected-corrections). The test-free *designed* control passed all 15 after pooling the arms, but raised overall MAE on two hidden arms. This distinction is lost if only the combined averages are reported.

## Secondary evaluations

| Source and number of models | Cells | P117 joint | Unmodified joint | Unmodified band | Unmodified overall | Unmodified high |
|---|---:|---:|---:|---:|---:|---:|
| Archive, 5 | 15 | 12 | 15 | 15 | −0.90% | −8.82% |
| First four pilots, 15 | 12 | 11 | 12 | 12 | −2.53% | −11.26% |
| First four pilots, 5 | 12 | 11 | 12 | 12 | −2.26% | −10.80% |
| California 2019–23, corrected, 15 | 3 | 3 | 3 | 3 | −1.79% | −16.57% |

The five-member archive control accepted 29/30 transfers, preserved below-cutoff MAE in all cells and raised no individual high-label error. In both four-pilot panels the P117 failure was at 1 s on GEOFON. California P117 gained 1.77% overall and 15.26% high with 6/6 active transfers and six count passes.

These comparisons have no simultaneous guarantee across selection of controls, budgets or split units. The sequence results reuse the earlier P114 assignments after we saw the outcomes. They suggest the allocation can help when many records share a coin. The new event evidence gives no reason to prefer the designed rule.

[Protocol](protocol-117.md) · [Event split](../results/balance/events.json) · [GEOFON transfers](../results/balance/15/archive/geofon_transfers.csv) · [Taiwan ledger](../results/balance/15/archive/cwa_ledger.csv) · [Five-model evidence](../results/balance/5/archive/geofon_ledger.csv) · [California](../results/verified/balance/15/archive/ceed_local_ledger.csv)
