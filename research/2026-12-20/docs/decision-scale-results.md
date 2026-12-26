# Does the result survive larger training runs?

[Plan](decision-scale.md) · [Pilot](decision-earth-results.md) · [Earlier Chile results](full-chile.md) · [Station replay](station-stability.md) · [Decision](decision-report.md)

**No candidate passed all six comparisons against the pool.** P248 still improved both MAEs relative to the original mixture at every deadline in both catalogues. At one second in Chile its high MAE fell by 11.29% relative to the pool, while overall MAE increased by 0.01092%. P274 missed the pool three times, including a loss on both metrics at five seconds in Chile. Against the ordinary expanded CatBoost, both candidates passed at every deadline in Chile and none in GEOFON.

The underlying records are the same ones used in the pilot. The larger primary networks were complete and P248's comparisons with the waveform models were already known. We froze a [supplementary comparison](https://github.com/AyushGupta05/Earthquake/commit/d3beded02fd4b5ad4c2fb20900557c37630771b4) before training the larger P274 controls and the larger ordinary comparisons. The two catalogues were available because all 75 primary network states per catalogue existed. We used the same five assignments, calibration roles and test recordings. The separate Chile test partition remained closed. These are exploratory comparisons.

## Original units

Entries are **overall MAE / high-target MAE**. Mix is the three-network mixture. Pool takes the median of the pooled 15 forecasts. Tree is CatBoost MAE on the raw feature set using the fit and calibration labels. A is the P248 projection and B is the P274 distance-score procedure. We held each method fixed across all six cells.

| Catalogue | s | Mix | Pool | Tree | A | B |
|---|---:|---:|---:|---:|---:|---:|
| GEOFON | 1 | 0.556305 / 1.608474 | 0.554347 / 1.553889 | 0.492148 / 1.518330 | 0.531708 / 1.340732 | 0.562902 / 1.345684 |
| GEOFON | 3 | 0.495075 / 1.411102 | 0.489476 / 1.346307 | 0.420018 / 1.196867 | 0.468700 / 1.105646 | 0.474601 / 1.069291 |
| GEOFON | 5 | 0.466252 / 1.295157 | 0.460615 / 1.237391 | 0.391006 / 1.002438 | 0.438871 / 0.977508 | 0.437782 / 0.861187 |
| Chile | 1 | 0.204211 / 1.396299 | 0.199096 / 1.392916 | 0.231994 / 1.500031 | 0.199118 / 1.235686 | 0.198670 / 1.366517 |
| Chile | 3 | 0.160783 / 0.940531 | 0.155086 / 0.706881 | 0.198381 / 1.004487 | 0.154886 / 0.613466 | 0.155642 / 0.679284 |
| Chile | 5 | 0.144185 / 0.960378 | 0.137590 / 0.658122 | 0.190677 / 1.199747 | 0.137291 / 0.475155 | 0.137804 / 0.670863 |

[All GEOFON scores](../results/decision/scale/geofon_scores.csv) · [All Chile scores](../results/decision/scale/chile_scores.csv) · [GEOFON paired changes](../results/decision/scale/geofon_pairs.csv) · [Chile paired changes](../results/decision/scale/chile_pairs.csv)

## Which conclusions depend on the baseline?

Each entry gives **passes / passes after every one-sequence deletion / passes with both simultaneous upper limits**. Each denominator is six. Limits use the original family size of 30 for a single method pair. The last row requires the same candidate to meet the conditions for each of the first three rows in the same cell. These checks are descriptive.

| Reference | A | B |
|---|---:|---:|
| Mix | 6 / 6 / 6 | 5 / 5 / 3 |
| Pool | 5 / 4 / 3 | 3 / 2 / 0 |
| Tree | 3 / 3 / 3 | 3 / 3 / 2 |
| Own ablation, quarter step or CRPS | 4 / 3 / 3 | 1 / 1 / 0 |
| All three references | 2 / 1 / 0 | 1 / 0 / 0 |

Only A in Chile at 3 seconds passed against all three after every sequence deletion. Its maximum change in overall MAE against the pool after deleting a sequence was about −0.000006. At 5 seconds the corresponding maximum was +0.000119. B's 1-second win there reversed to +0.000014 under one deletion. GEOFON has 562 high records in 50 events and 46 sequences. Chile has 103 in 12 events and eight sequences. One Chile sequence supplies 28 of those 103. There is little evidence here about unseen large earthquakes.

### Why the one-second result is fragile

In Chile, A minus pool was **+0.00002174572 / −0.15722942**. That tiny positive value is a failure under the predeclared rule. The [decomposition](../results/decision/diagnostics/scale_changes.csv) identifies the source. Below six, the increase was +0.00005378. At the observed prevalence of 0.02037%, the high improvement could offset only +0.00003203 below six. Holding the two conditional errors fixed would require 0.03420% high for break-even. This calculation illustrates sensitivity to the target mix.

* Four of five [individual folds](../results/decision/diagnostics/scale_folds.csv) passed. Fold 4 lost +0.001429 overall. All five improved on high MAE. Counting events equally gave +0.000115 overall, while counting sequences equally gave a win.
* Removing the 100 P67 test flags, all below six, changed the overall difference to −0.00005406. The mean absolute-error difference on those 100 records alone was **+0.38325**. The flags had already been excluded from fitting and calibration. This was the only pass reversal after test-flag exclusion among all 48 primary contrasts at larger scale. We retain the original test cohort throughout the main analysis.
* Even the simpler quarter step's overall gain of 0.00001169 against the pool turned into a loss under a single deletion. A positive result of this size would also be fragile.

## What changed with scale?

In GEOFON, the pilot cap already admitted all eligible training recordings. All 15 assignments reproduced the same raw CatBoost forecasts for both losses in both training roles. The plain, LDS and DenseWeight tree predictions also matched exactly. With wider, longer-trained neural fits, both candidates still lost overall to expanded CatBoost at every deadline, even while both reduced high MAE every time. B lost its 1-second gains over both neural references. A's 5-second high change against the ordinary tree went from +0.000308 to −0.024930, with overall MAE still 12.24% worse.

In Chile, training rose from at most 32,768 recordings to 252,869–315,974 per assignment and the network size and epoch budget changed. The six candidate comparisons with the expanded tree all changed from failures to passes. The models and their representations respond differently to scale. This comparison cannot identify separate effects for the training set, architecture and epoch count.

Against the pool, A lost its 1-second pass in Chile and B lost its 3- and 5-second passes. B used its extra distribution in only **one of 15** Chile calibration choices and **five of 15** in GEOFON. At 3 and 5 seconds in Chile its predictions were identical to the point-only and CRPS alternatives. It passed the paired criterion against either alternative only at 1 second in Chile. A beat the quarter step on both metrics in GEOFON at all deadlines and in Chile only at 5 seconds. That last comparison reversed under deletion.

## Audit

The [pilot replay](../results/decision/scale_pilot.json) reproduced all 26 common outputs for one assignment exactly. We compared 28 outputs in GEOFON and 27 in Chile at each duration. The missing Chile control is the 15-mixture bank that requires 60 additional networks. We retained the three-mixture and full primary 15-network comparisons. All forecast sources are bound by the [input ledger](../results/decision/scale_sources.json).

Among the eight planned method pairs at each deadline, changing scale changed 14 of 48 paired decisions. The files for [GEOFON](../results/decision/scale/geofon_contrasts.csv) and [Chile](../results/decision/scale/chile_contrasts.csv) distinguish changes in each sign from changes in the joint decision. The independent scorer for [GEOFON](../results/decision/verification/scale_geofon.csv) and [Chile](../results/decision/verification/scale_chile.csv) recomputed both MAEs for every output and eight primary contrasts per cell. Its largest absolute difference across the recorded checks was below $1.8\times 10^{-15}$. None of the primary decisions changed using differences of means, compensated arithmetic or float32 predictions. Changing the implementation that supplies a prediction is a separate [station stability question](station-stability.md).
