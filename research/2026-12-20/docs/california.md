# What transferred to California?

[Training plan](protocol-03.md) · [Other candidates](protocol-39.md) · [Correction](protocol-53.md) · [Older years](protocol-51.md) · [Later years](protocol-59.md) · [Source](https://arxiv.org/abs/2502.11500)

California is a separate experiment. It does not enter any of the original 15 counts. The source years and scoring procedures matter here. A new neural fit tested on a held-out block in 2019–23, a frozen model run on **earlier** records and a frozen model run on **later** records answer three different questions.

## Why we retrained

The latitude and longitude columns used in the first CEED grouping described stations. Treating a station as an event source introduced a substantial error. Grouping earthquakes using the event locations in the HDF5 headers showed that [13 of 14 true M5+ sequences](../results/ceed_split_repair.csv) crossed folds in the original version. Those sequences contained 194 of 196 M5+ recordings. The correction was specified before reading California magnitude results. We retained the first run for diagnosis. After replacing these locations we recomputed groups and folds and trained 75 new neural models from scratch. The inference inputs do not include source coordinates or source distance.

The 2019–23 northern evaluation uses 305,260 recordings of 68,756 earthquakes in 13,514 sequences. M5+ includes 196 recordings of 21 earthquakes in 14 sequences. Their effective sequence count under recording weights is about 8.1. Estimates use a single station, a supplied P pick and one of the 1, 3 and 5 second crops. The base network is the smaller half-width version specified in P03. All neural training, calibration and testing in this section use the corrected grouping. Decision calibration in P03 can reuse neural training events, unlike the smaller [separate-calibration pilots](fresh.md).

## Held-out sequence folds in 2019–23

P2 is the original protected candidate here. [P39](protocol-39.md) separately names the P36 ordered and P32 residual comparisons. P58 is the subsequent compact candidate named for the **later-year** transfer. These designations are unchanged. Table cells show MAE on all recordings followed by MAE on M5+ recordings. Smaller values are better.

| Estimator | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| Ordinary three-mixture median | .28730 / 1.03374 | .21599 / .92398 | .19595 / .92362 |
| Three distance-supervised equivariant models | .29329 / .74846 | .21777 / .64688 | .19629 / .67868 |
| Equal fifteen-model pool | .28230 / .89928 | .21057 / .77730 | .18976 / .79009 |
| [P2](../results/verified/confirm_ceed_local_m5.csv) | .28592 / .78713 | .21418 / .66273 | .19384 / .67398 |
| [P58](../results/verified/ledger_ceed_local_compact.csv) | .27969 / .63015 | .20873 / .48642 | .18788 / .50230 |

* **P2** passed at all three deadlines against the three ordinary models. The average changes in overall and M5+ MAE were −.80% and −26.39%. No individual M5+ error increased. The comparison still held on removing each sequence in turn. P2 lost on overall MAE to the simple fifteen-model pool at all three times. It made 318 additional false and 280 additional true upward crossings at M5, counted across deadlines. The separate zero in alert_flips in that table concerns the 3.95 cutoff. In the [M4 repricing sensitivity](../results/verified/confirm_ceed_local_m4.csv), with 1,380 recordings in 72 M4+ sequences, the corresponding changes were −.81% overall and −6.55% on high labels. Repricing differs from applying an unchanged M5 rule to a different subgroup.
* **P58** passed against each of the first three rows in every column. Against the ordinary three the means were −3.38% overall and −44.00% on M5+. The signs survived equal event weighting, leave-one-sequence deletion, exclusion of flagged examples, and the study's family-wise upper bound. Every CVaR from 95% to 99% passed. There were 41 M5+ recording–deadline pairs with larger error, 368 additional false and 298 additional true upward crossings. Restricting the method to retain the original side of M5 gave −3.38% overall and −33.28% on M5+ and still harmed 37 individual pairs.
* The five folds share training sets. These are retrospective estimates with few independent large events and substantial prior exploration. The family-wise diagnostics do not account for every model tried. The figures do not establish earthquake warning performance, especially when P picks would have to be estimated live.

A second [calibration test](protocol-60.md) used only sequences withheld from each neural fit. The fitted calibration rule for each third of a held-out fold used the other two thirds, with the same original network weights. [P60](../results/verified/ledger_ceed_local_calonly.csv) passed at all three deadlines, averaging −3.26% overall and −40.21% on high labels. The training and evaluation histories overlap across fold fits. Treat this as a sensitivity analysis.

The extended homogeneous ensemble is complete. Its training used the implementation fingerprint of the corrected 75 networks. An attempted restart with the later [flat-CDF guard](grid.md) correctly stopped before any additional fit because the implementation digest had changed. Restoring the guard used for those 75 networks reproduced the required digest. Do not substitute an implementation by editing its fingerprint.

### Independent amplitude response model

All 15 additional [P7](protocol-07.md) networks, three seeds for each corrected fold, are now complete. The [static amplitude response model](response.md) and the ordinary reference are trained on the earlier, smaller local schedule. P7 averages the three-mixture report with the response distribution's median after tripling the weight of M5 and larger. This is an additional controlled comparison on the corrected 2019–23 data.

| P7 | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| All / M5+ MAE | .28578 / .85917 | .21389 / .72845 | .19323 / .73794 |
| Change vs three mixtures | −.00152 / −.17457 | −.00210 / −.19553 | −.00272 / −.18568 |
| Change vs fifteen ordinary mixtures | +.00174 / −.17491 | +.00069 / −.20176 | +.00016 / −.19927 |

Across the three deadlines P7 reduced overall error by .96% and M5+ error by 19.38% on average against the original three. All three passed the residual-band comparison and the two later estimates passed the simultaneous limits. The [same records scored against fifteen independent ordinary fits](../results/verified/ordered_ceed_local.csv) show a consistent overall penalty. The [full ledger](../results/verified/ledger_ceed_local.csv) includes the other comparisons. The sample contains 196 high records from 21 events in 14 sequences. P7 added 48 false and 123 true threshold crossings across the three deadlines.

The [grid audit](../results/verified/grid_ceed_local.csv) screened six ensembles and 150 individual network exports. It found 119 forecasts with all probability on boundary bins, including repeated occurrences across calibration panels. Excluding the 50 distinct records involved, none high, [preserved all P7 comparison signs against the three mixtures](../results/verified/grid_sensitivity_ceed_local_full.csv). The file search now uses the five neural head directories plus the ordered model directory. A prior broad search stopped at an unrelated decision cache sharing the seed filename convention. No neural weights or calibration outputs were changed to resolve this.

## Earlier-year stress test, diagnostic version

The [initial training split](../results/temporal/transfer/initial/) had the grouping problem above. The **test** clusters use the corrected locations. The test years, 2014–18, precede the training years. Apply fold 0 exactly as specified in [P51](protocol-51.md), with no adaptation. Lower magnitudes are sampled by region and year and reweighted. The table shows P49 minus the three-free reference. Values in each cell give the changes on all records and M5+ records, in magnitude units. These comparisons cannot replace the corrected training run.

| Panel | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| [Northern, 41,508 records](../results/temporal/transfer/initial/nc_fold0_primary.csv) | −.00332 / −.36122 | −.00506 / −.37723 | −.00577 / −.36910 |
| [Southern, 43,297 records](../results/temporal/transfer/initial/sc_fold0_primary.csv) | −.00616 / −.29898 | −.00384 / −.28003 | **+.00360** / −.24503 |

In the north the result passed three times against the specialist and once against the simple pool. In the south it passed once against the specialist and **zero** times against the pool. Across all five source fits the joint counts versus the original reference were 15/15 and 12/15 in the north and south respectively. The other four fits are sensitivity tests using the same test earthquakes. The simple pool itself passed all three southern comparisons against the ordinary reference in fold 0. Thus overcoming the regional change is an important open problem.

The northern sample includes 109 M5+ records from 18 events in 12 sequences. After excluding potential shared origins, repeated or zero prefixes and nonpositive arrival lags there were only 38 M5+ records of eight events in four sequences. P49 still passed three times against the ordinary reference in that subset. The south has 237 records from eight M5+ events in six sequences, and **no** M5+ observations left in the exclusion analysis. Those comparisons have no scores. At M4+ the same southern 5 s failure persisted. The training site offset table covered 88.3% of the weighted northern sample and 5.1% of the southern sample. These rates do not establish causality. The no-offset control also missed 5 s in the south.

The raw station callable and batch path were compared on three examples per year and deadline. The maximum P49 differences in fold 0 were .00721 north and .00145 south. The [extractor](../experiments/temporal_tables.py) verifies the sizes, method roster, direct differences and joint signs, and reports maximum deviations by year and deadline. The full sample includes all comparison methods and references. The primary candidate also has annual and exclusion tables. No single-record inference logs are needed in the publication.

## Earlier years with corrected source locations

The P51 cohorts stay fixed. Applying the P53 source correction to the 2019–23 fits changes the weights learned by the networks and the subsequent calibration. The following are fold-zero P58 differences, method minus comparator, in magnitude units. The overall metric uses sampling weights to account for the subsample of small events. All eligible high observations were selected. Columns without M5+ use **overall MAE**.

| 2014–18 | vs mix | M5+ vs mix | vs equal pool | M5+ vs equal pool |
|---|---:|---:|---:|---:|
| [North](../results/temporal/transfer/verified/nc_fold0_primary.csv) 1 s | −.003093 | −.285081 | +.001324 | −.330356 |
| North 3 s | −.004305 | −.312935 | +.001172 | −.328165 |
| North 5 s | −.005731 | −.335864 | +.000325 | −.322129 |
| [South](../results/temporal/transfer/verified/sc_fold0_primary.csv) 1 s | −.004082 | −.235628 | +.010578 | −.197869 |
| South 3 s | −.007935 | −.208316 | +.001596 | −.271281 |
| South 5 s | −.003408 | −.248780 | −.000266 | −.242318 |

The comparison to the original mixtures passed all six, including leave-one-sequence and equal-event checks. All six also passed for M4+. The equal pool won overall in five of six. The joint comparison to eqdgr passed in all three northern cells and one southern cell. The clean northern set still passed all three versus mix with 38 high recordings. The clean southern high-label set is empty. Both the [northern](../results/temporal/transfer/verified/nc_fold0_controls.csv) and [southern](../results/temporal/transfer/verified/sc_fold0_controls.csv) tables give the remaining controls.

## Later-year stress test

[P59](protocol-59.md), [P61](protocol-61.md) and [P62](protocol-62.md) fix the primary P58 forecast at fold 0 and require separate northern and southern reports. The [2024–25 inventory](../results/forward_inputs.csv) has only seven M5+ northern recordings of two earthquakes in a **single** sequence and 32 M5+ southern recordings of two earthquakes in two sequences. A delete-sequence check on the first subset cannot be calculated. The full fixed assignment remains useful as a stress test. It is too small for a reliable inference about the average behavior on future large earthquakes.

The designated model completed the unmodified later-year test on 21 December at 08:35 UTC. The following changes are in magnitude units. Negative means an improvement. Each M5+ column compares exactly the same recordings. The last two columns show overall changes against the stronger alternatives. P58 improved M5+ versus both alternatives in every row.

| Region and deadline | Overall vs mix | M5+ vs mix | M4+ vs mix | Overall vs pool | Overall vs eqdgr |
|---|---:|---:|---:|---:|---:|
| [North](../results/temporal/forward/verified/nc_fold0_primary.csv) 1 s | −.006125 | −.060349 | **+.02796** | −.002288 | −.013218 |
| North 3 s | −.007146 | −.106463 | **+.00100** | −.001355 | −.006610 |
| North 5 s | −.008430 | −.255424 | −.01834 | −.001409 | −.005308 |
| [South](../results/temporal/forward/verified/sc_fold0_primary.csv) 1 s | −.000164 | −.374765 | −.01612 | **+.012616** | **+.014624** |
| South 3 s | −.008453 | −.351885 | −.01022 | **+.002590** | **+.011332** |
| South 5 s | −.006637 | −.404931 | −.01239 | **+.000625** | **+.002521** |

This is 3/3 against all three comparators in the north and 3/3 against the original mixture in the south. **Southern overall MAE increased versus the fifteen-member pool and versus eqdgr at all deadlines.** The southern improvement over the ordinary mixture at 1 s was only .045%. It reversed when weighting events equally, when limiting to native 100 Hz records and on the 2024 rows alone. The signs against the ordinary mixture survived the predefined clean filter on the combined years in both regions. In the north there are 69,207 total records, 409 M4+ records in 25 sequences and no M5+ records in 2025. In the south the counts are 84,217 total and 510 M4+ records in 25 sequences.

### Each of the four M5+ events

Cells show P58 MAE followed by the range of its station predictions. Ranges are extrema, not uncertainty intervals. Refer to the [northern](../results/forward/verified/forward_nc_fold0_events.csv) and [southern](../results/forward/verified/forward_sc_fold0_events.csv) tables for the ordinary mixture MAE and other rules.

| Year, catalogue label and records | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| North 2024, M7.00, 3 | 2.147 (3.90–5.40) | 2.048 (4.14–5.39) | 1.434 (5.34–5.81) |
| North 2024, M5.25, 4 | .218 (5.32–5.62) | .165 (5.34–5.46) | .132 (5.35–5.43) |
| South 2024, M5.22, 6 | .548 (2.73–5.46) | .317 (4.30–5.53) | .304 (4.37–5.67) |
| South 2025, M5.21, 26 | .331 (3.14–5.87) | .178 (4.65–5.59) | .163 (4.43–5.51) |

Even after 5 s every station underestimated the M7.00 event by more than a magnitude unit. On the M5.25 event 1 s MAE rose from .121 to .218. Across deadlines the M5 forecasts added 68 false and six true crossings in the north, and 125 false and 61 true crossings in the south. These are station records counted at each deadline. Four northern and eleven southern high-label errors increased. The [north](../results/temporal/forward/verified/nc_fold0_controls.csv) and [south](../results/temporal/forward/verified/sc_fold0_controls.csv) control tables retain the other alternatives. No uncertainty calculation can create more large events.

~~~sh
python -m experiments.temporal_tables --period transfer --split initial
python -m experiments.temporal_tables --period transfer --split verified --folds 0
python -m experiments.temporal_tables --period forward --split verified --folds 0
~~~

Run the table commands only after completing the corresponding transfer predictions. The last two are for the corrected models. Additional source folds should be summarized separately.
## Transferring the protected corrections

[P115](protocol-115.md) froze the order, interval and fixed-step rules learned in 2019–23 and repeated the comparison on both periods. The quantities below count deadlines passing the unrounded two-metric test for M5+ against the original mixture in fold zero. The last column uses the equal fifteen-member pool as reference for the same 12 cells. All the restricted corrections protect high labels **relative to mix**. No individual guarantee applies relative to the pool.

| Rule | [North 2014–18](../results/protected/transfer/transfer_nc_fold0_comparison.csv) | [South 2014–18](../results/protected/transfer/transfer_sc_fold0_comparison.csv) | [North 2024–25](../results/protected/forward/forward_nc_fold0_comparison.csv) | [South 2024–25](../results/protected/forward/forward_sc_fold0_comparison.csv) | vs pool |
|---|---:|---:|---:|---:|---:|
| P58, unrestricted | 3 | 3 | 3 | 3 | 4 |
| P95, intervals | 2 | 0 | 3 | 0 | 2 |
| P98, event weighting | 2 | 0 | 3 | 0 | 2 |
| P101, all scales | 0 | 3 | 3 | 3 | 0 |
| P103, allowance | 2 | 0 | 3 | 0 | 1 |
| P108, allocation | 2 | 0 | 3 | 0 | 0 |
| Fixed .25 cap | 2 | 0 | 3 | 0 | 2 |
| Half the .25-capped step | 3 | 0 | 3 | 0 | 0 |

The fixed .25 step **raised** overall MAE by .006646, .006438 and .010719 in the later southern years, despite reducing high MAE by .19134, .18696 and .20082. Across both regions and periods it added 212 false and 237 true M5 crossings. Locking the thresholds removed the new crossings and left the joint count unchanged. P101 passed more cells but every improvement in M5+ MAE was below .002. A tiny improvement from nearly unchanged forecasts has a different practical meaning from P58's changes.

These are comparisons on the same source fits and target observations. They are useful for rejecting overly broad transfer claims. They do not give independent validations of successive choices.

## All five corrected source fits

[Repeated-training audit](../experiments/temporal_audit.py) · [All comparisons](../results/temporal/repeated.csv) · [M5 cells](../results/temporal/repeated_m5.csv) · [M4 cells](../results/temporal/repeated_m4.csv)

Completed on 22 December. Each of the five 2019–23 fits makes forecasts for the **same** observations in both regions and periods. Within each of the 12 cells we average the five errors for each rule before taking a relative difference. The percentages here weight the 12 cells equally. They describe choosing one of five fits uniformly at random. Averaging the five forecasts before scoring would be a different experiment. A fit passes if all-record MAE does not increase and M5+ MAE decreases strictly. Values in parentheses give the number of cells in which **all five** passed.

| Rule versus three ordinary mixtures | Overall | M5+ | Cells passing on average (all five) | Fits passing of 60 | Fits improving M5+ |
|---|---:|---:|---:|---:|---:|
| P49 | −1.58% | −35.42% | 11 (9) | 55 | 60 |
| P58 | −1.78% | −35.83% | 12 (10) | 57 | 60 |
| P58, ordinary endpoint | −2.13% | −13.66% | 12 (9) | 55 | 57 |
| P58, halfway to tilted median | −1.96% | −29.42% | 12 (11) | 58 | 60 |
| P58, full tilt | −1.60% | −38.71% | 11 (8) | 53 | 60 |
| P78 | −2.00% | −31.58% | 12 (10) | 57 | 60 |
| P82 | −1.96% | −33.05% | 12 (10) | 57 | 60 |
| Midpoint of P82's feasible interval | −2.02% | −26.98% | 12 (11) | 58 | 60 |
| Protect every high label, P95 | +.38% | −14.32% | 5 (4) | 25 | 59 |
| P122 | +.41% | −22.33% | 5 (4) | 25 | 59 |
| P127 with six members | −.05% | −15.94% | 7 (5) | 35 | 58 |
| P127 with fifteen members | +1.70% | −24.69% | 5 (2) | 22 | 59 |
| Equal pool | −2.24% | −6.67% | 9 (5) | 39 | 39 |

All three P58 misses against the ordinary reference were in Southern California at 5 s. Two in 2014–18 raised overall MAE by at most .003877 and one in 2024–25 by .000503. Averaging event-weighted errors instead of the original design-weighted errors leaves 11/12 favorable. The exception is 1 s in the later southern period. At M4+ only 46/60 fits meet the two targets. The result depends on what counts as a large earthquake.

| P58 at M5+ versus | Overall | M5+ | Cells passing on average (all five) | Fits passing | Fits improving M5+ |
|---|---:|---:|---:|---:|---:|
| Fifteen ordinary mixtures | −.52% | −37.24% | 8 (7) | 44 | 60 |
| Equal heterogeneous pool | **+.47%** | −32.55% | 3 (3) | 26 | 60 |
| Equivariant distance head | −.95% | −25.00% | 7 (6) | 35 | 59 |

The strongest warning for a new model is the cost versus the pool. Even the ordinary endpoint lost .11% overall against the pool and improved high MAE 7.79%. Increasing the strength of a correction cannot solve this on its own. The fixed half step is competitive for the joint goal against the original reference. The methods designed to avoid any harm to individual high labels often increase ordinary errors when moved to the south. None of these 60 comparisons add earthquakes to the sample.

The [earlier](../results/temporal/transfer/verified/) and [later](../results/temporal/forward/verified/) tables preserve model hashes, replay checks, fold results for the designated primary and the controls on the full populations. For the earlier years P49 in fold 0 remains the question in P51. The additional P58 comparisons there are secondary. The same rule applies to the extra source fits in the later years. See also the source protocols for [restricted forecasts](protocol-84.md), [protected steps](protocol-115.md), [retained gains](protocol-123.md) and [grouped training](protocol-128.md). To rebuild the three summaries from published tables run the following command from the study directory.

~~~sh
python -m experiments.temporal_audit
~~~
