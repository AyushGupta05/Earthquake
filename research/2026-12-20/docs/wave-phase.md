# Do shape gains persist in windows ending before the recorded S arrival?

**At 3 and 5 seconds, two of three assessable catalogues retained gains above 5%.** Among recordings with S marked outside all five seconds, F reduced high MAE relative to X by 8.33–13.56% in INSTANCE and STEAD at 3 and 5 seconds, holding the readout fixed in turn. Each of the eight comparisons also reduced overall MAE, and both signs held after every sequence deletion. Taiwan gains at those times were 2.84–3.25%. No eligible one-second comparison reached 5%. The two readouts share a fitted MAE predictor.

[Complete results](wave-a-review.md) · [All 90 timing rows](../results/wave/phase.csv) · [Specification before the subset scores](https://github.com/AyushGupta05/Earthquake/blob/f3e81d08ff409cefda45cac82a0ae6b306d23598/research/2026-12-20/docs/wave-phase.md) · [Code](../experiments/wave_phase.py)

## What the S labels cover

The first three counts after catalogue are high recordings. Inside and unknown refer to the first five seconds. The final four counts concern the fixed subset whose recorded S lies at or beyond the exclusive five-second endpoint. The last column includes lower magnitudes in this subset. Timing information never entered a predictor.

| Catalogue | High total | Inside | Unknown | High later | High events | High sequences | All later |
|---|---:|---:|---:|---:|---:|---:|---:|
| N. Chile | 103 | 0 | 103 | 0 | 0 | 0 | 0 |
| GEOFON | 562 | 0 | 556 | 6 | 3 | 3 | 2,372 |
| INSTANCE | 1,757 | 248 | 1,117 | 392 | 31 | 11 | 328,005 |
| STEAD | 1,676 | 45 | 0 | 1,631 | 709 | 451 | 517,194 |
| Taiwan | 82,763 | 1,670 | 21,712 | 59,381 | 314 | 101 | 675,802 |

Historical Chile lacks the annotation. Only six high GEOFON records meet the fixed restriction. Neither catalogue supports this comparison. In INSTANCE, 1,117 of 1,757 high recordings have missing or unusable annotations. The 392 retained high records cover all 31 high events but only 11 sequences. STEAD retains 1,631 of 1,676 high records. For STEAD and Taiwan the stored positive delays are taken as recorded. Their source-trace end and the physical phase identity were not independently checked.

## Identical subset at all three deadlines

F adds 104 fixed waveform summaries. X contains the earlier measurements and station descriptors. MAE is one ordinary CatBoost fit. D averages three trees. Negative overall change and positive high gain favor F. Stable means strict tail improvement and no overall harm both before and after every single-sequence omission. The omission check does not reapply a percentage margin.

| Catalogue | s | High | Sequences | MAE Δ all | High gain % | Stable | D Δ all | High gain % | Stable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| INSTANCE | 1 | 392 | 11 | -0.0027 | +1.29 | yes | -0.0027 | +0.46 | no |
| INSTANCE | 3 | 392 | 11 | -0.0062 | +13.56 | yes | -0.0049 | +11.74 | yes |
| INSTANCE | 5 | 392 | 11 | -0.0069 | +8.33 | yes | -0.0061 | +8.38 | yes |
| STEAD | 1 | 1,631 | 451 | -0.0003 | -1.36 | no | -0.0003 | -0.99 | no |
| STEAD | 3 | 1,631 | 451 | -0.0042 | +11.39 | yes | -0.0040 | +10.35 | yes |
| STEAD | 5 | 1,631 | 451 | -0.0039 | +11.71 | yes | -0.0034 | +13.33 | yes |
| Taiwan | 1 | 59,381 | 101 | -0.0047 | +1.56 | yes | -0.0044 | +1.77 | yes |
| Taiwan | 3 | 59,381 | 101 | -0.0069 | +2.89 | yes | -0.0064 | +2.97 | yes |
| Taiwan | 5 | 59,381 | 101 | -0.0086 | +2.84 | yes | -0.0086 | +3.25 | yes |

Both predictors give joint passes in eight of nine assessable cases at the recorded mix. With D, the small INSTANCE one-second gain is sensitive to deletion. For STEAD at one second, both predictors have **higher** high MAE on this subset despite lower overall MAE.

## Recorded S inside the current prefix

This panel changes membership with time. No one-second subset met the reporting minimum. Only eligible comparisons are shown here. All unavailable rows are marked explicitly in the CSV.

| Catalogue | s | High | Sequences | MAE Δ all | High gain % | Stable | D Δ all | High gain % | Stable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| INSTANCE | 3 | 73 | 4 | -0.0320 | +19.51 | yes | -0.0284 | +17.38 | yes |
| INSTANCE | 5 | 248 | 7 | -0.0231 | +12.63 | no | -0.0235 | +12.20 | no |
| STEAD | 3 | 15 | 13 | -0.0129 | -2.05 | no | -0.0115 | -8.63 | no |
| STEAD | 5 | 45 | 25 | -0.0136 | +7.05 | yes | -0.0129 | +6.78 | yes |
| Taiwan | 3 | 453 | 27 | -0.0333 | +4.25 | yes | -0.0341 | +1.90 | yes |
| Taiwan | 5 | 1,670 | 45 | -0.0396 | -1.65 | no | -0.0360 | +0.66 | no |

In Taiwan the three-second gains hold in both groups, while at five seconds the single MAE model worsens high error in the inside-S group. In STEAD at three seconds the high comparison changes sign between groups, but the inside-S estimate rests on just 15 high records.

**Interpretation.** The results weaken an explanation based solely on the inclusion of a labelled S arrival. They cannot show which of the fixed measurements matters or isolate P-wave physics. A recorded S pick is an imperfect timing annotation. Source distance, path, acquisition rules and the availability of picks differ across these groups. Forecast training still used the complete historical training roles. No new observations were held out.

## Reproduction

Use the [private replay environment](wave-reproduce.md) with the two source metadata tables, INSTANCE lookup and the A release digests. The full-cohort comparison checked all 30 combinations of catalogue, time and readout against the earlier forecasts, scores and omission results. The [tests](../tests/test_wave_phase.py) use synthetic records. The [bundle checker](../experiments/wave_bundle.py) checks the aggregate support, errors and flags without requiring private rows.

~~~sh
python -B -W error -m unittest discover -s tests -p test_wave_phase.py
python -B -W error -m experiments.wave_phase --seal-a "$SEAL_A" --aggregate-a "$AGGREGATE_A" --check results/wave/phase.csv
~~~

## Post-evaluation diagnostic plan

The [fixed measurements](wave-a-review.md) gave the same six historical gains of at least 5% at 3 and 5 seconds in two comparisons. Those scores are already known. A prefix ending this late could contain an S arrival. This check uses **only fixed A predictions** and retrospective timing metadata. It is a description of errors and case mix. It does not change any pass, introduce a forecast or estimate a causal effect.

The question is whether improvements are still visible among recordings whose **catalogued S pick falls outside all three windows**. We know the cache conventions and that historical Chile has no usable S field. The following specification precedes calculating the restricted errors.

1. Compare F to X for each catalogue and time separately, holding the ordinary MAE tree and D ensemble fixed in turn. The X MAE forecast was verified equal to the stored expanded tree. Report both MAEs, the high relative change and whether both signs survive deleting each observed sequence in turn. Keep the full results first. Label eligible subsets with no high records as insufficient. Show support in high recordings, earthquakes and sequences.
2. With the actual rounded P start, define the recorded delay in samples to a later S pick. For Chile, STEAD and Taiwan use the prepared indices. Chile's [builder](https://github.com/AyushGupta05/Earthquake/blob/fa20323025f8ff9c94b0fde744bf6b30f0d8f03f/tailrisk/chile_prep.py#L156-L158) sets S to missing. The other two archives already place P at zero. For INSTANCE use the public P and S sample columns at 100 Hz, matching bucket and row to the waveform lookup. Verify window length, P, magnitude and event grouping. For GEOFON reconstruct the historical native-rate selection, verify order using the stored record metadata and use the earliest available S or Sg strictly after the rounded P. Sg is a separate regional shear-phase pick. Do not interpolate times from distance.
3. For each deadline count valid S picks earlier than the exclusive end of the native sample slice, valid picks at or beyond the end, and the remaining records, also separately within high outcomes. The latter group includes missing or unusable S delays. Never infer a late arrival from a missing pick. An arrival at sample 500 of a 100 Hz trace starting at sample zero is outside all stored prefixes.
4. In addition to the complete cohort, summarize the fixed subset with a recorded S at or beyond the five-second boundary at every deadline. This avoids attributing changes in subset composition between windows to changes in the waveform. Also evaluate the subset with a valid S inside the current window. Publish aggregate scores only for subsets with at least ten high records across at least three high sequences. Retain counts when scores are unavailable. This is a reporting convention, not a power threshold.
5. Classify all comparisons on exact sums of the binary losses. Record minimum and maximum error changes after omission. Check that the complete cohort reproduces the public estimates, signs and deletion flags. The matched F and X inputs exclude the S pick and source location at inference. No refitting, hyperparameter choice, adjustment, selection of submodels or action on a record is permitted in this diagnostic.

The clock here starts at the supplied P pick, not earthquake origin or a live trigger. The S label is an archive annotation. An earlier unannotated phase, uncertain picks, prefiltering, censoring and different path lengths or depths remain possible. Conditioning on observed S can select on magnitude, distance and data quality. A difference between groups cannot isolate the physics of a particular feature. See [input exposure](wave-exposure.md).

## Input identities

The [original metadata manifest](../results/source_hashes.json) binds both additional CSVs. The INSTANCE lookup generated during [preparation](../experiments/prepare_instance.py) has SHA-256 b5fb0f6f5e01eeeccb19a410527f335ae3623d123e983a4c87bba8f5258ba72c for this historical copy. The [existing seal](../results/wave/seal_a.csv) and A release bind all forecasts and canonical outcomes. Additional metadata remain private.
