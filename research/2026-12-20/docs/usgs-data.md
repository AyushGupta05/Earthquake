# A held-out period with very few high calibration sequences

[Primary design published before collection](https://github.com/AyushGupta05/Earthquake/blob/3243c782a57bc851834bbbb7adaad733f1e68d91/research/2026-12-20/docs/protocol-138.md) · [Sampling and crops](protocol-139.md) · [Fitting](protocol-140.md) · [Expanded coverage](protocol-141.md) · [Uncapped version](protocol-142.md) · [Scoring definitions](protocol-143.md)

[Results on the primary and expanded samples](usgs-results.md)

## Why this is a hard test

The USGS [MLAAPDE archive](https://www.usgs.gov/publications/mlaapde-a-machine-learning-dataset-determining-global-earthquake-source-parameters) provides an opportunity to evaluate the learning procedure outside the five original catalogues and Japan. The initial regional sample had seven M6+ calibration traces. **All seven belonged to sequences also appearing later.** Removing earlier overlapping groups before fitting leaves no direct M6+ evidence on the calibration panel. It also leaves P58 and P137 mathematically identical. The main experiment measures what these estimators actually do with zero high examples. It cannot identify the incremental effect of the new floor. An additional [full regional run](https://github.com/AyushGupta05/Earthquake/blob/ccc7630480f9b68c603ae71e636b1059df78b650/research/2026-12-20/docs/protocol-142.md) was specified before any scores to see how much this changes with complete regional coverage.

The source is [Cole and Yeck's USGS release](https://doi.org/10.5066/P96FABIB) as prepared on the [SeisBench mirror](https://seisbench.gfz-potsdam.de/mirror/datasets/mlaapde/). This is a research subset. Neither the split nor the errors are an official benchmark. The monthly files mix magnitude types, instruments and distances. A P, Pg or Pn index comes from the released metadata. Some picks were automatic. Counts are not instrument-response corrected. Filtering each deadline separately avoids reading later samples in the resampler. This check cannot recover the pre-processing history of the archive or measure the delay of a real-time picker.

## Counts after exclusions

| Sample | Role | Records | Events | All sequences | M6+ recordings | M6+ events | M6+ sequences |
|---|---|---:|---:|---:|---:|---:|---:|
| Capped | Fit 2019–20 | 22,295 | 8,759 | 5,338 | 9 | 6 | 6 |
| Capped | Calibration Jan–Jun 2021 | 5,107 | 1,967 | 1,351 | 0 | 0 | 0 |
| Capped | Test Jul 2021–Apr 2022 | 10,240 | 4,382 | 2,191 | 17 | 10 | 8 |
| Extra late only | Same fitted rules | 40,515 | 7,518 | 3,180 | 84 | 17 | 12 |
| Expanded late | Same fitted rules | 50,728 | 8,090 | 3,387 | 101 | 19 | 14 |
| Uncapped | Fit 2019–20 | 90,113 | 15,180 | 8,160 | 14 | 6 | 6 |
| Uncapped | Calibration Jan–Jun 2021 | 21,206 | 3,331 | 1,981 | 3 | 2 | 2 |
| Uncapped | Test Jul 2021–Apr 2022 | 50,878 | 8,142 | 3,376 | 103 | 21 | 16 |

The secondary evaluation retained all eligible late records except overlapping groups. Enlarging the clustering connected 27 of the primary test observations to earlier groups and excluded 123 supplemental observations. This is why the expanded row count is lower than the sum of the first and extra test rows. It also explains why the late panels of two training designs differ. M7+ results in the primary and enlarged sets rest on one event. Outcomes from the same period are strongly dependent.

* The [original allocation](../results/mlaapde/sample.csv) and [full allocation](../results/mlaapde/uncapped/sample.csv) include separate M5+ and M7+ counts. There were no exact across-record matches on either raw resampled or individually centered prefixes in [the first grouping](../results/mlaapde/source.json). Individual HDF5-library reads of 15 capped and 9 extra records gave the same 3 × 200 samples as the independent range implementation. All stored window and metadata digests were checked again offline.
* The [earlier-origin check](../results/mlaapde/overlap.csv) and [complete version](../results/mlaapde/uncapped/overlap.csv) found no earthquake matching an earlier recovered origin within 10 s and 100 km. Date ranges separate the early and late California transfers and Japan. All concurrent earlier origins were inside the excluded geographic boxes. Unknown duplicates and systematic label differences are still possible.
* The capped and expanded evaluations share the same trained networks and corrections. The full regional run is an **additional** training exercise with the same time boundaries. It is not independent evidence from a different country or time.

## Reproduction

Use the environment and historical origin files in the [training guide](fresh.md), including the repaired regional origin table under the verified cache. The original model definitions, preprocessing module and training scale are required. Set up the archive's original study path for your checkout. With the published manifests, leave out the first-collection flag. To recheck local data, add `--offline` to any acquisition command.

```sh
study=../../tailrisk
python -m experiments.mla_windows
python -m experiments.mla_windows --remainder
python -m experiments.mla_data "$study"
python -m experiments.mla_fit "$study" --device mps
python -m experiments.mla_score "$study"

python -m experiments.mla_complete obtain
python -m experiments.mla_complete verify
python -m experiments.mla_complete build --study "$study"
python -m experiments.mla_fit "$study" --root .cache/mla_all --pins results/mlaapde/uncapped --device mps
python -m experiments.mla_score "$study" --uncapped
```

The source HDF5 files are large. Native retrieval requires the mirror to honor HTTP range requests. The stored hashes refer to the exact mirror versions and selected window arrays, not to the entire remote archive. A mismatch must be explained before measurement. The public files contain aggregate audits, training definitions and hashes. Keep original identifiers and samples in the local cache.
