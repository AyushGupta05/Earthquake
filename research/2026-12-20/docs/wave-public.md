# Checking the public waveform tables

The [checker](../experiments/wave_public.py) uses Python 3.10 or newer and its standard library. Run it from the research/2026-12-20 directory after the relevant route's complete tables have been published. It reads aggregate files only. It imports no training, scoring or decision modules.

```sh
python3 -B -S experiments/wave_public.py A
```

If route A triggered the fallback and the B tables are available, check both with one command.

```sh
python3 -B -S experiments/wave_public.py B
```

Use `--root` to supply a different path to the entire `results` directory. A successful run prints JSON with the reconstructed decisions, counts, digests and any unresolved rounding boundaries. Missing files, duplicate or incorrect comparison keys and inconsistent decisions cause a nonzero exit. The [synthetic tests](../tests/test_wave_public.py) work even before results exist.

```sh
python3 -B -S -m unittest discover -s tests -p test_wave_public.py
```

## What is checked

Each route requires 75 sealed catalogue, fold and deadline combinations and 15 complete evaluation cases. Counts below cover all five catalogues at 1, 3 and 5 seconds.

| Route | Primary | Scores | Paired comparisons | Scarcity contrasts | Files including seal |
|---|---|---:|---:|---:|---:|
| A | A_pair_D | 1,110 | 1,290 | 150 | 28 |
| B | B_positive_D | 615 | 855 | 0 | 23 |

The checker reconstructs the comparison list and applies the [protocol](wave-protocol.md) and [registered controls](wave-controls.md). It checks the fold and archive identities, denominators, 22 earlier methods, carried scores, MAE decompositions, alarm counts, ensemble bounds, deletion extrema, resampling support and consistency between percentile limits and joint frequencies. It recalculates the pairing, scarcity, coverage and advancement gates. Route B also requires the A decision to be `switch_to_B`.

The sign checks use paired changes. Two marginal MAEs can round to the same value even when the paired change is nonzero. For the 2% and 5% relative thresholds and the two percentage point growth threshold, the checker intersects rounding intervals for the relevant printed quantities. If both outcomes remain possible, it uses the published exact comparison flag and counts that reliance in `exact_flags_needed`. Resolving such a case independently requires the underlying forecasts or exact totals.

## Evidence and limits

The program binds 96 files frozen before scoring under `results` to its `FROZEN` digest. These are the fresh input inventory and five pilot splits, the 75 historical earthquake archive manifests, ten historical score and support tables, the earthquake fold diagnostics, and the waveform inputs, splits, pairing and launcher manifests. Preserve their original bytes, including line endings.

To verify against independently recorded SHA-256 digests, supply `--seal-a` and `--aggregate-a` and, for B, `--seal-b` and `--aggregate-b`. Each seal digest covers the raw bytes of the corresponding seal CSV. Each aggregate digest covers the compact, key-sorted JSON map from every filename in `output_files(route)` relative to `results/wave` to the lowercase SHA-256 of its bytes. Without external digests, a coordinated replacement of multiple tables may escape detection.

Passing the check establishes aggregate consistency. It cannot authenticate individual predictions, replay sequence draws, inspect training for leakage or provide independent evaluation on unseen data. The resampling rates describe variation on the reused panel conditional on the fitted models.
