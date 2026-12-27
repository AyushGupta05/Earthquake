# Checking the sequence calculations after release

The [second calculation](../experiments/wave_resample_check.py) covers all 86 paired comparisons and 10 scarcity contrasts per A case, or 57 comparisons per B case. It checks the [public tables](wave-public.md) against independently recorded forecast seal and aggregate SHA-256 digests **before reading private forecasts**. Use the historical pilot archives in the [replay environment](wave-reproduce.md). The reserved Chile evaluation remains closed.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -W error -m experiments.wave_resample_check A \
  --seal-a "$SEAL_A" --aggregate-a "$AGGREGATE_A"
~~~

For a released fallback, substitute `B` and also supply `--seal-b "$SEAL_B" --aggregate-b "$AGGREGATE_B"`. B validates the A switch and both releases, then resamples B comparisons. Optional `--tags` restricts private replay to named catalogues. The full public release is still required.

## What is checked

The original readers authenticate the raw labels, group identities and prediction panels. The second implementation sorts recording indices by fold and sequence, rejects split sequences and rebuilds both original and high-label totals. It uses the [registered seeds and draws](wave-inference.md), generating independent streams per fold in sorted sequence order. Each sampled sequence contributes its complete set of records. Empty tails remain in the overall analysis. Each omission removes one sequence from the pooled sample, including omissions that leave the high subset unchanged.

The calculation splits each binary64 label and prediction into signed digits in base $2^b$ before subtraction. Let $M$ sum, over folds, the number of sequences in the fold times the largest sequence size in that fold. Every draw has at most $M$ records. Choose $b=52-\operatorname{bitlength}(M)$. For each digit, the sum of absolute contributions is below $M2^{b+1}<2^{53}$, so the integer products and partial sums fit exactly in binary64. The checker reassembles each method’s separate losses as arbitrary-precision integers before comparing them. This avoids subtracting rounded MAEs and uses the same calculation for every pair.

Counts, decision flags and bootstrap rates must agree exactly. Percentiles use linear interpolation of sorted draws. The positive lower endpoint condition for scarcity also gets an exact rational check, with ambiguous signs treated as errors. Numerical comparisons of reported effect sizes, omission extrema, influence and interval endpoints allow absolute or relative error up to $2\times10^{-11}$. The primary implementation’s internal flags for switching summation algorithms have no role in this calculation.

On success, standard output contains one CSV row per case. `omissions` counts sequence and comparison combinations. `interval_checks` counts pairs of endpoints. `rate_checks` counts the three joint proportions per comparison included in `exact_checks`. The three error columns are maximum absolute discrepancies. A mismatch stops the run. The checker writes no study files. This verifies the arithmetic of fixed forecasts, with the same limitations from dependent sequences, overlapping fits and prior archive reuse.

The [synthetic tests](../tests/test_wave_resample_check.py) use mock release readers, direct replication with rational arithmetic, complete synthetic panels, boundary cases and corrupted tables.

~~~sh
python -B -W error -m unittest discover -s tests -p 'test_wave_resample_check.py'
~~~
