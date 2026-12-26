# How to read the waveform comparisons

These checks apply to the [frozen study](wave-protocol.md) and its [five controlled experiments](wave-controls.md). They describe sensitivity to the mix of observed earthquake sequences with the fitted predictions held fixed. Reusing the historical catalogues, overlapping training folds, possible dependence across sequences and few independent large events all limit extrapolation.

## What is measured?

Each case pools the five outer test folds for one catalogue and one deadline. The same records enter each method. The primary error is mean absolute error across recordings. The tail includes records whose actual magnitude meets or exceeds the catalogue threshold, even when a prediction falls below it. The overall error includes the tail.

| Field | Meaning |
|---|---|
| `overall`, `tail` | Original recording frequencies, all labels and true high labels respectively |
| `event_overall`, `event_tail` | Average within each eligible event first, then give the events equal weight |
| `clean_overall`, `clean_tail` | Same recording-weighted errors restricted to rows passing the P67 quality screen |
| `miss`, `false_alarm` | High labels predicted below threshold and lower labels predicted at or above threshold |
| `delta`, `delta_tail` | Candidate MAE minus reference MAE. Smaller is better |
| `gain`, `log_gain` | One minus the candidate-to-reference tail MAE ratio, and the natural logarithm of its reciprocal. Larger is better |
| `passed`, `protected_2pct`, `material` | Overall change ≤ 0 plus, respectively, a strict tail improvement, a reduction of at least 2%, or at least 5% |
| `robust` | Both original signs hold on the full sample and after every single-sequence omission. This checks signs, without requiring a 2% or 5% margin again |

An event with mixed labels contributes only its eligible records to the event-equal tail. `mixed_events` counts events spanning the threshold. The effective count of high sequences is the reciprocal of the sum of squared recording shares among high sequences. This measures concentration. It does not establish independence. Threshold counts concern already detected earthquake records and cannot estimate the live alert rate.

## Dependence and uncertainty

For each pair, form signed differences of absolute losses for the same recording. Store their sums and the number of records in each sequence, separately for all rows and for the true tail. After omitting one sequence subtract its sum and count before dividing. A sequence without high labels leaves the tail unchanged. The `worst_delta` fields are the largest retained changes, while `max_influence` measures the largest absolute departure from the corresponding full change. A deletion leaving an empty endpoint precludes robustness.

For a catalogue use 2,000 draws and the seed from the [control protocol](wave-controls.md). Within fold $f$ containing $m_f$ distinct sequences, sample $m_f$ sequence indices uniformly with replacement from their sorted order using NumPy's default generator seeded by the pair $[\text{seed}, f]$. A sequence selected twice contributes all its rows twice. Pool the resulting numerators and denominators across folds before computing either MAE. The same draw index reuses the same sequence counts across methods, thinning levels and deadlines.

* The `_lo` and `_hi` columns report the empirical 2.5th and 97.5th percentiles with linear interpolation. Empty-tail draws are counted in `empty_draws` and omitted from tail and joint summaries. They still contribute to overall intervals.
* `boot_joint` is the fraction of nonempty-tail draws satisfying both signs. `boot_material` and `boot_protected_2pct` include the corresponding magnitude requirement. All three describe stability under this resampling scheme. They supply neither a test of a universal claim nor an estimate of the probability of success on new catalogues.
* Relative gain requires a positive reference loss. Log gain also requires a positive candidate loss. Undefined quantities remain missing. Counts of zero losses exclude empty-tail draws.
* Each scarcity row reports the first pairing effect minus the second on the same test recordings. The five ordered contrasts are half minus full, quarter minus half, quarter minus full, records minus full and quarter minus records. Positive `abs_gain_shift`, `gain_shift` and `log_gain_shift` mean a larger advantage for pairing in the first arm. Positive `overall_shift` means a less favorable overall change. Compute differences within each draw before taking percentiles. `nondecreasing` checks a nonnegative relative gain change and `growth_2pt` checks a change of at least 0.02. A missing ratio satisfies neither condition. Neither flag alone establishes the full scarcity criterion. The positive lower endpoint requirement applies to quarter minus full against both controls. The six cases satisfying it and the six satisfying the matched-record check may differ, within the same qualifying set. One nested training permutation cannot measure variation across training draws.

## Numerical and implementation checks

[Evaluation](../experiments/wave_inference.py) uses integer ratios of the saved binary64 values for tail totals, percentage boundaries and paired gain changes. If floating accumulation could change an overall or deletion sign, it recomputes the affected totals and every deletion in that comparison with integer arithmetic. The numerical guard only triggers a recomputation. It grants no tolerance on a decision.

For the bootstrap, every tail total is an integer on a shared binary scale. The program compares these integers at the 0%, 2% and 5% boundaries and subtracts paired ratios before rounding. It computes overall changes in binary64 first. For an ambiguous sign it restores the generator state for the corresponding batch and replays the same entire sequences with exact integer sums. Reported endpoints use binary64 values and linear interpolation.

[Independent verification](../experiments/wave_verify.py) starts with the raw prediction vectors, labels and fold membership. It signs the two operands of each absolute difference before summing them by exponent, splitting significands into two exact integer bins. It reconstructs exact totals per fold without using the evaluation code. It checks the MAE values, changes, signs, 2% and 5% decisions, threshold counts and scarcity contrasts. Input provenance and row identity remain the responsibility of the forecast reader. The verifier checks numerical agreement on the supplied rows. It does not authenticate files or prove that a fitted predictor is leakage-free.

The [paired tests](../tests/test_wave_inference.py) compare grouped calculations with direct sequence deletion and literal row replication for the bootstrap. They include cancellation and replay of near ties in later batches. The [independent tests](../tests/test_wave_verify.py) include exact rational sums, subnormals, near ties, the inclusive two-point boundary and deliberately changed results.
