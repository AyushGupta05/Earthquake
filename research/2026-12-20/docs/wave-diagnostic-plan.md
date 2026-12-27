# Additional interpretation checks

26 December, before looking at the new test MAEs. A review of the [training inventory](../results/wave/splits.csv) and [shuffle constraints](wave-overlap.md) motivated these descriptive checks. Membership and sample sizes were already known. The [five experiments](wave-controls.md), arms, seeds, cutoffs, scoring and stop conditions stay fixed. These checks cannot rescue a failed comparison.

## What changes during thinning?

For each training fold, report the mix in the encoder sample E, the separately sampled panel P and the combined readout. P oversamples the band within one magnitude below the threshold and the high band. Weighting restores the original stratum shares for the original draw when all strata have support. It need not do the same after thinning. The quarter and dispersed-record arms match the high and other counts separately within each role. Check the near-high count, normalized weight shares and remaining sequences as well. Count overlap of repeated P records across refits only as a sample-size diagnostic.

An exchange within a group-size class can assign a station to a different size above two. Compare each eligible row's original share of the auxiliary weight to its share after permutation. For a training part with $G$ events of sizes $n_g$, a record in group $g$ receives mass $1/(G n_g)$. Report half the sum of absolute changes in mass, and how many rows change mass. Normalize each fitted part separately. For the temporal network, this measures the auxiliary loss only. A permutation can also change which supervised records share an optimizer update.

## Which sequences vary under resampling?

Count sequences within each test fold, high sequences, high records, and the number of records that every bootstrap draw must retain because their fold contains one sequence. The full [deletion analysis](wave-inference.md) remains essential. Bootstrapping a single-sequence fold does not measure the uncertainty of replacing that sequence. No randomness in refitting the predictor is included.

## Does the auxiliary task generalize within E?

Use the training diagnostics that were specified with route A. At each deadline, evaluate residuals on the E part excluded from both encoder stages, using real groups with at least three distinct stations. Average first over stations per event and then over event appearances across parts and refits. An event can recur in more than one refit. These are dependent opportunities to test the auxiliary task, separate from the outer test.

For each arm compare within-event variance before and after subtracting the learned amplitude nuisance. Also compare the two fitted distance columns with that arm's own constant from its distance training part. Sum squared errors over both coordinates, and separately compare their signed difference. Report proportional reductions only for positive reference errors. The observed target uses physical peers and that arm's own corrected amplitudes. In the ordinary and shuffled arms, the training constant was fitted to a different target from that physical diagnostic. Do not rank methods by comparing their distance skill ratios.

A reduction of within-event scatter diagnoses the first-stage loss. It cannot establish source recovery, an improvement of either test MAE or an advantage of a distance target over a simpler peer mean.
