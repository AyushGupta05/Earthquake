# What changes when rare sequences are removed?

**All 25 training folds keep exactly the same high and other recording counts per role between the quarter and dispersed-record arms. All 25 contain more high sequences in the dispersed arm when E and P are combined.** The comparison is useful, with caveats. It also changes support for peer training, the mix below the threshold, which observations receive weight and which records enter the inner fits.

These [diagnostics](wave-diagnostic-plan.md) were added before opening the prediction errors, after inspecting the [thinning design](wave-controls.md) and [pair support](wave-overlap.md). They have no role in advancement.

## Training exposure

The encoder sample E is uniformly drawn from its training pool. P is a separate, stratified sample for the readout. It contains up to 6,000 high and 6,000 near-high records in the original 24,000-record panel. Near-high means below the cutoff by at most one magnitude unit. Original inverse sampling weights are renormalized to average one in each retained P panel. Hence its base share of total readout weight is its share of the retained rows. The pilot comparisons use those base weights without an extra tilt.

| Catalogue | Below-threshold E removed at quarter | Below-threshold P removed | High sequences in E at quarter / dispersed | High sequences across E and P at quarter / dispersed | Largest change in weighted near-high share |
|---|---:|---:|---:|---:|---:|
| Northern Chile | 22.38% | 19.04% | 6 / 11 | 11 / 19 | 0.017 pp |
| GEOFON | 3.24% | 2.95% | 35 / 138 | 50 / 184 | 0.902 pp |
| INSTANCE | 29.48% | 1.90% | 9 / 30 | 14 / 41 | 0.250 pp |
| STEAD | 3.17% | 8.49% | 55 / 72 | 170 / 447 | 0.216 pp |
| Taiwan CWA | 60.89% | 69.92% | 78 / 305 | 105 / 408 | 3.871 pp |

Removal compares sums of appearances over five refits against the full sample. Sequences are counted once per fold, with repeats across folds. The final column reports the largest absolute gap between the two count-matched arms across the five folds, in percentage points. The [composition table](../results/wave/composition.csv) also shows that INSTANCE fold 3 moves from 42.28% of base weight in P at full to 70.74% at quarter. Even the combined high share after weighting can differ between the two count-matched arms, by up to 0.143 percentage points in Taiwan. [P reuse](../results/wave/reuse.csv) matters in INSTANCE, where 1,402 appearances of high records across the five full P panels cover 920 distinct recordings. The most frequent records appear three times.

The first three arms thin by sequence **within the sampled roles**. Dispersing the same counts intentionally breaks those groups. No member dropped from a training arm is reintroduced as an auxiliary teacher. The training draws overlap across refits and the other labels co-removed from a sequence can be informative. This is one sensitivity analysis. It cannot identify a causal effect per extra independent rare event.

## Weight changes in the permutation

Equal total weight per event need not give a particular station the same weight after shuffling. These [total variation distances](../results/wave/permutation_weights.csv) compare normalized masses on the **same recordings**. Each value is the unweighted average across inner parts and folds at full support. Each tree stage has 15 parts and the temporal loss has five.

| Catalogue | Amplitude stage | Distance stage | Temporal auxiliary loss |
|---|---:|---:|---:|
| Northern Chile | 1.32% | 5.42% | 1.34% |
| GEOFON | 36.10% | 37.88% | 37.30% |
| INSTANCE | 6.01% | 13.22% | 7.63% |
| STEAD | 0.46% | 4.45% | 0.49% |
| Taiwan CWA | 18.15% | 20.51% | 18.47% |

For example, in GEOFON the permutation preserves the station histogram and multiset of group sizes but redistributes substantial weight among stations. It also changes which supervised records share a temporal-network update. The comparison tests these complete learning procedures. Attributing any difference solely to physical correspondence would require stronger controls.

## What cannot vary in the bootstrap?

[Two INSTANCE folds](../results/wave/fixed.csv) each contain just one sequence. Fold 0 contributes 503,373 records, including 497 high. Fold 1 contributes 9,800 records, including 340 high. The [within-fold sequence bootstrap](wave-inference.md) therefore holds 44.27% of all INSTANCE recordings and 47.64% of its high recordings fixed in every draw. No other catalogue has such a fold. The deletion check exposes sensitivity to each of those two sequences separately. Neither procedure captures training-set uncertainty.

An additional deployment limitation comes from the underlying archive construction. The [earlier timing audit](../experiments/check_chile_timing.py) counted a [positive trigger lag](../results/chile_pick_latency.csv) requiring samples outside the one-second prefix for pick refinement in 91.43% of the rows and 83.50% of the high rows. [INSTANCE preparation](../experiments/prepare_instance.py) also uses archive-level station information when imputing missing gains. These are comparisons at fixed offsets from supplied picks on prepared recordings. They cannot establish live latency or performance at previously unseen stations.

**Cohort selection uses a longer window in two archives.** The [STEAD quality screen](../experiments/prepare_buckets.py) and its [use for Taiwan](../experiments/prepare_cwa.py) require finite waveform scale and a nonzero vertical channel somewhere in the five-second window. A shorter available prefix does not suffice to establish those inclusion conditions. For retained recordings the [prefix reader](../experiments/prefix_check.py) slices the raw array before the new calculations. The [input view](../experiments/wave_store.py) uses sensor and station context. The prepared five-second peak and live-channel mask are not new waveform features. This distinction matters even if all archived methods see the same selected rows.

## What matching neural training does and does not equalize

This note records implementation details from a source review before opening errors. The [controls](wave-controls.md) fix the comparisons. For [A](../experiments/wave_network.py), all three neural arms center the training log amplitude at the same physical event-weighted mean for each deadline. Ordinary minimizes a weighted squared difference between centered amplitude and $h$. True and shuffled minimize the squared deviation of that residual from its own group mean. The magnitude objective also updates $h$. This is jointly supervised learning. Ordinary retains eligibility, physical grouping for batch construction and weights. The shuffled model changes which records share a gradient update.

The target batch size is 512. Whole groups stay together, and a final remainder of 1 to 127 records joins the preceding update. This can also make batches larger than 512 when individual records are used. A fixed denominator equalizes per-record coefficients before clipping. The [forecast seal](../experiments/wave_seal.py) checks training-row identities, eight epochs and equality of the update counts within matched sets. This does not show identical gradient histories.

If B runs, compare two **slope parameterizations**. The slope starts at one for each, since $2\sigma(0)=1$ and $2\tanh(\operatorname{atanh}(1/2))=1$. The derivatives at these initial scores are respectively 0.5 and 1.5. Weight decay also acts on a nonzero initial scalar bias only in the signed arm. A difference cannot isolate the permission to predict negative slopes. Conditional monotonicity in amplitude applies to the positive direct readout holding other inputs fixed. The subsequent trees are unrestricted. The recorded slope summaries pool all roles.

The [A direct median](../experiments/wave_neural.py) uses a single model trained on E, and its frozen probe fits on P. Each B direct forecast averages the three median predictions of models trained on two parts of E. B's trees use out-of-part features on E and a three-model average on P and test. Estimates of the effect of a mechanism should come from matched comparisons within each route.

[Diagnostic code](../experiments/wave_diagnostics.py) · [Frozen training rows and hashes](../results/wave/splits.csv) · [Auxiliary tasks](wave-theory-peers.md)
