# First fixed test of the one-sided correction

Recorded locally at 2026-12-20 10:52 UTC. This is a dated internal specification. It has no independent time stamp or public registration. Historical aggregate results for all five catalogues were known. The choice below used new per-record predictions from northern Chile and GEOFON. The remaining three waveform reconstructions were incomplete when this file was written.

## Question

For single-station post-P magnitude prediction at 1, 3 and 5 seconds, can a correction reduce the mean absolute error on genuinely large earthquakes without increasing mean absolute error over the whole catalogue? The reference is the median of the three-seed mixture of saved free Gaussian mixtures (mix_nll) in the original five sequence folds. Each record counts equally in both endpoints. Tail cutoffs are M5 in INSTANCE, STEAD and CWA, M6 in Chile and M7 in GEOFON.

## Fixed method P1

Use the existing three-seed probability mixture for each of five heads. The order is mix, mixgr, eqgr, mixdgr and eqdgr. Pool their probability vectors with equal weights. Use the historical 101 bins of width 0.1 centred on −0.5 through 9.5. All heads use only the current station, its available metadata and the stated prefix at inference. Historical distance supervision is allowed during training. Exclude all true distances at inference. Use the same fold and the exact preprocessing of the reference.

Let r denote the reference, T the cutoff, F the pooled CDF with uniform density inside each bin. For r below T the candidate interval is [r,T], otherwise it is {r}. Define U(t) = min(1, F(t) + 0.06) and G(a) = integral from r to a of (2 U(t) − 1) dt. Let c be the projected 44th percentile of F. Use q = 1 − F(T − 0.05) to include the centre bin T. Let p be the high-label frequency among all records outside the current fold, with Jeffreys smoothing (count + 0.5)/(n + 1). Use s = q/(q + p). Take the largest a in [c, max(r,T)] satisfying G(a) ≤ (1 − s) G(c). If there is no evidence of a strict gain, retain the smallest minimizer. Solve by 23 bisections. If a and r are on different sides of the original 3.95 alert boundary, keep r. The fixed output is the column called preserve_0.06 in the two pilot files. The choice of 0.06 is empirical. It is not a confidence level.

This implies pointwise tail dominance in absolute loss on every label ≥ T, including if the distribution models are wrong. It leaves the alert's true and false positive counts identical. Overall improvement is a hypothesis. Its conditional mathematical bound assumes the true CDF is below U on the correction interval. That assumption is unverified and must be checked against observed errors. None of these are operational safety guarantees.

## Tests

* Primary success requires tail MAE strictly lower and all-record MAE no higher **in every one of the 15 cells**, using unrounded paired predictions. Even +0.00001 fails. List the 9 newly evaluated cells separately. No dataset-specific tuning. Include failures and the number of changed tail sequences. Record how much the best previous alternatives already improve on the reference.
* Report average error over the largest ceil(0.05 n) absolute errors, event-weighted tail MAE, alert changes, clusters, leave-one-tail-sequence-out robustness and paired sequence jackknife intervals. Keep point success separate from statistical evidence. Fold overlap and hyperparameter selection make these intervals descriptive. Check whether the bounds survive multiplicity correction. Also show the original +0.002 criterion separately. A population claim requires independent data.
* Controls include the direct pool, positive part of the pool median with and without damping, a posterior tilt, the projected cost minimum, a rule spending the full local margin, individual heads including the distance-supervised control and the best previous structured approach. Distinguish additional model cost from the decision rule. Run an equal prediction budget control. Report unguarded alert changes separately.
* Do not tune the fixed method on INSTANCE, STEAD or CWA. Label subsequent variations as exploratory, retain this file and all comparisons. Use additional prospective data to assess any successor. A new catalogue, different instrument or label scale and an independent task would be important publication checks.
