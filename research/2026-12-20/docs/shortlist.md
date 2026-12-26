# Two candidates for the final comparison

[Scope](decision-window.md) · [Untouched time splits](shift-data.md) · [Closest alternatives](related-work.md)

The project has already explored many more variants than there are independent high-magnitude sequences in some catalogues. The goal here is to evaluate two different existing ideas, even if both fail. The archive is for diagnosis. It is inappropriate to select whichever row happens to work in each cell.

## A. P248, constrained correction of a point forecast

Use the [original P248 rule](protocol-248.md) including its quarter-step anchor. Learn a proposal from a calibrated distribution, then limit movement from the anchor using the distribution of absolute errors and separate constraints on the lower and higher classes. The calibration requirements are relative to the anchor. The deployment comparisons are relative to other forecasts. This difference matters.

This was the strongest candidate with a preexisting non-seismic implementation and substantial tests on larger networks. It passed 15/15 against both the three-network mixture and the pool of 15 in the smaller and historical panels. Against all three tree controls it passed only five smaller cells. On the full Chile fits it missed the one-second pool comparison by .000022 overall. Keep that failure, even if replay or a different arithmetic convention changes the result.

The [rounded quarter step](grid-transfer.md) is the essential ablation. It passed one more of the earlier 106 tabular directions against both forest references. A projection that offers nothing over its initialization does not justify the extra optimization. Include the unprojected proposal and ordinary corrected median as diagnostics.

## B. P274, distribution training with the distance to the cutoff

Use the [existing primary loss and choice rule](protocol-274.md), with the absolute distance response, the original coefficient, all existing point controls and the same half-gain selector. It is the candidate with the most specific [theoretical question](distance-score.md). At selection time four pilot catalogues had finished scoring. On those twelve cells P274 passed twelve against each neural reference and nine against all five controls. It improved both metrics directly against plain CRPS in only three. The Taiwan score comparison had not been completed. This is a test of an existing theory-driven approach amid contrary evidence.

The decisive ablations use the identical network and selection, with pure CRPS, the high-indicator Brier penalty, and the signed response that fails a worst-case consistency test. Also compare with the point-only selector. No substitution of the best loss in each dataset. Record use of the new menu. A forecaster that defaults to an existing point does not demonstrate the value of the added score.

## Exclusions and interpretation

* The [one-coefficient rule](step-run.md) improves both metrics across earlier neural comparisons, but its nominal-label fit does much the same and it misses the full Chile pool at all three deadlines. It shares its endpoints with P248.
* The [weighted-mean inverse](mean-profile.md) and its repair passed fewer strong-control comparisons than the straightforward integrated probability estimator. Its decoding theory alone is insufficient grounds for selection.
* The [point regressions](mean-stack.md) are useful controls. A fixed weight can overturn the mean-error requirement badly on GEOFON or Taiwan. Reassigning the weight after inspection would be a new method.
* The [causal decoder](decoder-results.md) has no decisive advantage that warrants another architecture search. This study keeps the same single-station information. A multi-station comparison would require redoing the reference forecasts and observation clock.

The two selected methods have different training objectives, supervision and computational costs. Neither is assumed to improve a reference in deployment. An empirical gain over a weak base learner, a theoretical statement about an ideal loss minimizer and an independently reliable improvement over a strong alternative require separate evidence.
