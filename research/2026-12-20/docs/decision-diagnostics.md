# Explaining a measured pass or miss

23 December 2026. **Post hoc diagnostics.** The four chronological tasks and several earthquake comparisons were already known before this analysis. Use the original sealed point forecasts and fixed primary pairs. No fitted models, metrics for selection, thresholds or verdicts change.

## What the decomposition measures

Let $p$ be the fraction of targets at or above the prespecified cutoff. Let $d_H,d_L$ be candidate minus reference MAE within the high and remaining groups. Then
$$
  d_{\rm all}=p d_H+(1-p)d_L.
$$
The largest allowable change in the remaining group is $-p d_H/(1-p)$. In a cell with $d_H<0<d_L$, the high fraction would have to reach $d_L/(d_L-d_H)$ to break even if both conditional errors were held fixed. This is a sensitivity calculation, with no assumption that a real change in prevalence would preserve those errors. If the high error is nondecreasing, changing its weight cannot turn it into a strict decrease.

Report the number of observations and distinct groups represented exactly at the cutoff. The group identifiers need not describe statistically independent samples. Also show the mean paired change among targets strictly above it, the contribution of the exact cutoff to the inclusive high mean and whether the descriptive sign changes on removing equal labels from the high average alone. The all-record term continues to use every observation. A positive sample count at the threshold makes a continuous-label margin bound inapplicable to the raw empirical distribution. It does not identify the latent law. The original inclusive comparison is unchanged.

## Checks and use of the score

Recalculate both primary deltas with compensated sums. Check each sign individually even when one sign cannot affect the final decision. Recompute the original MAEs and subgroup deltas from the stored predictions. For P274 show the calibration weight on the distribution outputs, the number of changed forecasts against the point-only and CRPS decisions, and each risk choice by fold. A nonzero distribution weight need not change any given record. The choice shares describe calendar tasks or training folds, while the errors summarize records.

## Earthquake splits

The [fold check](../experiments/decision_folds.py) repeats the eight primary paired differences on all recordings, on the unflagged P67 subset and individually in each original test assignment. The original folds and duplicate flags are used unchanged. The same filter had already been applied to the fitting and calibration roles. A fold with no high targets is inconclusive. Counts of fold wins do not constitute independent significance tests since training roles overlap.

Generate one set of tables for each complete stage after running the primary validation. The larger study contains only GEOFON and Chile. A row in these diagnostics never constitutes an additional test dataset.

~~~sh
python -m experiments.decision_diagnostics time shuffle
python -m experiments.decision_diagnostics earthquake scale
python -m experiments.decision_folds earthquake
python -m experiments.decision_folds scale
~~~
