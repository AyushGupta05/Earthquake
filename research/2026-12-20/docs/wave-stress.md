# Interpreting a win under changes in the observed mix

26 December 2026, before the new errors were opened. This is a descriptive analysis of fixed forecasts using the earlier [prevalence decomposition](decision-diagnostics.md), [P247 sequence sensitivity](sequence-radius.md) and the known [support limitations](wave-exposure.md). It creates no forecasts, changes no criteria and cannot rescue any result. All data are historical.

## Fixed comparison list

For each available route, use the registered primary forecast in all 15 cases against each of the three historical references, expanded RMSE, the three matched heads and every representation comparator. Include D on X and the pre-existing A center ablation for A or the earlier A primary for B. Use the original test records, true threshold and original representation inputs. Show all comparisons in the aggregate files. Report the joint historical comparison and the comparison with the expanded MAE tree separately. No selection within these sets.

## What pays for the overall change?

Use candidate minus reference absolute error and write its sum over the lower and high recordings in sequence $g$ as $L_g,H_g$. Let $n_L,n_H$ be the pooled counts, both positive. The two group MAE changes are $\sum_g L_g/n_L$ and $\sum_g H_g/n_H$. Overall protection requires the first to be at most $-\sum_g H_g/n_L$. Count high sequences that benefit, tie and lose. Also report the average of the within-sequence high MAE differences with equal weight per high sequence, purely as a descriptive effect size.

On high records, absolute error equals $y-a+2(a-y)_+$ for prediction $a$ and observed label $y$. Decompose the change into minus the mean movement in predictions plus twice the change in mean overshoot. Count both directions of threshold crossings on each side of the target. Reducing the size of an underprediction can still leave the forecast below the threshold. These crossings concern already detected earthquake records only.

## A simultaneous change in sequence and high-record weights

Within each recorded sequence multiply all record weights by a common $w_g\in[1,R]$. Multiply high records by an additional $x>0$. Renormalize for each MAE. Use $R=1$ and the earlier P247 stress $R=5/4$. The factor $x$ rescales high odds **relative to the sequence-reweighted panel**. At $R=1$ it is the exact multiplier of the original high odds. No claim is made that a new target population realizes any such change.

For fixed $x$ the largest possible numerator of the overall MAE difference is
$$
 J_R(x)=\sum_g f_R(L_g+xH_g), \qquad f_R(z)=z+(R-1)z_+ .
$$
The largest possible high numerator, dropping the common positive $x$, is $S_R=\sum_g f_R(H_g)$. Each bound is sharp by taking weight $R$ on positive terms and one otherwise. Their maximizing weights need not coincide. Both inequalities must hold for **every** allowed set of weights, so the two separate worst numerators are necessary and sufficient.

If $S_R\ge0$, no positive $x$ can guarantee a strict high improvement. Otherwise $J_R$ decreases strictly. Indeed for $b>a$, subadditivity and positive homogeneity give $J_R(b)-J_R(a)\le (b-a)S_R$. Thus the set of positive $x$ with both signs for every allowed reweighting is $[x_*,\infty)\cap(0,\infty)$. If $J_R(0)\le0$, take $x_*=0$. Otherwise there is one positive zero. Each nonconstant term can change slope once, at $-L_g/H_g$ when that value is positive. Sort those points, advance the affine coefficients at tied crossings together, and solve the first segment containing the zero. At equality the overall sign passes. A set of references uses the maximum of their thresholds unless any high comparison fails. Evaluate $x=1$ directly.

Compute sequence sums exactly from the saved binary64 operands. Make all signs, crossings and roots with integer or rational arithmetic, rounding only for display. Compare the reconstructed original changes and signs with the released scores and verify net crossings against the released threshold counts. Suppress all per-sequence identities and scores. Only counts and aggregate effects are public.

A smaller threshold indicates greater tolerance for a fall in high odds under this restricted reweighting. None of these thresholds is a confidence bound. This calculation cannot model omitted events, changes in measurements, new labels inside a group, new station networks, or changes in the fitted predictor. The original decision always uses $R=x=1$ with the original controls and all its additional requirements.

## Reading and reproducing the diagnostics

Each row compares one primary forecast to one reference. The three `delta` fields use primary minus reference. The column `allowed_below` is the maximum below-threshold increase at the original recording mix. `high_movement` and `high_overshoot_change` are signed high-record means. The two fields prefixed `repaired` count former errors made correct, while `new` counts the reverse. The fields prefixed `seq` concern only sequences with high targets.

The `original` columns use $R=1$ and the `stress` columns use $R=1.25$. Each three-flag group checks high improvement, overall protection and both at $x=1$. Each odds floor is the corresponding minimum $x_*$ rounded to binary64 after the decisions. A blank means strict high improvement cannot be guaranteed at that $R$, even with arbitrarily large $x$. Zero means every positive $x$ works.

The [program](../experiments/wave_stress.py) requires the same pilot files and independently recorded digests as the [resampling check](wave-resample-check.md). It uses the same binary digit representation for per-sequence loss sums. The [tests](../tests/test_wave_stress.py) compare the slope calculation with exhaustive enumeration of weight combinations, including ties. Run these commands in the [replay environment](wave-reproduce.md) after checking the relevant releases. Omit the last command if route B was never run.

~~~sh
python -B -W error -m unittest discover -s tests -p test_wave_stress.py
python -B -W error -m experiments.wave_stress A --seal-a "$SEAL_A" --aggregate-a "$AGGREGATE_A"
python -B -W error -m experiments.wave_stress B --seal-a "$SEAL_A" --aggregate-a "$AGGREGATE_A" --seal-b "$SEAL_B" --aggregate-b "$AGGREGATE_B"
~~~
