# Could the observed sequence mix explain the failed pairing test?

**Post-evaluation failure analysis for A.** Written after the A decision and inspection of the published marginal resampling fractions, before calculating the new reweighting thresholds. The decision to close pairing is final. No model, feature, head, split, pass criterion or evaluation sample changes.

## Fixed question

For each of the four paired readouts in [experiment 4](wave-controls.md) and all 15 historical cases, how large a change in the mix of observed sequences would be needed to make the paired forecast look successful? Use the same unmodified predictions against **both** corresponding ordinary and shuffled controls. Require at least 2% lower high MAE relative to each and overall MAE no greater than each. Require the same sequence weights for both controls and both errors. Also compute a best case that ignores the overall constraint. Use the original [stress ratio](wave-stress.md) of 1.25 for comparison.

This is an optimistic calculation. Each case may choose its own most favorable weights after seeing every outcome. The weights may also be chosen separately by readout. No result on such weights is a pass. The analysis ignores additional requirements on training shuffles, sequence omissions, historical references and catalogue coverage. It leaves out new sequences, model retraining and changes within an observed sequence.

For the original fixed sequence resamples, bound the number of draws passing both comparisons from the [published marginal counts](wave-inference.md) alone. The intersection of two sets has size at most the smaller set size. Count empty high draws separately. These bounds require no assumption of independence between controls, catalogues or deadlines.

## A common set of weights

For each sequence $g$, form a column $v_g$ of four integer-valued differences using the exact losses in common binary units. The first two coordinates are $50 A_H - 49 C_H$ for each control $C$, where $A_H,C_H$ are high-only sums of absolute errors for that sequence. The last two are $A-C$ for the full sequence. The same ratios apply to recording-weighted MAEs because each denominator is shared between methods. Both high reference losses must be positive. All inequalities are non-strict because 2% is inclusive.

Write $S=\sum_g v_g$. After a common rescaling, positive weights with largest-to-smallest ratio at most $R$ may be written as $1+(R-1)z_g$ with $0\le z_g\le1$. The smallest feasible $R$ is 1 if $S\le0$ coordinatewise. Otherwise it is $1+1/h$, where

$$
h=\max\{t\ge0: t S+\sum_g z_g v_g\le 0,\quad 0\le z_g\le1\}.
$$

A zero optimum excludes every finite positive ratio. The same calculation on just the first two coordinates gives a lower bound for the full problem. Lowering the cost of one inequality can raise the cost of another, so optimizing the weights separately for each error would be too permissive.

A feasible primal solution supplies an upper bound on the required ratio. For a matching lower bound use any nonnegative vector $\lambda$ with $\lambda^\top S\ge1$. Every feasible $t$ satisfies

$$
t\le t\lambda^\top S\le -\sum_g z_g\lambda^\top v_g
\le\sum_g[-\lambda^\top v_g]_+.
$$

The last expression is the value of the best binary pattern for that direction. A small linear program can add such patterns as needed, since their convex hull is the unit box. Require equality of primal and dual bounds in exact arithmetic before rounding a finite ratio. Verify on small problems by enumerating binary patterns. Report only ratios, aggregate counts and verification status. No particular sequence, forecast or weight is for release.

## Result on the released A forecasts

**A modest change in the mix cannot explain the failure of the primary pairing test.** Even choosing the best weights separately in every case, paired D has zero possible passes with a ratio of 1.25. Only eight cases admit a solution below 103.153389, the ninth-smallest requirement. Four have no finite solution. For D the displayed thresholds are unchanged when the overall constraint is dropped. The limiting problem is attaining both high-magnitude reductions.

The first four columns after time show the least possible weight ratio. Infinity means that no strictly positive weights work. The final column gives an **upper bound** on the count of original resamples meeting the two comparisons together, in the same readout order. Each Chile comparison has 1,999 draws with a nonempty high group. All other comparisons have 2,000. A nonzero upper bound need not be attained.

| Catalogue | s | D | MAE | Direct | Probe | Draw upper bounds, D / MAE / direct / probe |
|---|---:|---:|---:|---:|---:|---:|
| N. Chile | 1 | 138.63 | 605.30 | 3.111 | 10.816 | 0 / 0 / 19 / 43 |
| N. Chile | 3 | 103.15 | 32.098 | 2.300 | 6.406 | 0 / 0 / 16 / 49 |
| N. Chile | 5 | ∞ | 221.34 | 2.674 | 1.484 | 0 / 0 / 19 / 560 |
| GEOFON | 1 | 6.699 | 3.804 | 3.865 | 7.790 | 0 / 0 / 0 / 0 |
| GEOFON | 3 | 12.849 | 7.346 | 8.361 | 2.345 | 0 / 0 / 0 / 0 |
| GEOFON | 5 | 7.171 | 4.468 | 7.856 | 10.895 | 0 / 0 / 0 / 0 |
| INSTANCE | 1 | ∞ | 67.123 | 4.785 | 17.287 | 0 / 0 / 0 / 0 |
| INSTANCE | 3 | ∞ | 3.913 | 9.906 | 6.197 | 0 / 0 / 0 / 0 |
| INSTANCE | 5 | 10.317 | 15.006 | 5.877 | 3.063 | 0 / 0 / 0 / 0 |
| STEAD | 1 | 4.135 | 2.774 | 5.633 | 1.633 | 0 / 0 / 0 / 3 |
| STEAD | 3 | 1.905 | 1.619 | 5.290 | 2.680 | 0 / 3 / 0 / 0 |
| STEAD | 5 | 1.439 | 1.127 | 4.461 | 1.598 | 26 / 382 / 0 / 5 |
| Taiwan | 1 | ∞ | 1012.49 | 15.475 | 540.10 | 0 / 0 / 0 / 0 |
| Taiwan | 3 | 88.105 | 31.301 | 4.263 | 111.63 | 0 / 0 / 0 / 0 |
| Taiwan | 5 | 131.18 | 73.370 | 3.948 | 23.729 | 0 / 0 / 0 / 0 |

* With weights in the range 1 to 1.25 the only feasible case in 60 is STEAD at 5 seconds using the single MAE readout. Its original weights failed. These 60 comparisons involve overlapping samples and models.
* In 49 of 60 comparisons at least one control has zero recorded resamples passing the protected 2% criterion. For D the sole potentially nonempty overlap is STEAD at 5 seconds, at most 26 of 2,000. No alignment of these recorded draws could produce nine qualifying cases for any one readout. Resampling may omit sequences altogether, which is outside the positive-weights calculation.
* This result concerns the **two comparison margins** for the fitted forecasts. A different cohort or another training sample can give different results. Neither the optimum nor the sample fractions give a population probability. Our [earlier adverse stress](wave-stress.md) asks if a win holds for every weighting. This analysis instead asks whether a failure could turn into a win for any weighting.

## Checks and reproduction

The [first calculation](../experiments/wave_favorable.py) uses exact binary loss sums, rational pivots, a feasible convex combination of binary patterns and a matching bound from the full box. The [second calculation](../experiments/wave_favorable_check.py) independently converts each high label and forecast to an integer in units of $2^{-1074}$. For two inequalities the ratio of the sum of positive projected contributions to the absolute sum of negative ones is a lower bound, with a positive numerator and zero denominator giving impossibility. Its maximum, floored at one, is exact by the preceding primal and dual argument. Checking the coordinate directions and the rays orthogonal to the observed columns suffices. Between successive rays both sums are linear, so their ratio stays between its endpoint values when the denominator is positive. A common zero contributes neither sum and can be omitted.

All 60 high optima matched after rounding to binary64, including the four impossible cases. Overall protection increased the required ratio in seven comparisons, all direct medians. For these seven, a separate floating-point optimization in the original weights agreed within $9\times10^{-9}$ in absolute value. The [test cases](../tests/test_wave_favorable.py) include exhaustive enumeration on small examples and a ratio that would round to 1.25 on the wrong side of the boundary. The [second tests](../tests/test_wave_favorable_check.py) use separate integer, ray and linear programming examples.

[Aggregate results](../results/wave/favorable.csv) · [A score table](wave-a.md) · [Reproduction environment](wave-reproduce.md)

The following checks use the historical pilot archives and the A digests from the verified release. Sequence contributions, primal weights and per-sequence forecasts stay local, so aggregate-only readers can verify counts and rankings but cannot reconstruct the optima. Neither command uses B or the separate Chile partition.

~~~sh
python -B -W error -m unittest discover -s tests -p 'test_wave_favorable*.py'
python -B -W error -m experiments.wave_favorable --seal-a "$SEAL_A" --aggregate-a "$AGGREGATE_A" | cmp - results/wave/favorable.csv
python -B -W error -m experiments.wave_favorable_check --seal-a "$SEAL_A" --aggregate-a "$AGGREGATE_A"
~~~
