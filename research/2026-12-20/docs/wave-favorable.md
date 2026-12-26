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
