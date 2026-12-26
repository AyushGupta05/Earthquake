# Making the single-station rule attain its fitted value

[Motivation](coarse-transfer.md) · [Protocol](protocol-212.md) · [Implementation](../experiments/rank_physical.py) · [Checks](protocol-213.md)

The difference between a fitted optimal decision and the rule used on an individual signal can be large. On a unit label interval take two anchors $(1,.1)$, masses $(1,.1)$ and signed ratios $(.3,.1)$. Allow one arbitrary common label distribution. The optimal points are $(.91,1)$ and give a worst gain of .018. Applying the old midpoint convention on the very same signals gives $(.5,1)$ and **−.269**. This can explain a failure of a fitted lower bound to describe the policy issued at a station. The calculation concerns a model of the labels.

Here we obtain the exact robust optimum with an inductive rule. Its parameters can be stored once and used on any single station. With n training signals the time to construct it is $O(n\log n)$, the storage $O(n)$ and the time for one new signal $O(\log n)$. The additional time to compute the original forecast is excluded. We need a deterministic reference. The following solution permits coincident score breakpoints and point masses in the outcome.

## Construction

Write a for the projected reference and use the [P205](interval-sweep.md) conditional model with arbitrary shared distribution and private fractions $e_i$. Suppress the forced endpoint cases and private-only rows in the notation. At physical threshold z consider the cost

$$
D_z(v)=\sum_{a_i>z} w_i(s_i-v)_+ + \sum_{a_i\le z} w_i(v-r_i)_+ ,
\quad -1\le v\le1,
$$

where $w_i=(1-e_i)b_i$, $s_i=(c_i-e_i)/(1-e_i)$ and $r_i=(c_i+e_i)/(1-e_i)$. Here b is priced mass and c the signed ratio, as in P205. The question is how to implement the point recovery **without** a separate decision for each signal and threshold.

Choose a decreasing minimizing sign $v(z)$. On every open gap between consecutive reference values the objective is constant as a function of z. For a given minimizing v, let $g_-$ and $g_+$ be its left and right derivatives. Set

$$
\alpha(z)=\mathrm{clip}_{[0,1]}\left(\frac{-g_-}{g_+-g_-}\right),
$$

using one half for zero width. Below a new signal's reference move down in full where $v(z)<s$, and by $1-\alpha(z)$ on equality. Above the reference move up in full where $v(z)>r$, and by $\alpha(z)$ on equality. Deduct the integral of the downward fractions from the reference and add the integral of the upward ones.

**Why this works.** At each z the resulting derivative equals zero in the interior. At the left endpoint it is nonnegative and at the right endpoint nonpositive. The relaxed binary decision therefore attains the minimum against an independently chosen sign and is itself optimal against the displayed sign. Decreasing signs give a valid common distribution. Sorting each row's binary decisions toward the right, as in [P209](rank-game.md), converts the relaxed decisions into one actual point and can only improve its value against every admissible law. This proves the claim, including the adverse distribution. With $|c|\ge1$ always take the indicated endpoint and use a breakpoint strictly outside the box for that compulsory move. This amounts to continuing the active linear branch at a box edge. With $e=1$ and $|c|<1$ keep the reference.

## Computation

For every v let $t(v)$ be the P205 crossing of remaining donor and recipient masses, decreasing with v. For a fixed z, the sign separating $t(v)>z$ from $t(v)<z$ is a minimizing sign for $D_z$. This follows by evaluating the derivative away from breakpoints. For $t(v)>z$ the total active recipient mass with $a_i\le z$ is no larger than the active donor mass with $a_i>z$, making the derivative nonpositive. The opposite order gives the reverse inequality. If the selected crossing is exactly z and there is positive anchor weight there, evaluate instead on the open gap. An empty active set gives zero derivative. Consequently one lookup at the midpoint of each physical gap inverts the entire old staircase. This chooses a valid minimizer even where a whole range of sign values works.

On the physical grid a row contributes to either one-sided derivative on a contiguous index interval, found by binary searches for its score and reference. Accumulate starts and stops and take cumulative sums. This computes all the fractions simultaneously. For a new signal, the strict and equality sets of the sign staircase are intervals. Binary search finds their endpoints. The cumulative integral of $\alpha$ gives the tied length with two evaluations of a piecewise linear function. Multiplicity of a signal does not change the data structure used at test time.

Numerically, a native normalized threshold may differ from the original anchor by a few last bits. Treating them both as physical knots created a spurious interval of length $2.22\cdot10^{-16}$ and a large derivative in an initial check. We use only the original physical knots and evaluate at interior representatives. For adjacent machine numbers we check the integrated derivative violation. A separate scan computes the actual worst gain by checking all reference and decision knots.

## A direct sampling comparison

Consider one class on [0,1], fixed model parameters, iid signals and bounded masses $0<b\le1$, $|c|\le1$. The binary gain is bounded and the two choices at a threshold are upper and lower threshold tests on s and r. An immediate uniform convergence argument yields expected population regret $O(1/\sqrt n)$ for the fitted rule against the best measurable population rule under the specified model. Here regret is a difference of **worst gains**, with the worst common law chosen after the policy has been fitted.

For clarity, keep the relaxed decisions before point recovery. At a fixed physical z, the gain at any sign v is a sum of donor and recipient terms. Each term is a bounded multiplier of a one-dimensional threshold indicator, with an optional fractional tie. For the donor the multiplier is $1[a>z]\,b[c-e-(1-e)v]$, and for the recipient it is $1[a\le z]\,b[(1-e)v-c-e]$. The absolute values are at most two. The supremum of absolute empirical error over v occurs at an endpoint by convexity. Fractional ties give convex combinations of strict and weak tests. For each of the four resulting families, symmetrize with random signs and order the n weighted signals by score. The supremum is bounded by the maximum of partial sums, with conditional expected absolute maximum at most $2\sqrt{4n}$ by the martingale maximal inequality. Thus the mean uniform error divided by n is at most a constant times $n^{-1/2}$. This argument applies for each fixed z. Integration of the supremum over z bounds even choices of thresholds, signs and tie fractions made from the data. No complexity bound on the waveform is needed.

The empirical relaxed policy attains the empirical value against free sign choices. Its population worst gain loses at most the integrated uniform error. Conversely the fitted decreasing sign function is an admissible opponent in the population. Against it the rowwise maximum uses those same threshold tests. Its population expectation exceeds its empirical value by at most the same error. This bounds the unknown population optimum from above. Point recovery preserves the lower bound. The argument assumes a **fixed** signal map and mass model independent of this sample. It does not apply directly to the refitted P15 neural and tree pipeline. For different physical scales at each rank, even the one-threshold reduction can fail. [P211](protocol-211.md) studies that setting.

## Checks

Of [1,536 generated fits](../results/physical_checks/support.csv), 256 included the original-loss LP and all included the dense rank problem at every physical anchor. The maximum discrepancy was below $6\cdot10^{-15}$. Reordering the inputs changed the points by less than $4\cdot10^{-15}$ in this sample. Tied optima can be nonunique. At [262,144 signals](../results/physical_checks/timing.csv) median times across three runs were .97 seconds to fit including checks and .31 seconds to issue the full batch. The numerical suite was run before and after fingerprinting. Single-station comparisons on actual labels are planned in [P214](protocol-214.md) and [P215](protocol-215.md).
