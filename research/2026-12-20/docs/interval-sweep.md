# A fast decision when labels can vary within a magnitude range

[Problem and finite benchmark](coarse.md) · [Binary reasoning](conditional-cuts.md) · [P205 design](protocol-205.md) · [Python](../experiments/interval_transfer.py) · [Native scan](../experiments/interval_scan.cpp)

The signal is everything a station can use at its deadline. Even at the same broad magnitude, different signals can convey different amounts of information about the exact magnitude. How can we loosen the assumption of one common distribution without paying for a general linear program?

The proposed algorithm uses two sorted lists of cost thresholds and a changing weighted quantile. It returns the optimal robust value, one deterministic action for each observed signal, and a function that accepts new signals. The guarantee concerns the finite optimization with specified probabilities. The function fitted for new stations has no such unconditional guarantee.

## What the uncertainty means

Consider one class interval [L,U] and one group of signals as in [P202](coarse.md). Let $a_i$ be the **deterministic** reference projected to this interval, $b_i>0$ its priced class mass and $c_i$ the ratio of priced mass below minus above to this mass. Give each conditional distribution the form

$$
F_i=(1-e_i)F_*+e_i H_i,\qquad 0\le e_i\le1 ,
$$

with arbitrary common $F_*$ and arbitrary private $H_i$ on the interval. Both may be atomic. At zero it suffices to use the sorted block means of P202. At one, project each reference onto its weighted median interval. In between, a correction of size d can cost $e_i b_i|d|$ just on the private part. This bound is attained by putting its label at $a_i$.

For a common e the **optimal value** is the same if we allow all conditional CDFs of pairwise sup distance at most e. Indeed at one cut their values lie in a common subinterval of [0, 1] of length e. The resulting sign vector has components $(1-e)v+e h_i$ with $v,h_i\in[-1,1]$. The sup-distance model need not have a common distributional component across cuts. However, for any fixed action the private worst choices in all the binary games agree with placing each private label at $a_i$. Only the common sign remains. Its coefficient as a function of the cut need not be monotone for an arbitrary fixed action. Thus the single-cut equivalence alone does **not** prove equality of the two worst-case objectives at every action.

**Precise claim.** The two sets have equal *optimal* values and share an optimal action. For a fixed arbitrary action we only claim the CDF class can be more adverse. The CDF class is larger, and is a lattice, so the independent-cut value is its optimum by P204. For the mixture class we construct nested optimal signs below. The inequality of sets then puts its optimum between the same bounds. For different $e_i$ the proposed result concerns the mixture class. We do not need to identify an equivalent CDF diameter.

## The sorted sweep

Let $A_i(z)=1[a_i\le z]$. At a cut z, maximize the binary gain against all allowed signs. Put $w_i=(1-e_i)b_i$. Below, sums over w omit signals with $e_i=1$. The two real breakpoints for row i are

$$
s_i=(c_i-e_i)/(1-e_i),\qquad r_i=(c_i+e_i)/(1-e_i).
$$

For any common sign $v\in[-1,1]$ the contribution after optimizing the private sign is $w_i(s_i-v)_+$ for $z<a_i$ and $w_i(v-r_i)_+$ otherwise. Private signs +1 below $a_i$ and −1 above work simultaneously for all v. For $e_i=1$ use $b_i(c_i-1)_+$ and $b_i(-1-c_i)_+$ directly. The remaining objective is convex piecewise linear in v. As z increases each row moves from a decreasing hinge to an increasing hinge. The largest minimizing v therefore decreases weakly with z. This gives a valid adversarial distribution. Consequently P204's lower bound from binary games and the upper bound from linked label laws agree for the mixture model too.

Define $S(v)=\{i:s_i>v\}$ and $R(v)=\{i:r_i<v\}$. First remove the parts of hinges that extend outside [−1, 1]. Integrating these constants over z gives

$$
C=\sum_i b_i\left[(c_i-1)_+(a_i-L)+(-1-c_i)_+(U-a_i)\right].
$$

For fixed z the remaining minimized hinges give the integral in v of the smaller of the two masses

$$
\sum_{i\in S(v),\,a_i>z} w_i,\qquad \sum_{i\in R(v),\,a_i\le z} w_i .
$$

The first decreases and the second increases in v. Choosing their crossing as the minimizing sign selects the smaller mass everywhere. Reverse the order of the two integrals. For fixed v the first mass also decreases in z while the second increases. Integrate their minimum in z by splitting at their crossing t. Hence the optimal value is

$$
V=C+\int_{-1}^1 G(v)\,dv,\qquad
G(v)=\min_{L\le t\le U}\left[
 \sum_{i\in S(v)}w_i(a_i-t)_+ +\sum_{i\in R(v)}w_i(t-a_i)_+\right].
$$

A minimizer t is a quantile of the active anchors with target mass equal to the total S weight. The terms are one-sided deviations, so if one set is empty we may choose an endpoint. If both are empty the implementation uses the midpoint. As v increases, rows leave S and enter R. The chosen t decreases weakly. A sum tree over the sorted anchors stores the mass and first moment of both sets. Each removal, insertion and crossing query takes $O(\log n)$, with at most two events per signal. The whole calculation uses $O(n\log n)$ time and $O(n)$ memory. Initial sorting includes the anchor order. The complexity counts real arithmetic.

### Recovering the fitted actions

For fixed b, the original value is a supremum of affine functions of c with slopes $b_i(a_i-x_i)$. Where it is differentiable these slopes identify the actions. Changing an interior breakpoint by h changes the area to first order by h times the jump from the value *after* the event to the value *before* it. Therefore for $|c_i|<1$ and $e_i<1$ an optimal action is

$$
x_i=a_i-\frac{1}{w_i}
\sum_{\text{interior events of i}}(G_{\rm before}-G_{\rm after}).
$$

Outside this range take the appropriate endpoint for $|c_i|\ge1$ and keep the anchor for private-only interior rows. A gradient must be realized by an optimizer, since optimizers exist on a compact box. At ties we take the order induced by perturbing the event locations, removing before inserting on the same row. To justify this for $s_i<r_i$, use the inverse relation $e_i=(r_i-s_i)/(2+r_i-s_i)$ and $c_i=(s_i+r_i)/(2+r_i-s_i)$. Move exact boundary events outside first, separate coincident interior events by row and take limits. With $s_i=r_i$ move the pair together by row, or split it by a smaller vanishing amount. For $|c_i|=1$ use the limit from outside. Continuity and compactness preserve optimality. Across adjacent label intervals use one cumulative sum for boundary ties. Computing the two signed ratios separately gave a contradictory pair of projections on a tied integer problem during development. The regression test retains it.

### A new record

For a fixed curve t the implementation projects a new anchor onto $[t(r), t(s)]$, taking $t(v)=U$ for $v\le-1$ and L for $v\ge1$. At a jump it uses the average of the one-sided limits. If a new row has vanishing mass, its two jumps in G divided by w approach $(a-t(s))_+$ and $-(t(r)-a)_+$ whenever the two relevant thresholds have unique optima, are interior and avoid existing events. This follows by taking the directional derivative of the minimum of the one-sided deviations. Subtracting their sum from a gives exactly the projection. With an empty set on one side, the endpoint convention gives the same derivative for that side. Nonunique interior quantiles can make the choice consequential. We do not identify the tie convention with all possible perturbations. New rows never enter the sum tree.

### Misspecification

If the actual joint table differs from the supplied one by total absolute mass D, changing only that table changes any fixed policy's weighted gains by at most D times the largest price times the length of the full reporting range. With fixed masses, changing an allowed label law by conditional Wasserstein distance $W_i$ changes the conditional gain by at most $2W_i$, since a difference of absolute losses is 2-Lipschitz. Conditional CDF error $\delta_i$ within class j gives the stronger bound $2\delta_i|\Pi_j(A_i)-\Pi_j(x_i)|$ by integrating only between the two projected actions. Multiply by the respective priced masses and sum. These are sensitivity statements. None supplies an observed bound on misspecification.

## Numerical evidence

* The [support checks](../results/interval_checks/support.csv) include 1,200 fits across six handling choices, 200 directly compared with a separate original-loss LP. The maximum discrepancy was below $7\cdot10^{-16}$. [Cut comparisons](../results/interval_checks/cuts.csv) included 40 checks against the CDF diameter formulation.
* The [out-of-sample check](../results/interval_checks/inductive.csv) compared 50 predictions to the fitted solutions after inserting a small positive mass. The largest absolute discrepancy was below $1.2\cdot10^{-9}$. The test used continuous random inputs. It is not a test of forecast accuracy.
* In [one local timing](../results/interval_checks/runtime.csv), 262,144 signals in one interval took .35 seconds to fit and .20 seconds to apply, medians of three runs. This excludes neural inference and searching different class prices. A training solution and application of its curve to the same inputs are not exactly the same estimator.

These results use the same hypothesis-driven development process as P203, including an initial test pass, a correction, separate optimization checks, a pre-freeze run and a repeat with recorded fingerprints.
