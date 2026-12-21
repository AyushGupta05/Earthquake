# How to combine two forecasts when their disagreement varies

[Empirical design](protocol-79.md) · [Fit and decoder](../experiments/proximal.py) · [Price selection](../experiments/prox_risk.py) · [Audit](../experiments/prox_audit.py) · [Tests](../tests/test_proximal.py)

Suppose we have a relatively conservative estimate a and a more responsive estimate b of the same quantity. On one record these differ by 0.02, on another by 0.9. One option moves the same **fraction** from a to b in both cases. Another clips a single absolute **level** into each interval. Can a learned method include both choices, prevent amplification of input errors, adapt to disagreement, and avoid paying for many independently adjustable cutoffs?

This note develops one candidate. It gives a representation, a finite optimization rule and a bound on the statistical cost of choosing the cutoffs. The common mathematics is relevant beyond earthquake magnitude. Its priority needs verification.

## One example

Take ordered endpoints l and h, with gap \(d=h-l\). Use fractions 0, 1/2 and 1. Choose cuts 6 and 4, in that order. Return the largest of l, the midpoint capped at 6, and h capped at 4. For the interval [2,5] the result is 4. For [4,6] it is 5. For [5,9] it is 6. The rule changes the fraction it uses, while choosing from the stated interval. Applying the same rule to [5.5,7.5] still gives 6. That interval was obtained by moving both ends of [5,9] halfway to 6.

## Representation theorem

Work on a fixed finite domain \([A,B]^2\). Call a rule internal if it always lies between its two inputs. Use \(l=\min(a,b)\) and \(h=\max(a,b)\) on either of the two possible input orders. The **two orders may use different fitted functions**. Ties have a forced answer.

The following descriptions give the same class of rules.

1. Start with every fixed convex average of a and b and every clipped constant \(\min(h,\max(l,c))\). Take finite pointwise minima, maxima and uniform limits.
2. Take all internal, coordinatewise nondecreasing rules F that are 1-Lipschitz in the maximum norm and satisfy **radial consistency**. For \(x=F(a,b)\) and \(0\le r\le1\),
   \[
   F\big(x+r(a-x),x+r(b-x)\big)=x.
   \]
3. Within each orientation, any two intervals with outputs \(x_1<x_2\) have ordered fractions
   \[
      \lambda_1=(x_1-l_1)/d_1\ \ge\ (x_2-l_2)/d_2=\lambda_2.
   \]
   Require internality. Compare only positive gaps.
4. For each orientation take a nonincreasing cutoff function \(c:(0,1]\to[A,B]\) and set
   \[
   F(a,b)=\max\{l,\sup_{0<t\le1}\min(l+td,c(t))\}.
   \]
5. For each orientation take a finite convex 1-Lipschitz function \(\phi\) on the line, independent of gap. With midpoint \(m=(l+h)/2\) and radius \(r=d/2>0\), set
   \[
        F(a,b)=\arg\min_x\Big\{\tfrac12(x-m)^2+r\phi(x)\Big\}.
   \]
   Thus one potential governs an entire family of proximal operators. A larger disagreement changes the scale at which the same potential is applied.

### Proof

**1 implies 3.** Every fixed blend has constant fraction in a given orientation. A clipped constant has fraction 1 if the output is below the constant and 0 if it is above. For a pointwise maximum, choose the constituent achieving the higher of two unequal outputs at the second input. Its value at the first cannot exceed the first output. Applying its fraction property proves the result for the maximum. For a minimum take the constituent achieving the first output. Uniform limits preserve strict comparisons of two unequal outputs eventually.

**3 implies 4.** Use \(c(t)=\sup\{x:\lambda\ge t\}\) over positive gaps of that orientation, with empty supremum A. For an interval with output x, fractions up through its own \(\lambda\) have \(c(t)\ge x\). Larger t have \(c(t)\le x\) by property 3. This proves the formula including \(\lambda=0\).

**4 implies 1.** Let \(0=t_0<\cdots<t_K=1\). On each interval of fractions, use the midpoint cutoff \(c((t_{j-1}+t_j)/2)\) at its upper level \(t_j\). For any input, the predicate \(c(t)\ge l+td\) is an initial segment of fractions. Its endpoint is the output fraction in 4. Below that endpoint the cutoff is at least the output, and above it the cutoff is at most the output, using one-sided limits. Hence the discretized value differs by at most
\[
 \tfrac12 d\max_j(t_j-t_{j-1}).
\]
Indeed, every level whose midpoint is above the output fraction contributes at most x. All other levels are at most half a mesh width too far right. For the lower bound take the last level with midpoint strictly below the output fraction, or zero if there is none. Its endpoint is no farther than half a mesh width below the fraction. This also covers jumps and ties.

Each finite rule is made from fixed affine averages and clipped constants using maxima and minima. To separate the orientations, extend the first rule to all inputs as some expression U, and the second as V. Use
\[
 \min\{\max(a,\min(b,U)),\ \max(b,\min(a,V))\}.
\]
On \(a\le b\) the second term equals b and the first gives U. The reverse order gives V. The approximation is uniform since \(d\le B-A\).

**1 and 3 imply 2.** Monotonicity, internality and nonexpansion hold for every generator and are preserved under min, max and uniform limits. Shrink an interval to a positive fraction of its width about its current output x. If its new output were larger, its new fraction would be larger than the old one. Property 3 rules this out. The other inequality follows identically.

**2 implies 3.** Shrink the two intervals about their outputs to the same positive width w. The resulting second interval is the translate of the first by \(x_2-x_1-w(\lambda_2-\lambda_1)\). If \(\lambda_2>\lambda_1\) this shift is smaller than the output difference. A nonpositive shift contradicts monotonicity, and a positive one contradicts nonexpansion.

**3 is equivalent to 5.** For each output x and positive gap, the required subgradient at x is \(s=(m-x)/r=1-2\lambda\). The pairs \((x,s)\) are monotone by 3 with \(|s|\le1\). For example take \(g(z)=\sup\{s:x<z\}\), with default −1. It is nondecreasing and lies in [−1,1]. Integrating g from zero gives a finite convex 1-Lipschitz potential whose subgradient at each specified x contains every required s. Thus x uniquely minimizes the stated objective. Conversely monotonicity and the slope bound of a convex 1-Lipschitz potential imply 3 and internality via the first-order condition.

### Why this class

On a finite set of inputs, any compact rule class containing every fixed blend has the full interval between the estimates available at each point, if it is internal. The [class characterization](class-order.md) then forces it to contain all clipped constants and be closed under minima and maxima if it is to permit ordered risk minimizers under **every** law and increasing change of outcome price. The class above is therefore the smallest such class on this support. To see compactness, the rules are uniformly bounded, equicontinuous and closed, so their restrictions are compact. The same conclusion holds for the uniform closure on the whole domain when one imposes these closure and constant requirements there.

General stable combiners need not have this structure. For example take \(F(a,b)=l+\min\{d,1\}/2\) on [0,4]. It is monotone with nonnegative piecewise gradients summing to one and preserves ties. On [0,4] it gives .5. Halving the interval about .5 gives [.25,2.25] and the rule then returns .75. Stability alone permits the inconsistency.

## Exactly fitting a finite set of fractions

For each orientation set \(z_{ij}=l_i+t_jd_i\). For an observation i let \(L_i\) include its weight, absolute error and optionally a weighted absolute deviation from a supplied prior. Define
\[
 H_j(c)=\sum_i L_i(z_{i,j-1})-L_i\big(\operatorname{clip}(c,z_{i,j-1},z_{ij})\big)
\]
where the summation applies to the difference. For nonincreasing cuts \(c_j\), the saving over the all-low rule is \(\sum_j H_j(c_j)\). Each interval up to the selected output contributes in full, followed by at most one fractional interval, then zeros. This decomposition is valid with real-valued labels.

It suffices to use the union of all endpoints, labels, prior predictions and domain bounds as candidate cuts, clipping labels into each interval first. A feasible ordered vector in any cell of this grid is optimized at a vertex because the sum is linear within that cell. Vertices occur at those knots, including tied blocks. In increasing knot order the exact recursion is
\[
 V_j(c)=H_j(c)+\max_{c'\ge c}V_{j-1}(c'),\qquad V_0=0 .
\]
Build each H by summing slope changes and integrating once. Use a suffix maximum for each stage, then backtrack. With n rows and K positive fractions there are \(O(nK)\) knots. Total cost is \(O(nK\log(nK)+nK^2)\), with \(O(nK^2)\) storage for straightforward backtracking. Our [implementation](../experiments/proximal.py) checks the reconstructed real-valued objective and accounts for numerical ties. There is no gridding of the earthquake labels.

Taking the smallest or largest maximizing predecessor at every stage produces the extremal optimal vectors. The feasible class includes both constants and a selected prior fraction. With evenly spaced levels the approximation above gives at most \((1+\beta)\sum_i W_i d_i/(2K)\) excess empirical loss over the continuous class for the specified augmented objective. An inserted prior fraction can only refine this mesh. The default P79 averages the predictions from the two extremal solutions. Convexity protects the design objective. This average need not be radially consistent and should be distinguished from a single extremal solution.

A truth-in-advertising point matters here. The prior term uses a predicted target that varies across examples, and the relative tail price is estimated. The fitted P79 result is a **single point**. The universal price-order theorem for ordinary weighted absolute loss does not, by itself, order arbitrary fits with these additional penalties and estimated prices.
## Statistical cost of choosing any number of cuts

Here is a separate result about a **fixed bank** of pairs. All functions in the representation theorem and any mixtures of them are eligible. Consider a finite sample split into clusters g, with one independent symmetric random sign \(\epsilon_g\) for each cluster. Let \(w_i\ge0\) be fixed, let \(0\le p_i\le b_i^*\) be outcome prices and let \(f_0\) be a fixed comparator inside each interval. Set
\[
 Z_i(f)=w_i p_i\big(|f_i-Y_i|-|f_{0i}-Y_i|\big),\quad
 D_{g,s}=\sum_{i\in g\text{ of orientation }s}w_i b_i^*d_i,\quad
 D_g=D_{g,+}+D_{g,-}.
\]
The b with a star is a price cap, independent of the second input forecast. Write \(\|D_s\|_2\) for the Euclidean norm of the vector of cluster totals in orientation s. The following **unnormalized** empirical Rademacher bound holds for any fixed observations and cluster labels.
\[
 E_\epsilon\sup_f\sum_g\epsilon_g\sum_{i\in g} Z_i(f)
 \ \le\ \|D_+\|_2+\|D_-\|_2\ \le\sqrt{2}\|D\|_2 .
\]
There is no factor for mesh density, forecast range or network size. The complexity comes from how large the disagreements are, and whether one earthquake accounts for most of them.

### Proof

Take the sum of the two orientation suprema. Within each orientation independently draw one row from every nonzero cluster, in proportion to \(w_i b_i^*d_i\). After rescaling the selected row to total mass \(D_{g,s}\), the expected cluster contribution is the original one. Taking a supremum after drawing can only increase the expected supremum. For a selected row the normalized loss, considered as a function of the output fraction, has Lipschitz constant at most one. Subtracting a fixed signed term has zero effect in expectation. The scalar Rademacher contraction inequality for the one-sided supremum therefore bounds this by the same expression with the output fraction itself, weighted by \(D_{g,s}\). A convex hull of fractions does not increase the resulting linear supremum.

For one fitted function and one orientation the output fraction is
\[
       \int_0^1 {\bf1}\{l_i+td_i\le c(t)\}\,dt.
\]
Moving the supremum inside this integral relaxes the constraint that c be nonincreasing. At a fixed t, sort the sampled rows by \(l_i+td_i\). An allowed set is a prefix. Its signed mass is bounded by the maximum partial sum of independent signs times the fixed cluster masses, including the empty prefix. Ties only restrict the possible prefixes. For independent symmetric increments the probability that this maximum exceeds x is at most twice the probability that the final sum exceeds x. Indeed, at first passage the remaining independent sum is nonnegative with probability at least a half. Integrating for \(x>0\) bounds the expected maximum by the expected absolute final sum, hence by its root mean square \(\|D_s\|_2\). Integrate in t and add the orientations. This proof never requires independence of records **within** an earthquake.

The scale cannot in general be improved by a factor tending to zero. Put every label above its two forecasts and use prices equal to their caps. Each orientation allows an independent choice of always-low or always-high. The expected supremum is then at least half the sum of the expected absolute signed orientation totals. For example with n equal nonzero masses this grows proportionally to \(\sqrt n\). More generally the sharp lower Khintchine inequality gives at least \((\|D_+\|_2+\|D_-\|_2)/(2\sqrt2)\).

### What can be certified

Suppose now that the input pairs, cluster assignments, comparator, weights and price caps are fixed, and labels in different clusters are independent under the law of interest. Allow prices to depend on the labels within their own cluster through a fixed function. The conditional expected excess risk of **every** fitted function is simultaneously at most its observed excess plus
\[
  2(\|D_+\|_2+\|D_-\|_2)+\sqrt{2\log(1/\delta)}\,\|D\|_2
\]
with probability at least \(1-\delta\). Use a ghost sample and symmetrization for the expectation. Changing one cluster can change the supremum of the centered excess by at most \(2D_g\) since the comparator is internal. Bounded differences gives the final term. This is conditional on the bank, for the stated design, with unnormalized weights. Divide by a fixed total for an average. For a large-label test use an indicator price and its upper bound one. A negative upper bound on the **unnormalized** high-label excess implies an improvement in the ratio whenever the expected denominator is positive and shared. Choosing a data-dependent price requires a separate argument, for example simultaneous bounds on the two fixed components. A comparator outside the interval can require a larger bounded-differences term.

The historical in-panel fits share data with their endpoints. Even on the P67 independent retraining panel, the correction generating a and b uses its own calibration labels. None of the preceding display licenses directly interpreting a P79 training comparison as a confidence statement. The observed trial scores are descriptive. With a small number of distinct large events the bound can be vacuous even under the ideal assumptions.

## Relevant prior art

* [Resolvents and the resolvent identity](https://sites.science.oregonstate.edu/~show/docs/ch4.pdf) and [Minty parametrization](https://cmps-people.ok.ubc.ca/bauschke/Research/c11.pdf) underlie the potential interpretation. Learning monotone operators is established in [image recovery](https://arxiv.org/abs/2012.13247) and [proximal neural networks](https://pmc.ncbi.nlm.nih.gov/articles/PMC12930532/).
* [Weighted lattice polynomials](https://orbilu.uni.lu/bitstream/10993/7270/2/MomentsWeightedLatticePolynomialsLINZ06.pdf), [generalized median rules](https://link.springer.com/article/10.1007/s10107-023-02010-x) and [nonconvex isotonic optimization](https://proceedings.neurips.cc/paper_files/paper/2018/file/6ea9ab1baa0efb9e19094440c317e21b-Paper.pdf) are close precedents for the representation and the finite algorithm. Here the input list contains interpolated estimates. No strategyproofness claim is made.
* [Rademacher complexity and contraction](https://people.math.binghamton.edu/qiao/math605/book/rademacher-complexity.html) and maximal inequalities for symmetric sums are standard. The candidate contribution is the joint identification of the minimal forecast class, one shared potential per orientation across gap sizes, and a width-sensitive bound still valid with arbitrary dependence within fixed clusters. This is a proposed synthesis. The comparison with prior work cannot establish first discovery.
