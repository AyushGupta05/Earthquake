# The greatest correction under every increasing change of scale

[Motivation and plan](protocol-100.md) · [Finite intervals](scale.md) · [C++ solver](../experiments/continuum.cpp) · [Python inference](../experiments/continuum.py) · [Small rational comparator](../experiments/continuum_oracle.py)

Two systems issue estimates r and u. We may raise r toward u by at most D. Which corrections can one justify if the scale used to measure error is unknown? Here even the spacing, number and location of changes to the scale are unrestricted.

There are two main results. First, a stability condition on a prediction turns out to describe the **largest possible family** of rules with a universal greatest-feasible-answer property, subject to containing the fixed averages. This remains true even if competing families contain nonmonotone rules. Second, fitting the answer requires a sweep with at most one downward adjustment per active example. This statement concerns optimality on a calibration law. The calculation can leave almost no room for changes.

## 1. A crossing fraction forced by stability

Use the whole strip \(S=\{(r,u)\in\mathbb R^2:0\le u-r\le D\}\), with \(D>0\). Fix \(1\le K<\infty\) and put \(s=(1-1/K)/D\). A rule F is **internal** if \(r\le F(r,u)\le u\). It is **radially consistent** if, for \(x=F(r,u)\) and \(0\le a\le1\),
\[
                  F(x+a(r-x),x+a(u-x))=x .
\]
In words, pulling both forecasts the same fraction of the way toward the answer leaves the answer unchanged.

**Representation.** For internal rules on S, radial consistency and K-Lipschitz continuity in the maximum norm are equivalent to
\[
 F(r,u)\ge z\quad\Longleftrightarrow\quad r+(u-r)c(z)\ge z,\qquad
 0\le c\le1,\quad c(z')-c(z)\le s(z'-z)\ \ (z'>z),                 \tag{1}
\]
where c is left continuous. No monotonicity assumption is needed. Every such F is nondecreasing in both endpoints.

**Proof.** Fix a width d. The function \(f_d(r)=F(r,r+d)\) must be nondecreasing. Otherwise take two ordered baselines with reversed answers. As both pairs shrink at the same rate toward their answers, the differences between their baselines change sign. At some point the baselines coincide and the widths are equal. Radial consistency would give distinct values at the same pair.

Continuity, monotonicity and internality give a finite leftmost baseline \(h_d(z)\) attaining z. For width D set \(c(z)=(z-h_D(z))/D\). Shrink the pair at \(h_D(z)\) about z in proportion \(d/D\). The baseline \(z-dc(z)\) therefore attains z. This is the *leftmost* such baseline. Indeed \(h_D(t)\uparrow h_D(z)\) as \(t\uparrow z\), since any smaller baseline has a value strictly below z. The same shrinking construction at each t gives an answer below z converging to z at baselines converging to \(z-dc(z)\). Thus \(h_d(z)=z-dc(z)\). Lipschitz continuity along width D implies \(h_D(z')-h_D(z)\ge(z'-z)/K\), giving (1).

Conversely, the [strip argument](scale.md#1-which-thresholds-can-a-prediction-cross) gives a unique internal, coordinatewise nondecreasing K-Lipschitz rule. For the contracted pair the right side of (1) is equivalent to \((1-a)x+a(r+dc(z))\ge z\). Both terms in the convex combination are at least z for \(z\le x\), and both are smaller than z otherwise. This proves consistency. ∎

For K equal to one, these are nonincreasing profiles. They relate to the [single-potential description](interval-rule.md) and to sunny retractions. For K greater than one, there can be recovery after a low fraction. A global constant slope bound is important here. A bound on one finite set of observed pairs would have different implications.

## 2. Protecting every threshold separately

Fix finitely many rows \(i\) with \(r_i\le u_i,\ d_i=u_i-r_i\), label \(y_i\) and nonnegative weight \(w_i\). Allow a family of additional nonnegative multipliers \(q_i\), including the choice of all ones. For example, [P97](scale-coverage.md) covers uncertain relative weights for sparse and densely observed events. Allow conditional replacement of each label by an arbitrary label with probability at most \(\epsilon\in[0,1/2)\). Assume a bounded label domain containing the forecasts and an available replacement no greater than every baseline. Write \(\alpha=1-2\epsilon\).

Require that the sum of expected losses \(w_i q_i p(Y_i)|g(F_i)-g(Y_i)|\) is no greater than for r, for every q, bounded nondecreasing scale g, bounded nonnegative nondecreasing price p and allowed replacement. This includes non-strict scales and prices, with either convention at jumps. It is equivalent to
\[
  \sum_{i:\ r_i<z\le F_i} w_i q_i
       \left(\mathbf1\{y_i<z\}-\alpha\,\mathbf1\{y_i\ge z\}\right)\le0
       \quad\text{for all real }z\text{ and all }q.                   \tag{2}
\]

**Proof.** Set \(g(t)=\mathbf1\{t\ge z\}\), \(p=1\). A move across z has cost change +1 for a lower label and −1 for an upper label. Replacing an upper label by a lower one with probability \(\epsilon\) gives the largest possible cost \(-\alpha\). This proves necessity, also obtainable by continuous approximations on the finite unperturbed sample with all replacements at its lower bound.

For sufficiency, at a crossing z each positive change has price at most \(p(z)\) and each negative change has price at least \(p(z)\). Therefore the priced sum is bounded above by \(p(z)\) times the unpriced worst change. This proves the result for threshold scales. A strict comparison scale \(1\{t>z\}\) follows by taking a decreasing sequence of thresholds from above. For any fixed nondecreasing g, approximate its range uniformly by finitely many steps. Each upward step is one of these two threshold comparisons, possibly plus a constant. The absolute difference of g is the sum of absolute differences of the steps, since their signs agree. Take limits. ∎

The result includes all price thresholds. It also includes any upper conditional mean with positive probability, up to non-strict inequality. If we additionally cap u at T from below and keep r when \(r\ge T\), each individual observation with \(y\ge T\) is protected at test time. A strictly lower ordinary high-label MAE requires a strictly positive move on some positive-mass high label.

## 3. Why this is the largest family

Fix K, D and \(\epsilon\) as above. A class of internal K-Lipschitz rules **contains the averages** if it contains \(H_t(r,u)=r+t(u-r)\) for every \(t\in[0,1]\). Say that the class has the **greatest correction property** if for every finite calibration law the feasible rules admit one feasible rule in the class no smaller than every other feasible one on **all pairs in S**, including unseen pairs. For necessity it suffices to consider ordinary design weights, q identically one.

**Theorem.** The radially consistent rules are the largest class containing the averages with the greatest correction property. More strongly, adding any nonradial continuous internal rule F to the averages permits at most three positively weighted rows where F and a fixed average are both feasible, yet every common upper bound is infeasible. No competing upper bound needs to be continuous, radial, or an average.

**Existence.** At each z the crossing sets of (1) are nested as c(z) varies. Therefore a finite maximum takes, at that z, the entire crossing set of one of the feasible rules. It satisfies (2), and the maximum of finitely many profiles still has (1). For an arbitrary supremum, note that the pointwise supremum of K-Lipschitz internal rules is internal and K-Lipschitz. It is a pointwise limit of finite maxima by approximating at a countable dense subset and using the common Lipschitz bound. Radial consistency passes to that limit by the same bound. Feasibility for continuous scales passes to the limit by continuity and bounded convergence. Continuous scales suffice for (2). The baseline is feasible. Section 4 constructs the answer directly.

**Three-row obstruction.** At a given z call
\[
      X_z(t,d)=(z-td,\ z+(1-t)d),\qquad 0<t\le1,\quad 0<d\le D
\]
an acceptance if \(F(X_z(t,d))\ge z\), a rejection otherwise. Suppose there are acceptances at \(t_1\) and \(t_3\), and a rejection at \(t_2\), with \(t_1>t_2\ge t_3>0\). Widths may differ. Compare F with \(H_{t_2}\).

On the first pair translate both endpoints downward until F equals z. This is possible by continuity and internality. The average remains strictly below z. On the second pair the average equals z and F is below z. On the third both are at least z. Use unit weights on the first two rows. Give both rows one common label \(v<z\) larger than both smaller answers and the third baseline. Give the third row label \(u_3\) and weight \(3/(2\alpha)\). For either rule the only possible positive cost is one unit at thresholds in \((v,z]\). The third row contributes \(-3/2\) throughout that interval. Both rules satisfy every comparison. At z a common upper bound pays at least \(2-3/2>0\), even if it could make arbitrary decisions elsewhere.

**Necessity, including nonmonotone competitors.** Suppose radial consistency fails at a pair of width d with answer z and at its contraction to width \(d'<d\), \(d'>0\). At threshold z the two pairs have the same fraction \(t=(z-r)/d\). If the contracted answer is smaller, move the threshold to just *below* z. The wider pair now strictly accepts and the narrower rejects, with fractions \(t+(z'-z)/d>t+(z'-z)/d'\). If the contracted answer is larger, move the threshold to just *above* z. Now the narrower pair strictly accepts at the larger fraction. Internality permits the perturbations even at t equal to zero or one. Thus at some threshold b there is strict acceptance at \(t_1\) and strict rejection at a smaller \(t_2>0\), with \(t_1<1\).

By continuity there are acceptances at fractions just to either side of \(t_1\) at the first width. Unless the three-row obstruction already applies, **every** width accepts at \(t_1\). Otherwise the rejecting pair at this fraction and its two accepting neighbours give that obstruction. Take a tiny width e at \(t_1\) and lower the threshold b by \((t_1-t_2/2)e\). The tiny pair still accepts, now at fraction \(t_2/2\). The two original fixed pairs retain their acceptance and rejection and still have strictly ordered fractions above \(t_2/2\) if e is small enough. This supplies the obstruction after all. ∎

**Example with monotone competitors.** On the strip of width 3 consider F equal to \(\max(r,u-1)\) and G equal to \(\min(u,r+1)\). Both are internal, coordinatewise nondecreasing and nonexpansive. At pairs \((0,3),(1,2),(1,3)\) the answers are \((2,1,2)\) and \((1,2,2)\). With labels \(1,1,3\) and weights \(1,1,3/(2\alpha)\), each is feasible. No common upper bound is feasible. Monotonicity and a Lipschitz bound alone do not resolve the problem.

The obstruction allows real-valued input pairs on the entire strip and freely chosen positive weights. It is a statement about a guarantee **for every calibration law**. It does not say that any specific enlarged family fails on every dataset.
## 4. A sweep across a continuum

Let \(a_i(z)=(z-r_i)/d_i\) for positive widths. At threshold z a moving row contributes if \(r_i<z\) and \(a_i(z)\le c(z)\). Once a threshold above its baseline is missed, a row can never return. Its required fraction grows at rate \(1/d_i>s\).

Begin with fraction one below all baselines. Between downward adjustments grow the fraction at rate s up to one. With current maximum fraction \(c_0\) just to the right of \(z_0\), the continuation is \(c(t)=\min(1,c_0+s(t-z_0))\). Skip rows of zero width or zero weight. Keep the rows whose intervals are open immediately to the right of the current point.

* Advance to the next baseline, active label, or expiration. For a live row the expiration if the current continuation is left alone is
\[
 \min\left(u_i,\ r_i+\frac{d_i(c_0+s(r_i-z_0))}{1-sd_i}\right).
\]
* At the event z, leave the old decision at z unchanged. Form the prospective live set just to its right. Include all baselines equal to z, discard all natural expirations through z and switch the charge to +1 for labels at z. A zero fraction at entry gives immediate expiration. Process all ties together.
* If (2) holds for this live set, continue. Otherwise let \(a=\max_{i\ \mathrm{live}} a_i(z)\). Reset the fraction immediately after z to a. Remove **all** rows attaining that maximum. Repeat this step at z until (2) holds. Keep just the final reset at that location. An empty set always passes.

**Why the sweep gives the greatest rule.** Inductively any other feasible profile is no higher through z. Its right limit exists since \(c(t)-st\) is nonincreasing. The limit can be no larger than the proposed continuation. If it were strictly larger than a proposed reset a, every row in the current violating set would cross thresholds just to the right of z. Other rows cannot enter during a sufficiently short open interval. They have later baselines or have already expired, possibly due to an earlier forced cut at z. Equality of a row's requirement with the current limit at z implies expiration because the requirement grows faster than the profile. This contradicts (2), so the other profile is also bounded by the reset. No earlier threshold is changed. Continuing at the largest permitted rate maintains domination up to the next event. This proves the invariant, termination and optimality. In particular there is no need to process crossings *between* two requirements until a row actually leaves.

**Representation cost.** There are at most n arrivals, n charge switches and n expirations including all removals. At most n distinct downward jumps suffice for n moving rows. For \(K>1\) this is sharp. Take n distinct baselines with positive widths and labels equal to their baselines. Every row is adverse whenever it moves. A jump to zero after each baseline is forced, and the greatest rule recovers strictly in every intervening gap. Returning the ordered jump list therefore requires \(\Omega(n\log n)\) comparisons in the worst case, by sorting the baselines. For \(K=1\), the first reset to zero remains in force forever.

**Algorithmic cost.** With fixed row weights, the mathematical sweep can be implemented in \(O(n\log(n+1))\) amortized time in the real arithmetic model. Sort the baseline and label events. Keep live rows in a minimum heap for expiration at \(u_i\), and use two dynamic planar convex hulls supporting insertion, deletion and extreme point queries. Duplicates can use a bucket. For a downward adjustment, maximize the affine functions \(z/d_i-r_i/d_i\) by an extreme query. To find the next other expiration set \(B=c_0-sz_0\). Minimize the affine functions
\[
            \frac{r_i}{1-sd_i}+\frac{d_i}{1-sd_i}B .
\]
Both queries take logarithmic time in the [dynamic planar hull model of Jacob and Brodal](https://arxiv.org/abs/1902.11169). The flat initial continuation can also use just the heap until its first reset. Every tied removal pays for its own query. With d distinct multiplicities, maintaining totals by size and computing the [full multiplier support](scale-coverage.md) after each grouped change adds \(O(nd)\) operations.

The supplied C++ implementation uses **simple scans of active rows**, giving \(O(n^2+nd)\) worst-case time and \(O(n+d)\) space. It does not implement the hull data structure. It stores a jump only when needed. The Python predictor uses binary search on its sorted jump locations and solves for the intersection in a single segment. A query requires \(O(\log(n+1))\) operations after the left fractions at all jumps have been prepared. The vectorized Python implementation prepares those fractions once per batch, adding \(O(n)\) batch work.

## 5. A limit that matters on real data

When a reset fixes \(c(a^+)=0\), any input with \(r\ge a\) satisfies
\[
 0\le F(r,u)-r \le \min\left(d,\frac{s d}{1-s d}(r-a)\right).
\]
This follows by substituting the fastest permissible recovery into (1). A sequence of nearby resets therefore shrinks even correct proposed movements. If every baseline in a region follows a reset at distance at most h, the maximum possible move in the region is at most \((K-1)h\). This is one reason that protecting *more* thresholds may leave very little useful gain.

The [finite-interval method](scale.md) trades away comparisons between the knots. Its ramp construction, proof of maximality and empirical guarantee concern the coarser family. A continuum profile can have several jumps within a coarse interval. It is not generally a member of that interval's one-ramp family. These solutions need not be ordered if the coarse grid changes.

## 6. Checks and related work

The [rational comparator](../experiments/continuum_oracle.py) recalculates the reports after each restriction, enumerates every size vertex, checks all open intervals cut out by reports, labels and baselines and searches the complete set of possible local limits at the first violation. The [tests](../tests/test_continuum.py) compare the two implementations both on and off the supplied panel, check ties and compare against a grid of alternative profiles. A further [independent cost check](../experiments/continuum_check.py) uses weighted deltas at just three positions per record, including the label clipped between the two issued forecasts. It measures integrated and pointwise discrepancies separately.

* [Ehm, Gneiting, Jordan and Krüger](https://doi.org/10.1111/rssb.12154) give the elementary score representation for quantiles and expectiles. This is the basis of the threshold comparison. [De Carvalho and Rua](https://www.maths.ed.ac.uk/~mdecarv/papers/decarvalho2016d.pdf) consider optimizing combinations of forecasts through Murphy diagrams. A fixed convex average is one member of the family here.
* [Jordan, Mühlemann and Ziegel](https://arxiv.org/abs/1904.04761) establish simultaneous optimality in isotonic regression. The present problem concerns the greatest internal correction that dominates a supplied incumbent in risk, with a prescribed joint bound on how the two reports may be changed. It is not an assertion of simultaneous loss minimization.
* [Bartoszuk and colleagues](https://raw.githubusercontent.com/gagolews/bibliography/master/preprints/2016fitagop1.pdf) study fitting aggregation functions. [Sunny retractions](https://link.springer.com/article/10.1186/2251-7456-7-28) and proximal maps are established concepts. Our definition asks only for inward contraction. In this setting it implies constancy also on admissible extensions of a nondegenerate ray. If the answer is x at positive width d, the fraction \(t=(x-r)/d\) lies between \(c(x^+)\) and \(c(x)\). These same inequalities give x at every positive width up to D along the same ray.
* The proposed contributions are the largest-class theorem, including the nonmonotone obstruction, and the constructive sweep for every scale and price. The tests do not establish mathematical priority or external peer review.
