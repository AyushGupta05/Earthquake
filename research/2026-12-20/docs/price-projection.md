# When can competing forecasts be ordered for free?

[Projection code](../experiments/price_projection.py) · [Tests and independent LPs](../tests/test_price_projection.py) · [Sharp bound with limited landmark information](ordered-repair.md) · [Experiment](protocol-23.md)

## The earthquake example in one line

Ask for six magnitude estimates at one station and one deadline. The six users count a large earthquake \(1,2,4,8,16,32\) times as heavily as a small one. Their estimates should increase with that weight. Suppose separate learning procedures return an arbitrary vector \(x\), possibly with crossings. Let \(P_wx\) denote the increasing least-squares fit of \(x\) with weights \(w\), let \(p\) be any positive vector of importances of these users, and let \(r=(1,2,4,8,16,32)\). Use coordinatewise clipping
\[
                         z=\operatorname{clip}(T,P_{p\,r}x,P_px).
\]
Here \(T\) is the catalogue's large-event threshold. The formula uses no truth and no posterior estimate. It gives an ordered vector. At **every possible actual magnitude**, its total weighted absolute loss is at most the original total. This also holds for the corresponding weighted sum of squared errors, any one-sided stop loss and the larger class below, all with the same repaired vector.

For \(x=(9,7,6,6,6,6)\) and \(T=5\), arithmetic pooling gives the constant \(40/6\). Our update gives \(383/63\) at all positions. With truth 5.5 the original weighted absolute loss is 36.5, the arithmetic fit costs 73.5 and this repair retains 36.5. A user choosing a single position may lose. This first result is an aggregate guarantee. The final section describes how to protect individual risks on a specified distribution.

**Computational cost.** A weighted pool-adjacent-violators implementation takes two linear passes and clipping on a chain. The small vectorized reference uses the quadratic max–min formula for short lists. A grid with thousands of policies does not require enumerating binary patterns. Numerical inequalities in the tests allow rounding.

## Characterization for arbitrary outcome weights

Take any finite partially ordered set of service indices. An admissible forecast satisfies \(z_i\le z_j\) for each \(i\preceq j\). At truth \(y\) let the positive finite costs for an overestimate and underestimate be \(A_i(y)\) and \(B_i(y)\). Allow arbitrary positive service importances, absorbed into both coefficients. They cancel from the condition below. For any convex nondecreasing functions \(\phi_{+,y},\phi_{-,y}\) on nonnegative numbers with value zero at zero, charge
\[
 A_i(y)\phi_{+,y}((x_i-y)_+)+B_i(y)\phi_{-,y}((y-x_i)_+).
\]
The shapes are shared across indices and may differ between directions and truths.

**Theorem 1.** For every input vector there exists an ordered output, independent of the truth, that never increases the sum of these costs, simultaneously for every truth and every indicated shape, **if and only if**
\[
  A_j(u)B_i(v)\le A_i(u)B_j(v)\qquad(i\preceq j,\ u<v).
\tag{1}
\]
For necessity, it suffices to require the guarantee only for absolute loss with the displayed coefficients. The operator can be chosen to fix any already ordered vector. For symmetric weights condition (1) is monotone likelihood ratio order across the users' relative weights. For pinball losses at ordered quantiles, it holds without any landmarks. The order is between cost choices at a single input. It never requires a longer waveform to produce a larger estimate.

### Weighted projection comparison

Use \(P_w\) for projection on the order cone with squared distance and weights \(w\). If \(b_i/a_i\) increases in the order then
\[
                              P_bx\le P_ax
\tag{2}
\]
coordinatewise. To see this, put \(p=P_ax\), \(q=P_bx\), \(d=(q-p)_+\). At \(p\) the direction \((b/a)d\) is feasible for a sufficiently short positive step. Along each tied edge the ratio and \(d\) are nonnegative and increasing. Non-tied edges have positive slack and there are finitely many. At \(q\) the direction \(-d\) is feasible by moving toward the coordinatewise minimum. Optimality implies
\(\sum b_i(p_i-x_i)d_i\ge0\) and \(\sum b_i(q_i-x_i)d_i\le0\).
Subtract to obtain \(\sum b_i d_i^2\le0\).

Every level set of \(p\) has its fitted weighted sum equal to the original one, by perturbing the whole level in both directions. Jensen's inequality on each level therefore reduces the sum for **any** common convex function at the same weights. Projection also fixes ordered inputs and stays within the input range.

### Sufficiency and the actual algorithm

For each index form the interval
\[
 L_i=\sup_v\min\{v,(P_{B(v)}x)_i\},
 \qquad U_i=\inf_u\max\{u,(P_{A(u)}x)_i\}.
\tag{3}
\]
For \(u<v\), (1) and (2) put the projection with \(B(v)\) below the one with \(A(u)\). For \(u\ge v\), simply use the two levels themselves. Thus every term in the supremum is at most every term in the infimum. Both bounds are increasing along comparable edges. Take \(z=(L+U)/2\). For a bounded label domain one may first clip both bounds to the input range and leave already ordered forecasts unchanged. On the real line they are already in range. For each truth,
\[
 (z_i-y)_+\le ((P_{A(y)}x)_i-y)_+,\qquad
 (y-z_i)_+\le (y-(P_{B(y)}x)_i)_+ .
\]
Apply monotonicity of each shape and Jensen's inequality for its own projection. Add the two directions. This proves the result, and actually protects the two directional sums separately.

For piecewise-constant positive coefficients it suffices to take one projection per distinct vector. Use the left endpoint of each interval for the upper bound and the right endpoint for the lower bound. Open endpoints use their one-sided limits. A label with a different cost at exactly one value must be included as a singleton. The Python implementation uses right-continuous step functions and positive-width bands. For the symmetric two-band example both bounds coincide with the clipping formula at the beginning of this note.

### Necessity and a statistical obstruction

Suppose (1) fails. Put a two-point law on \(u<v\), with odds
\[
 \frac{A_i(u)}{B_i(v)}
 <\frac{\Pr(v)}{\Pr(u)}<
 \frac{A_j(u)}{B_j(v)}.
\]
For the linear shapes the unique optimal prediction at \(i\) is \(v\), while that at \(j\) is \(u\). At every other index also choose a minimizer. There is no ordered output with as small an expected sum. Otherwise both unique optima would have to be attained. There is a strictly positive gap by compactness after clipping to \([u,v]\). This rules out any pointwise guarantee, even with randomization. Against independent labels from that law it also precludes sublinear expected regret against the two incompatible per-user optimizers when an ordered answer is required on each round.

### A second implementation for symmetric step weights

[P22](protocol-22.md) also projects the portion of each prediction lying in each label interval, with the weights of that interval, and adds the projected portions. This generally differs from (3). It retains the same directional guarantees.

For a proof, fix \(c\ge y\) and consider the excess \((z_i-c)_+\). Only portions above \(c\) can contribute. In the interval containing \(c\), upper-bound the excess by the positive part of the projected portion minus the corresponding amount up to \(c\). Add all portions from higher intervals. In each such interval the projection using its own weights is no larger than the projection under the weights at \(y\), by (2). Apply weighted Jensen at \(y\) to each term. The original terms add up to \((x_i-c)_+\), since the original portions fill consecutively. The argument for \(c\le y\) uses missing portions from above and the reverse inequality. Varying \(c\) gives all one-sided stop losses. Positive combinations and limits give all the indicated convex shapes.

### How the partial order changes the distortion result

The [limited-information bound](ordered-repair.md) also extends from chains to finite partial orders. Here is a proof of the main sensitivity lemma for any \(b\in[0,1]^d\). Suppose \(A_j/B_j\le \Gamma A_h/B_h\) for \(h\preceq j\) with \(\Gamma\ge1\). At index \(i\) let \(q=(P_B b)_i,\ p=(P_A b)_i\). The nonempty set \(S=\{j:(P_B b)_j\ge q,(P_A b)_j\le p\}\) contains \(i\). Any lower set of \(S\) has \(B\)-weighted average of the original \(b\) at least \(q\). Indeed, perturb the \(B\) projection downward on that lower set. A tied predecessor must also be in \(S\). Perturbing the \(A\) projection upward on \(S\) likewise shows its original \(A\)-weighted average is at most \(p\).

On \(S\), take \(d_j=\min_{h\preceq j,\ h\in S} A_h/B_h\). Then \(d\) is decreasing in the order, so it is a nonnegative combination of indicators of lower sets. Thus
\[
 \sum_S A_j b_j\ge\sum_S d_j B_j b_j
 \ge\frac{q}{1-q}\sum_S d_j B_j(1-b_j)
 \ge\frac{q}{\Gamma(1-q)}\sum_S A_j(1-b_j).
\]
This gives \(p\ge q/(q+\Gamma(1-q))\), with endpoints by the original averages. The scalar bound is sharp already for two positions. To justify monotonicity in bits on a general order, let \(b\le b'\) and compare their projections at fixed weights. Replacing the pair by its coordinatewise minimum and maximum is feasible and weakly lowers the sum of the two squared objectives. Strict convexity forces the projections to be ordered. The remaining layer argument goes through unchanged for comparable pairs.

## Simultaneous improvement on a whole risk frontier

Write \(M=E|x-Y|\), \(H=E[\mathbf 1\{Y\ge T\}|x-Y|]\). Take finitely many integrable baseline forecasts on a specified population. Their lower envelope for \(M+\lambda H\), \(0\le\lambda<\infty\), is piecewise linear. Label each nonempty optimality interval by its baseline, in order of increasing \(\lambda\), omitting duplicates and zero-length intervals. Reparameterize by \(s=(1+\lambda)/(2+\lambda)\) and use
\(R_s=(1-s)(M-H)+sH\). Now all intervals have finite endpoints in \([1/2,1]\), including the limiting high-only price.

**Theorem 2.** There exists a *single ordered menu* of functions, one per interval, with risk at most the corresponding best baseline for **every price in its interval**. Each function can be formed by averaging finitely many projections (3) of the original active forecasts, or taking a limit. The averages use common weights for the entire population. The theorem is about a specified distribution. Constructing the menu on training data brings no automatic test guarantee.

Protect both endpoints of each interval. Give every endpoint inequality an arbitrary positive multiplier. On an interval, combining its two endpoint losses gives a low and high coefficient and an effective price inside that interval. The effective prices are ordered. The sum is therefore protected pointwise by (3), including for the active forecasts that cross on some examples. All positive-length intervals have a positive low coefficient under positive multipliers. Let the vector of endpoint excess risks of these projection rules generate a closed convex hull. Its entries are bounded by integrability of the range. Separation from the nonpositive orthant would give nonnegative multipliers with strictly positive minimum. Perturbing to positive multipliers retains the contradiction. Consequently a mixture has all excesses nonpositive, with limits as necessary. Take coordinatewise averages of the actions and use Jensen. On a finite population compactness in the space of bounded actions is immediate. On a general population the limits can equivalently use weak compactness of a uniformly integrable family in \(L^1\), after subtracting any fixed integrable reference. The order and endpoint sublevel sets are convex and norm closed, hence weakly closed. By affinity in \(s\), every interior price is protected too.

**Why this connects to matched error.** The ordered menu has a lower or equal support cost for all nonnegative directions in the \((M,H)\) plane. Its convex hull plus the positive orthant therefore contains the analogous set for the original baselines, by separation. For every attainable overall-error budget, some mixture matches or improves the old optimum on the tail. Scalar averages again weakly improve both losses over randomized selection. This statement is relative to the fixed input forecasts on the specified distribution. It does not promise a strict gain when the original forecast is a true conditional median. It also does not identify the test-optimal mixture without calibration.

## Novelty and limitations

The basic ingredients are established. Compare [noncrossing quantile aggregation](https://arxiv.org/abs/2103.00083), [isotonic distributional regression](https://arxiv.org/abs/1909.03725), [regression omniprediction](https://proceedings.mlr.press/v247/gopalan24b.html), [online quantile omniprediction](https://arxiv.org/abs/2610.21342), [order-restricted location estimation](https://www.sciencedirect.com/science/article/abs/pii/S0378375897001833), and [likelihood ratio order](https://arxiv.org/abs/2209.07868). The claim to investigate is the necessity and sufficiency in (1), the two-projection construction for a discontinuous label cost, and what that gives for entire supported risk frontiers. Neither minimax aggregation nor monotone postprocessing alone is a novel claim. The generalization from a prespecified distribution to the test population is a separate issue. There is no claim of a completed independent mathematical review, accepted paper or deployment readiness.
