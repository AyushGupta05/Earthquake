# How much of an upward correction should we use?

A model can be wrong about large magnitudes while estimating small changes in absolute loss quite well. This is an attempt to make only the second prediction necessary. The result below concerns a specified family of distributions. The bounds used in the main earthquake experiment are estimates, so the main experiment is an empirical test.

## A statistic that measures exactly the needed benefit

For a given input \(X\) choose in advance a reference \(r\), a group \(g\) and a maximal movement \(d\ge0\). If \(d>0\), require \(r+d<T\). Choose one fraction \(s_g\) between zero and one for the group. Predict \(a=r+s_g d\).

* If the true label \(Y\) is at least \(T\), the saving in absolute error is **exactly** \(s_g d\). No such observation is harmed. No forecast changes which side of \(T\) it falls on.
* For all labels let \(U=\min(1,(Y-r)_+/d)\), taking \(U=0\) if \(d=0\). The absolute-error saving is exactly \(d(2\min(U,s_g)-s_g)\). Large positive residuals get no more leverage than a residual of size \(d\). Negative residual size drops out entirely.

Define \(w_g=E[d\,1_g]\). Ignore zero-weight groups. Define a probability law \(\nu_g\) by reweighting observations in that group in proportion to \(d\). Its expected truncated excess is \(H_g(s)=E_{\nu_g}\min(U,s)\). Let \(p_g=\nu_g(Y\ge T)\). Overall and unnormalized high-label savings are

\[
 \sum_g w_g\{2H_g(s_g)-s_g\}, \qquad
 \sum_g w_g p_g s_g .
\]

The denominator of the high-label MAE is the original probability of \(Y\ge T\). It is independent of the chosen action on a fixed evaluation population. Maximizing a worst-case numerator over changing populations is distinct from optimizing a worst-case ratio. See [the separate conditional analysis](conditional.md).

## A sharp ambiguity set

At fixed movement weights assume only \(p_g\ge q_g\) and \(H_g(x_j)\ge b_{gj}\) on finitely many knots \(0=x_0<\dots<x_K=1\). Take \(0\le q_g\le1\) and \(b_{gj}\le x_j\). The lower bounds can disagree in shape or be weak. Write \(q,b\) without the group subscript. The smallest possible curve is

\[
 L(s)=q s+\operatorname{LCM}\!\left[
    \left(x_j,\max_{k\le j}\{0,b_k-q x_k\}\right)_{j=0}^K\right]\!(s),
\]
where LCM is the least concave majorant, joining its vertices by straight lines.

**Proof.** The upper tail contributes at least \(q\) mass at \(U=1\). Remove exactly that much mass. The remaining curve is concave and nondecreasing, is zero at the origin, and has slopes between zero and \(1-q\). It must majorize the running maxima in the display and hence their concave majorant. Conversely those maxima are nondecreasing and at most \((1-q)x_j\). Their upper concave hull has these same slope bounds. Restoring \(q s\) gives slopes \(1\ge h_1\ge\dots\ge h_K\ge q\).

Construct a distribution on the knots. Put \(1-h_1\) at zero, \(h_j-h_{j+1}\) at interior \(x_j\), and \(h_K\) at one. This gives exactly \(L\) by integration of its survival function. Within the mass at one, assign \(q\) to \(Y=T\) and the rest to \(Y=r+d<T\). At other knots take \(Y=r+d x_j\). This draw can be made conditionally on each moving input in a group. It attains all lower envelopes and \(p_g=q_g\) **simultaneously for every step**, including when multiple groups move. The construction assumes unrestricted real-valued labels apart from the stated bounds. It need not be sharp on a particular discrete reporting grid or with additional constraints tying station labels together. The inequalities remain valid there.

## Exact allocation

Set \(B_g(s)=2L_g(s)-s\). Let \(B_*=\sum w_g\max_{s} B_g(s)\), which is nonnegative since zero is feasible. For a specified spending fraction \(\gamma\) maximize \(\sum w_g q_g s_g\) subject to retaining at least \((1-\gamma)B_*\) overall. Start with a maximizing knot of every \(B_g\). If \(q_g>0\), take the rightmost maximizing knot, otherwise the leftmost. Every further segment has marginal cost \(1-2h_j\) per step. Buy segments in order of increasing \((1-2h_j)/q_g\), splitting the last one to use the remaining allowance. Skip zero-benefit groups.

Concavity makes this ordering feasible within each group. Any solution spending on a higher ratio before exhausting a lower one can exchange equal amounts of cost for weakly larger high-label benefit. This is fractional knapsack with the required prefix ordering, hence exact. After obtaining moments, the hull costs \(O(GK)\), the sort costs \(O(GK\log(GK))\) for \(G\) groups and \(K\) pieces. Deployment stores one number per group and needs a few histogram lookups. [Implementation](../experiments/moment.py) and [independent linear-program tests](../tests/test_moment.py) cover both sharpness and allocation. Arithmetic is floating point.

## P8 in this study

Use the static response posterior of [P7](protocol-07.md), the original reference and the same training panel as the preceding decisions. Define the scale as half the posterior 90th–10th percentile width. Clip it at 95% of the positive distance to \(T\). Below 3.95 also clip it at half the gap to 3.95. Partition by the posterior CDF at the reference and the predicted chance above \(T\). The [fixed arrays](../experiments/moment_audit.py) make 119 possible cells. Empty training groups get zero movement.

For each requested knot, integrate survival of the P2 stressed law between \(r\) and \(r+x_jd\), pool with inverse panel sampling weights, divide by total movement and call the result \(N_j\). Use the stressed high probability averaged with movement weights as \(q\). On the same panel measure \(E_j\) directly from observed labels. For \(v_i\) the product of sampling weight and movement, put \(n_{\rm eff}=(\sum v_i)^2/\sum v_i^2\). The moment input is

\[
 b_j=N_j+\frac{n_{\rm eff}}{n_{\rm eff}+32}\min(0,E_j-N_j).
\]

The empirical measurement can reduce assumed gains when the model is optimistic. This is shrinkage, **not** a valid confidence limit. It uses predictions from a teacher that trained on the same training examples. The coefficient 32 and the grouping are design choices. Weights and conditional moments can drift on unseen sequences. I retain 75% of the predicted maximal gain. The estimator uses more assumptions than the theorem. Inspect how much each quantity changes in [the audit code](../experiments/moment_checks.py).

On this empirical instance both inputs are themselves valid truncated curves. Their pointwise minimum after convex shrinkage is concave. The hull may therefore do little unless a tail floor becomes active. The point of the reduction is the smaller information requirement, simultaneous sharpness and fast solution. It would be misleading to attribute all observed improvement to the hull.

## Prior art and the possible contribution

The ingredients have precedents. Partial moments are equivalent to option or stop-loss payoffs. [Bertsimas and Popescu](https://doi.org/10.1287/opre.50.2.358.424) studied sharp price bounds using optimization. [Robust baseline regret](https://arxiv.org/abs/1607.03842) and [target-conditional uncertainty for imbalanced regression](https://cse.knu.ac.kr/bbs/board.php?bo_table=sub4_3&wr_id=661) are related to the objective. Convex hulls and fractional knapsack are standard. The candidate result is the reduction of a particular constrained regression improvement problem to **one simultaneously sharp collection of lower moments, with per-label protection and a closed allocation across groups**. A reviewer may still view this as an application of known tools. The empirical claim needs gains over simpler decisions with the same models, especially a positive-part shift with a conventional tilt. No inference that the 1-second signal identifies the eventual rupture size follows from the decision result.
