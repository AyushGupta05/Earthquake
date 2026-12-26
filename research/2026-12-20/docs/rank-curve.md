# Can we beat a constant fraction at the same cost to large earthquakes?

A surprisingly hard baseline is to take **one half of every available upward correction**, or tune just that one number. We can do better on a known population if we trust an ordering of how likely the available corrections are to help large events. There is a way to improve all fractions at once. It also tells us when such a reallocation is useless. The result below describes *that population*. [P108](protocol-108.md) deliberately tests whether the improvement transfers to other earthquakes.

## A simple case

Two groups each have one unit available. A unit spent in the first reduces absolute loss by .6. A unit in the second increases it by .4. Suppose that on the fraction of movement coming from high labels, the first group ranks at least as high as the second. Moving one half in both groups saves .1. Spending the full unit in group one saves .6 with at least as much benefit on high labels. At every budget we may fill group one first. Reverse the costs, keeping the priority, and no universal improvement over the constant is possible. With more than two groups the order can be partial, and the cost per unit can increase as a group moves.

## Setup

Let $r_j$ be a reference prediction, $d_j$ a nonnegative upward displacement with $r_j+d_j\leq T$ on moving rows, $a_j>0$ the evaluation weight, and $Y_j$ a label. Nonmoving rows contribute no change. Use a common fraction $t_i\in[0,1]$ for all rows in group $i$. Use only information available at prediction time to form groups. Define

$$
w_i=\sum_{j\in i}a_j d_j>0,\qquad
p_i=\frac{1}{w_i}\sum_{j\in i}a_j d_j 1\{Y_j\geq T\},\qquad W=\sum_i w_i .
$$

The weighted reduction of total high-label absolute error is **exactly** $\sum_i w_i p_i t_i$. This uses the cap, even when the label is barely above $T$. The weighted change in ordinary absolute error is $J(t)=\sum_i w_i\int_0^{t_i} c_i(v)\,dv$. Here $c_i(v)$ is twice the $a_j d_j$ weighted fraction in group $i$ with $(Y_j-r_j)/d_j\leq v$, minus one. Integrals remove the ambiguity at ties. The following results apply to any bounded increasing (in the weak sense) step functions $c_i$ and any positive group masses. Normalize by total recording weight to express $J$ as a change in MAE.

Fix a finite partial order, with $i\preceq j$ meaning $i$ gets priority. Suppose only that $p_i\ge p_j$ for such pairs. At each $\alpha\in[0,1]$ require

$$
\sum_i w_i t_i=\alpha W,\qquad
\sum_{i\in D}w_i t_i\geq\alpha w(D)\quad\text{for every downward closed set }D.
\tag{1}
$$

A downward closed set contains all predecessors of each of its members, and $w(D)$ is its total mass. At the specified total, (1) is necessary and sufficient to match or exceed the high-label gain of the flat fraction for **all** compatible chances in $[0,1]$. Necessity follows by taking $p=1_D$. Sufficiency follows by integrating indicators of upper level sets of $p$. This is a robustness criterion over possible chances, which can be more conservative than requiring the chances to be compatible with the observed costs. The priorities need not order the selected $t_i$.

## One nested solution for all budgets and all ordered marginal prices

**Proposition.** Fractions $t_i(\alpha)$ satisfying (1) exist, continuous, piecewise linear and nondecreasing in $\alpha$ for every group, that minimize $J$ *simultaneously* for every common nondecreasing transformation of marginal costs. A transformation acts on $c_i$ before integration. This conclusion does not cover arbitrary transformations of the final absolute errors.

Cut every cost curve into constant pieces $e$ of length $m_e$ measured in movement mass, with group $g(e)$. Sort by increasing price, preserving the within-group order and fixing ties once for all budgets. Write $m(S,D)$ for the total mass of pieces in $S$ belonging to groups in $D$. For a prefix $S$ of the list put

$$
L_\alpha(S)=\min_{D\ {\rm downward\ closed}}
\{m(S,D)+\alpha(W-w(D))\}.
\tag{2}
$$

Give each next piece the increment of (2), and divide the accumulated group totals by their respective $w_i$. For a chain, (2) is a minimum over prefixes, including the empty one. In general the minimum of additive costs over downward closed sets is a closure problem. A cut construction links successors to predecessors with capacity greater than the sum of absolute node weights, and links nodes with negative or positive coefficients to the source or sink respectively, with capacity equal to their absolute coefficient. The small reference implementation enumerates these sets only for at most twelve groups.

**Proof.** The function in (2), now defined on *all* subsets, is nondecreasing and submodular. Given minimizers $D,E$ for $A,B$, use $D\cap E$ for $A\cup B$ and $D\cup E$ for $A\cap B$. The terms multiplied by $\alpha$ sum to the same amount. Each piece contributes at most its previous combined contribution. The empty and full values are zero and $\alpha W$. Increments are between zero and the piece lengths. Diminishing returns bounds the sum assigned to any subset by (2) for that subset, by removing earlier pieces outside it from each incremental comparison. In particular the complement of a downward closed $D$ receives at most $\alpha(W-w(D))$, proving (1). If an increment is less than the piece's length, every minimizer just after it excludes its group. Adding the next piece of this group right there thus has zero marginal value. Diminishing returns forces zero for this group at all later positions. Allocations within a group therefore use its initial segment.

Any feasible allocation spends at most (2) on $S$, because inside each $D$ only the available $S$ mass can be spent and outside it (1) bounds total spending. Our allocation attains the bound on all cheap prefixes. It has at least as much mass at or below every price as any other feasible allocation. Summation by parts proves simultaneous optimality.

For nesting, take the minimizer $D$ just before adding a piece and $E$ just after. The pre-addition objective is modular in the ideal. The post-addition objective adds a nonnegative penalty for containing the new group. Using $D\cup E$ before and $D\cap E$ after cannot increase their sum. These are also minimizers, so we may take $E\subseteq D$. Away from the finitely many kinks, the derivative of the increment with respect to $\alpha$ is $w(D)-w(E)\geq0$. All increments are continuous piecewise linear. This proves the claim including ties.

## Exact gain, computed without tracing the budgets

For a uniformly drawn fraction within each group let $F_i(z)=\int_0^1 1\{c_i(v)\leq z\}\,dv$. At each $z$ project $F(z)$ in weighted least squares with weights $w_i$ onto the cone $G_i\leq G_j$ whenever $i\preceq j$. Its direction is worth checking. An opportunity to help is **more cheap mass early**, which violates this cone. Call the result $G(z)$ and let $Q_i$ be its generalized inverse as a function of $z$. Then

$$
J_*(\alpha)=\sum_i w_i\int_0^\alpha Q_i(t)\,dt,\qquad
\int_0^1(J_{\rm flat}(\alpha)-J_*(\alpha))\,d\alpha
=\frac12\int_{\mathbb R}\sum_i w_i(F_i(z)-G_i(z))^2\,dz .
\tag{3}
$$

Thus a strict gain at some budget exists exactly when the original cost CDFs violate that order on a positive length interval. These are distributions of *marginal costs*, which need not agree with the seismic label distributions.

**Proof.** The projection stays in $[0,1]$ by truncation. It respects coordinatewise increases of the input. For ordered data vectors and their projections compare the latter with their pointwise minimum and maximum, assigned to the smaller and larger vector. These competitors lie in the cone and cannot increase total squared loss by rearrangement, so uniqueness gives the order. Thus $G_i$ are CDFs on the finite price support.

Subtracting a small constant on any downward closed set is feasible, so first-order optimality gives $\sum_D w_i(F_i-G_i)\geq0$. Equality holds for $D=\{i:G_i<\alpha\}$ since that level set can also be raised slightly. For $S_z$ the pieces of price at most $z$, (2) is therefore exactly $\sum_i w_i\min(\alpha,G_i(z))$. This is the CDF in units of mass obtained by drawing the initial $\alpha$ fraction of each projected quantile function. The first part of (3) follows by integrating prices.

The flat allocation has the same formula with $F$. Savings are the integral over price of the extra cumulative cheap mass, since both allocations have the same total. Integrate also over $\alpha$ and use $\int_0^1\min(\alpha,u)\,d\alpha=u-u^2/2$. Projection preserves the weighted mean by constant shifts. It also gives $\langle F-G,G\rangle_w=0$ by scaling. The remaining difference of squared norms is the squared projection residual, proving (3).

## Limits under distribution shift

For arbitrary chances $p$ the actual extra high-label gain is bounded below by

$$
\sum_i w_i p_i(t_i-\alpha)\ \geq\
-\sqrt{W\alpha(1-\alpha)}\inf_{q\ {\rm compatible}}\|p-q\|_w.
$$

Subtract any compatible $q$, use (1), Cauchy–Schwarz, $t_i^2\leq t_i$ and the fixed total. With two groups of mass shares $\alpha,1-\alpha$, allocation $(1,0)$ and actual chances $(0,1)$, the best ordered approximation is the constant $1-\alpha$, giving equality. This example concerns a change in the chances after fitting.

If the order, weights and grouping are fixed but costs are estimated, excess ordinary loss at any budget relative to the unknown optimum is at most $\sum_i w_i W_1(F_i,\widehat F_i)$. Compare the fitted and true optimizers by subtracting the corresponding fitted objective difference, which is nonpositive. Only the intervals between each pair of fractions remain. Bound their signed integrals by the integral of the absolute quantile difference over the whole unit interval. Changes of group mass also perturb (1) and require separate checking.

## Verification and prior work

[Code](../experiments/rank_curve.py), [numerical checks](../experiments/curve_check.py), [240 instances](../results/rank_curve_checks.csv) and [protocol](protocol-107.md). The independent transportation LP allows any unit initially assigned to a group to travel to any predecessor, with capacities at destination pieces. These constraints imply (1). Conversely each set of origin groups can access its predecessor closure, whose assigned mass by (1) is at least the initial mass of the set. The fractional cut criterion gives the converse. At four random budgets on each problem and two marginal price systems, the largest absolute discrepancy over 1,920 LPs was below $2.85\times10^{-14}$. On 120 chains the area and projected cost errors were below $2.67\times10^{-15}$. A further 1,000 simulated samples checked absolute errors from the raw forecasts. These tests check the derivation and implementation, without supplying evidence of a held-out earthquake gain.

The machinery has considerable precedent. See [polymatroid greedy allocation](https://business.columbia.edu/sites/default/files-efs/pubfiles/4071/federgruen_greedy_procedure.pdf), [nested resource allocation](https://arxiv.org/abs/1703.01484), [sensitivity of polymatroid optimization](https://arxiv.org/abs/1611.05372), [submodular approaches to isotonic regression](https://arxiv.org/abs/1707.09157), [isotonic distributional regression](https://doi.org/10.1111/rssb.12450) and [score decompositions with isotonic calibration](https://pmc.ncbi.nlm.nih.gov/articles/PMC7923594/). The candidate contribution is the link between flat-fraction dominance for protected outcomes, the common ordered path and the integrated value of this projection of marginal costs. Establishing priority requires a more exhaustive review. The [earlier rank budget](rank-budget.md) asks a different competitive-ratio question.
