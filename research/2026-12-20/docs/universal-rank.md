# One forecast distribution for every tail price

[Question](protocol-216.md) · [Limits](universal-limits.md) · [Checks](universal-checks.md) · [Estimator](../experiments/universal_rank.py) · [Selection](../experiments/universal_path.py)

A magnitude estimate has to be one number. A change in the weight given to large events may change which number we should use. If we distrust the reported probabilities, a new choice of weight can also change which errors in those probabilities matter most. Must we solve a different robust optimization problem each time?

Here is a proposed reduction for a class of decision problems. Given a finite table of signals, we construct **one discrete distribution per signal**. Taking its weighted median maximizes the guaranteed improvement over a reference at every positive class price. The same construction lower-bounds improvement for every point rule. The bound can be loose away from the optimal path, even at the reference. These distributions are computational devices. They can differ from every admissible model of the true labels.

The qualification about the finite table matters. [New signals](path-learning.md), errors in the class probabilities, and the credibility of the uncertainty model are separate issues. In particular, observing a pooled histogram of ranks does not establish the necessary conditional assumptions.

## Statement

Signal i has weight $w_i>0$, a fixed reference $A_i$, a point action $x_i$, and class probabilities $p_{ic}$. Use $b_{ic}=w_i p_{ic}$. Classes occupy ordered adjacent closed intervals, with a shared boundary interpreted as a labelled copy on each side. With two classes the dividing point is the large-event threshold. Zero probabilities are allowed for two classes. With more classes take positive probabilities.

In class c the label at signal i is $Q_{ic}(R_c)$, with a known nondecreasing map of the latent rank into that class. The rank index runs from 0 through m, with a possibly different m in each class. A **common distribution of ranks** applies to the rows of that class. This restricts marginal laws. It need not make the ranks at two recordings identical. The unknown CDF $H_c$ lies between two given CDFs, independently across classes. The robust gain is

$$
G_c(x)=\inf_{H_c}\sum_i b_{ic}\,{\mathbb E}_{H_c}
 \big[|A_i-Q_{ic}(R_c)|-|x_i-Q_{ic}(R_c)|\big].
$$

We consider positive class prices $\lambda_c$. In the two-class application, prices $(1,k)$ with $k\ge1$ give weight 1 to the overall gain $G=G_0+G_1$ and $k-1$ to the high-label gain $H=G_1$. The latter is unnormalized. Its population denominator is fixed for the decision problem. When it is zero, high conditional MAE is undefined.

**Proposed theorem.** With two classes, or with the likelihood-ratio ordering given [here](universal-limits.md) for more classes, one can compute constants $B_c$ and probability laws $Z_{ic}$ supported in the respective intervals such that

$$
G_c(x)\ \ge\ L_c(x)=B_c-\sum_i b_{ic}\,{\mathbb E}|x_i-Z_{ic}|.
$$

This holds simultaneously for all actions and classes. For **any** positive prices, choose at each signal a median of the mixture of its $Z_{ic}$ with masses proportional to $\lambda_c p_{ic}$. At these actions all bounds are equalities and $\sum_c\lambda_c G_c$ is maximal. Consequently, the closed downward sets of attainable gain vectors agree. An interpolation between tied optimal decisions is itself optimal for those prices. Below we prove the stronger componentwise equality, which is important when the two objectives are checked separately.

## Step 1. Reduce a band to windows

Fix one class. Drop the class index, project $A_i$ to that interval as $a_i$, and initially work with this projected reference. The final bound adds $\sum_i b_i|A_i-a_i|$. The action may be anywhere.

If $l_j\le H(j)\le u_j$, a uniform probability coordinate v selects a rank between

$$
s(v)=\min\{j:u_j\ge v\},\qquad t(v)=\min\{j:l_j\ge v\},
$$

including both endpoints. Cut the unit interval at all distinct bounds. On each open piece of length $\omega$ the allowed ranks form a fixed window W. Any admissible CDF has a quantile in its window almost everywhere. Conversely, **any** choices inside those windows induce an admissible CDF, since for $v<l_j$ the choice cannot exceed j and for $v>u_j$ it must exceed j. The worst expected improvement is the sum of the minima over W weighted by $\omega$. The minimizing choices themselves need not be a quantile function. There are at most $2m+1$ windows, with both endpoints nondecreasing in v.

This step is the random-set representation used in probability-box calculations. See [Utkin and Destercke](https://doi.org/10.1016/j.ijar.2009.02.004). The remaining question is how to choose **one action across all these windows**.

## Step 2. Allocate a change in the minimum

For a single window and subset S of signals let

$$
C(S,r)=\sum_{i\in S} b_i(Q_i(r)-a_i)_+
       +\sum_{i\notin S} b_i(a_i-Q_i(r))_+,\qquad
h(S)=\min_{r\in W} C(S,r).
$$

Adding row i changes the cost at r by $b_i(Q_i(r)-a_i)$, increasing in r. Thus h is submodular. To see this, take minimizing ranks for S and T. If the rank for S is smaller, give this smaller rank to the union and the larger rank to the intersection. Only the rows in $T\setminus S$ change the sum, and their increments are no larger at the smaller rank. Interchange S and T for the other ordering. Therefore

$$
h(S\cup T)+h(S\cap T)\le h(S)+h(T).
$$

Take any order of the rows for now. Write $S_j$ for the first j and $N=S_n$. For positive $b_i$ set

$$
d_i=h(S_i)-h(S_{i-1}),\qquad z_i=a_i+d_i/b_i.
$$

Zero-mass rows have $d_i=0$ and can use any permitted label for this bound. Because the increment is between the smallest and largest possible $b_i(Q_i-a_i)$, each $z_i$ lies within the range of its map on W. Diminishing returns gives the familiar greedy inequality

$$
h(S)\ge h(\varnothing)+\sum_{i\in S}d_i
$$

by inserting the members of S in order, with equality at every prefix. This is the base-polyhedron argument of submodular optimization. See [Bach, Sections 3–4](https://arxiv.org/abs/1111.6453). The argument also works if states form a compact coordinatewise sublattice of label vectors, by assigning their meet to the union and their join to the intersection.

Let $D_i=b_i(x_i-a_i)$. The original worst gain on W is exactly

$$
g_W(x)=\min_{S\subseteq N}\Big[
2h(S)+\sum_i D_i-2\sum_{i\in S}D_i\Big].
$$

Indeed, for a fixed r choose the sign of $x_i-Q_i(r)$ independently at every i to expand the negative absolute value, then interchange two minima. Substitute the greedy lower bound and minimize the resulting separable expression. This gives

$$
g_W(x)\ \ge\ h(\varnothing)+h(N)-\sum_i b_i|x_i-z_i|.
$$

Equality holds whenever some prefix has $x_i\ge z_i$ on it and $x_i\le z_i$ off it, ignoring zero-mass rows. That prefix minimizes the separable expression and is tight in the greedy inequality. This establishes a lower bound on **actual** absolute-error gains at all points, without requiring that the vector z be a possible vector of labels.

## Step 3. Resolve ties and compress the rule

Order two-class signals by increasing $p_{i0}/p_{i1}$, using infinity when $p_{i1}=0$. Treat an entire group of tied scores together. Starting from the cost with all preceding groups included, insert fraction t of the tied group, $0\le t\le1$. This gives a linear cost in t at each rank. Choose the smallest minimizing rank $r_W(t)$. For every row i of this group use

$$
z_i(W)=\int_0^1 Q_i(r_W(t))\,dt .
$$

For a singleton this yields exactly the previous increment by integrating the derivative of the minimum of finitely many lines. For a new score between groups use the minimizing rank at that boundary. For equal scores use the displayed integral. This choice permits one-station evaluation and exact reapplication on the fitted table.

For completeness, tie handling follows from the same greedy proof. Connect successive groups by their fractional insertions and let $r(t)$ minimize the current cost along this path. For an arbitrary set S form a second path that inserts only the members of S at those same times. Its smallest minimizing rank is at least the one on the full path, since the omitted increments are increasing with rank. Thus the derivative on this restricted path is at least the sum of the selected increments evaluated at the full-path minimizer, almost everywhere. Integrating gives $h(S)-h(\varnothing)\ge\sum_{i\in S} b_i(z_i-a_i)$ with equality after each complete group in the full path. This proves exactly the prefix property needed below.

For a fixed fractional position, the cost as a function of rank is the same in every window. Moving either window endpoint to the right cannot move its smallest minimizing rank to the left. Thus $z_i(W)$ is nondecreasing through the windows. The distribution $Z_i$ puts mass $\omega$ at each $z_i(W)$. Take

$$
 B_c=\sum_i b_i|A_i-a_i|+\sum_W \omega_W[h_W(\varnothing)+h_W(N)] .
$$

The implementation only needs to retain **where a rank changes** as complete groups and fractions enter the cost. A smaller rank can overtake a larger one at most once. For each rank from high to low, find its first crossing with the last retained rank by binary search over prefix costs and interpolation within the crossing group. Pop a rank if its first optimal position is no earlier than the challenger’s. This is a lower envelope of functions with one crossing per pair. At equal score apply each change by the remaining fraction of its group. A rank enters the stack at most once. With m gaps per class, sorting and prefix costs take $O(n\log n+nm)$ time per class and the envelopes take at most $O(m^2\log(n+1))$. A deployed rule stores $O(m^2)$ numbers per class, independent of the number of rows and prices. Constructing all atoms for a single new signal costs $O(m\log(m+1))$ without tied changes, $O(m^2)$ in the worst case. The reference code materializes all atoms when constructing the complete trade-off.

## Step 4. Why one order works for all prices

For a mixture median, within class c the conditional quantile coordinate at signal i is

$$
t_{ic}=\tfrac12\left(1+
\frac{\sum_{d>c}\lambda_d p_{id}-\sum_{d<c}\lambda_d p_{id}}
     {\lambda_c p_{ic}}\right)
$$

when $p_{ic}>0$. A value outside [0,1] places the median on the corresponding side of the entire class. With two classes the coordinates are $(1+k p_{i1}/p_{i0})/2$ and $(1-p_{i0}/(k p_{i1}))/2$. Both decrease in the same row order, for every k. The [multiclass condition](universal-limits.md) gives exactly the same property.

Choose any v inside a window avoiding the finitely many $t_{ic}$. For $t_{ic}>v$ any median is at least $z_i(W)$, and for $t_{ic}<v$ it is at most that number. A prefix of complete groups therefore certifies equality. Integrate over windows. This proves equality in each class for every such median.

To prove optimality one needs an **upper** bound too. For any other action y, in each window evaluate the minimum defining $g_W(y)$ at the prefix just used. The resulting affine bound is tight at x and has coefficient $b_i(1-2\,\mathbf 1\{t_{ic}>v\})$ on $y_i-x_i$. After averaging v uniformly inside each window and then averaging the windows, this coefficient is $b_{ic}[1-2\operatorname{clip}(t_{ic},0,1)]$. Their price-weighted sum for row i vanishes. Indeed, the classes before the median have coefficient $-b_{ic}$, those after it $+b_{ic}$, and the median class fills the difference. At a boundary any two halves have equal priced mass. Hence no other action can improve the priced sum. Simply maximizing a lower bound tight at one point would not by itself prove this claim.

Both downward gain sets are convex by concavity of the gains and projection onto the total support restricts actions to a compact box without loss. Equality of positive support functions extends to all nonnegative prices by continuity. Separation gives equality of the closed downward sets. A segment between two decisions maximizing the same positive price has gains exactly on the line segment between their gains, since concavity and the common support value prohibit any strict improvement in either coordinate.

## Step 5. Use every price

In two classes, sort the surrogate atoms at each row, placing the low class first. For a gap of length d let $F_0,F_1$ be the two cumulative probabilities just before the gap. Going right across it costs $b_{i0}d(2F_0-1)$ in low gain and adds $b_{i1}d(1-2F_1)$ to high gain. In the region where both are positive their ratio is the exact break price. Traverse from lower medians at price 1. Sort all finite break prices at least one, combine ties and interpolate the whole tied change together. No price grid is necessary. See [the path code](../experiments/universal_path.py).

For overall gain G and high gain H at the start of a segment, let D be the loss of G and U the increase of H along the full segment. The stationary fraction for maximizing $G^2H$ in the positive quadrant is $(G/D-2H/U)/3$ if $D,U>0$. Check this fraction clipped to the segment and both ends, taking the mean-optimal action in the absence of high gains. The unchanged reference provides zero. This calculation optimizes the specified modeled frontier. Its price and tie share can be applied to one new signal. None of the finite calculations make class probabilities correct, enforce an alert rule or guarantee improvement on unseen data.
