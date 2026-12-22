# Sharing uncertain percentiles across different forecasts

[Problem](protocol-209.md) · [Solver](../experiments/rank_games.py) · [Checks](protocol-210.md) · [Independent calculation](../experiments/rank_checks.py)

At two stations, the 90th percentile can be magnitude 3.9 at one and magnitude 5.6 at another. A shared error of two percentage points in the percentile can have very different effects on the reported magnitude. We would like to retain this variation when we doubt the exact probabilities in a forecast.

The earlier [coarse-label rule](coarse-results.md) lost to using more detail. Here we keep a different ordered list of magnitude values for each signal and allow an unknown probability distribution on their common **ranks**. This is a model of marginal uncertainty. No assumption on how two stations' true magnitudes are jointly coupled across events enters its calculation. A common law of the ranks is itself a substantial assumption. It can be wrong even when pooled rank statistics appear correct.

## What the optimization guarantees

For a finite table, the proposed algorithm takes $O(nm+n\log n)$ time with n rows and m gaps per row. It gives the best reference-relative improvement under the specified model, an opposing rank distribution attaining the bound, and a rule of only $2m$ numbers for each price. A fresh station is evaluated without the other stations. Applying the same rule to the original signals attains the finite optimum, **including at ties**. A model guarantee on that table and a statistical guarantee on new examples require different arguments.

### Setup

Work inside one label interval with the projection argument of [P202](coarse.md). Signal i has a projected point reference $a_i$, positive priced mass $b_i$, and signed ratio $c_i$ of priced mass below minus mass above divided by $b_i$. Values with $|c_i|\ge1$ permit fixed endpoint decisions. Let

$$
Q_{i0}\le\ldots\le Q_{im},\qquad Q_{i0}\le a_i\le Q_{im}.
$$

One may use both ends of the physical interval as the extreme knots. Magnitude gaps can vanish and different stations' lists can cross. A proportion $1-e_i$ of the signal's label law is the image of a common unknown rank J under $Q_i$. We allow the remaining fraction $e_i$ to have any law in the interval. The common CDF at the first m knots is bounded by two known increasing vectors, $\ell_j\le P(J\le j)\le h_j$. Equivalently the signs $v_j=1-2P(J\le j)$ decrease and satisfy $L_j=1-2h_j\le v_j\le U_j=1-2\ell_j$.

For a point $x_i$ the private part of the gain has minimum $-e_i|x_i-a_i|$, attained at $a_i$. Thus the objective is

$$
\max_{Q_{i0}\le x_i\le Q_{im}}\min_{\text{admissible }J}
 \sum_i b_i\{c_i(a_i-x_i)-e_i|a_i-x_i|
 +(1-e_i)E[|a_i-Q_{iJ}|-|x_i-Q_{iJ}|]\}.
$$

When using the class decomposition, every nonmedian interval can pick the endpoint consistent with the weighted median, including exact ties at class boundaries. Within those intervals the extreme knots should be the corresponding physical ends. The signs of their linear terms make those choices weakly optimal against every admissible law. The other interval projections can then be combined into one forecast.

### Why rank order changes the answer

Consider two rows with $b_i=1$, no private component, reference $(0,1)$, scores $(-.5,.5)$, lists $(0,1,1)$ and $(0,0,1)$ and no CDF bounds. The first only has physical length at gap zero and the second at gap one. The minimum over independent signs of

$$
(v_0+.5)_+ + (.5-v_1)_+
$$

is zero. Enforcing $v_0\ge v_1$ makes it one. Swapping the reference values attains the ordered optimum. The [original absolute-loss LP](../results/rank_checks/obstruction.csv) agrees. Although the two rank positions have the same admissible sign sets, [P208](point-converse.md) does not apply here. Each position now has different costs per row. Even the sign of the change in its contribution to a subgradient can depend on the *lengths* of the individual quantile gaps.

## A reduction and a way back to a point

For gap j let $d_{ij}$ be the length of $[Q_{ij},Q_{i,j+1}]$ below the reference, and $r_{ij}$ its length above. Set $w_i=b_i(1-e_i)$. For a fixed v the best response value is $\sum_j D_j(v_j)$ with

$$
D_j(v)=\sum_i d_{ij}\,[b_i(c_i-e_i)-w_i v]_+
           +r_{ij}\,[w_i v-b_i(c_i+e_i)]_+ .
$$

To see this, charge each unit of downward movement the coefficient in the first bracket, and upward movement the second. Maximizing independently over fractions moved gives an upper bound consisting of those positive parts. Since the signs decrease, whenever it is profitable to move across a gap it is also profitable to traverse the closer gaps on that side. The two directions cannot both be strictly profitable for a signal. A point therefore attains this upper bound.

The least favorable v minimizes this sum with the order and box constraints. The following construction recovers a single rule attaining its value. It also proves equality in the original max-min problem.

1. Use bounded isotonic regression to minimize the sum of D. Write $v_j$ for one optimum.
2. At a gap, perform each positive-coefficient movement in full and omit each negative one. At zero coefficient for a signal with $w_i>0$, take fraction $1-\alpha_j$ of a tied downward move and $\alpha_j$ of a tied upward move. The **same scalar** works for all signals in that gap. Increasing it from zero to one spans the full subgradient interval of $D_j$ at its minimum argument in the joint fit. A forced endpoint at $|c_i|=1$ may be fixed even when a coefficient vanishes at the box edge, by extending the objective linearly there with that active branch. This agrees on the feasible box. A private-only row chooses its indicated endpoint when $|c_i|\ge1$ and keeps its reference otherwise.
3. Choose each $\alpha_j$ to satisfy stationarity as described below. Issue the reference minus the sum of downward lengths taken, plus the sum of upward lengths taken.

**Proof of the third step.** For fixed fractions, the relaxed payoff is affine in the vector of signs. Its slope in each gap is precisely the chosen subgradient, so stationarity makes the fitted v a minimizer of this payoff too. It therefore guarantees at least the optimal value against all admissible v. It remains to show that the scalar report can replace the fractions simultaneously against all label laws. In each row put the relaxed decisions on the physical magnitude axis. On the left of the reference the fraction moved down is the fraction reporting at or below that location. On the right, it is one minus the upward fraction. For fixed v the coefficient of this indicator increases weakly with physical location, with an extra upward jump at the reference from the private penalty. Place the same integral of indicators as far to the right as possible. This improves the integral against *every* such coefficient function. The new indicator is exactly the threshold of the scalar in step 3. The adversary's original upper bound then forces equality. No continuity or distinct ranks were needed.

### Ties and stationarity

For a maximal block of equal signs, take the raw subgradient interval $[D'_{j,-},D'_{j,+}]$. Extend its lower endpoint to $-\infty$ at a lower box bound and its upper endpoint to $+\infty$ at an upper one. This adds the normal cone of the box. Choose one adjusted slope $g_j$ per gap such that the prefix sums in the block are nonnegative and the last sum is zero. These are exactly the stationarity conditions. The nonnegative prefix sums are the multipliers on $v_{j+1}-v_j\le0$, with zero multipliers at both ends of the block.

Start with attainable interval $[0,0]$. Add each adjusted slope interval to the preceding interval of prefix sums and intersect with $[0,\infty)$. Trace backwards from the final zero, selecting a feasible predecessor at each step. Project each adjusted slope onto the raw interval and let $\alpha_j$ be its position from zero to one across that interval. If the width is zero the choice is irrelevant for stationarity. This construction uses linear time once we know the raw subgradients. Feasibility follows from convex piecewise-linear optimality over the ordered boxes. It also provides a check independent of how the minimizing signs were found.

### Why a single sort suffices

The breakpoints for row i with $w_i>0$ are

$$
s_i=(c_i-e_i)/(1-e_i), \qquad t_i=(c_i+e_i)/(1-e_i).
$$

The lower and upper movements are active at $s_i>v_j$ and $t_i<v_j$ respectively. Slope jumps have masses $w_i d_{ij}$ at s and $w_i r_{ij}$ at t. Sort these $2n$ locations once. For any consecutive block of gaps, the total downward and upward lengths of a row are simply the distances to its reference after clipping to the physical span of that block. The block minimum is the first weighted quantile reaching the total downward mass, projected to the intersection of its boxes. Choose the leftmost point in an optimal interval.

Pool adjacent blocks when a left minimum lies strictly below a right one. Such blocks have intersecting boxes because both sequences of box bounds decrease. The usual pooling argument applies to these convex functions, including the interval restrictions. Indeed, with two currently violating blocks, if an optimal ordered fit has a strict gap between their values, move one toward its unconstrained block minimizer until the gap closes. At least one move is possible without increasing cost, since the two leftmost minima violate order. More explicitly, if the left value is above its minimum and the right value below it, move the left down to its minimum and then the right up to meet it. If the left value is at or below that minimum, the right can move up to meet the left. If the right value is already above the left minimum, the left can move down to meet the right. Each move respects the outer neighbors. Induction shows that imposing the pooled equalities retains an optimum. At most $m-1$ merges and m initial queries each take linear time in n. Slopes, ties and saddle checks take $O(nm)$, including the sliding minimum described below. The implementation materializes $O(nm)$ entries and issues a new point in $O(m)$.

### Direct check of the adversary

A uniform number between zero and one falls between consecutive distinct knots of the two CDF bounds. Its allowable rank is in a fixed contiguous interval there, from the inverse upper CDF to the inverse lower CDF. Any choice or randomization inside each interval respects both bounds. Conversely, the quantile function of every admissible distribution takes such values. For a fixed forecast, take the smallest rank payoff in each of those intervals and integrate. The rank windows have nondecreasing endpoints, so a deque gives all these minima in linear time. This representation of a probability box is standard. Our independent LP uses one variable per window for its worst loss and the original scalar actions and absolute distances.

## Verification and scope

The [2,048 checks](../results/rank_checks/support.csv) include 512 original-loss LPs, crossed maps, repeated knots, degenerate CDF boxes and private-only rows. The largest recorded discrepancy was below $4\cdot10^{-16}$. At [192 continuous fits](../results/rank_checks/derivative.csv) the maximum central-difference error against the implied subgradient $b_i(a_i-x_i)$ was below $7\cdot10^{-11}$. An initial LP check returned a point just beyond a box edge by roughly $2.2\cdot10^{-16}$. The independent check now rejects excess beyond $10^{-9}$ and projects smaller numerical errors back onto the box. The table was rerun after this change and fingerprinting. In a [Mac timing check](../results/rank_checks/timing.csv) with 32,768 rows and 64 gaps the median fit was .17 seconds and one batch application .042 seconds for a single price. Timing excludes data preparation and all neural inference.

Related work includes [Kuleshov, Fenner and Ermon](https://arxiv.org/abs/1807.00263) on cumulative probability calibration, [generalized probability boxes](https://arxiv.org/abs/0808.2747), [de Leeuw, Hornik and Mair](https://escholarship.org/uc/item/9zx9c72c) on general pooling algorithms, and [Jordan, Mühlemann and Ziegel](https://arxiv.org/abs/1904.04761) on isotonic solutions. The proposed contribution is the exact reduction **for relative gains on signal-specific physical scales**, the compact tied point rule and its implementation. There is no claim of priority over the established constituent techniques. [P211](protocol-211.md) poses the separate sampling question.
