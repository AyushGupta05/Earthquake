# A label shared across stations changes which corrections are safe

[Design](protocol-259.md) · [Exact score for moving thresholds](event-interval.md)

Consider two stations with equal weight. An earthquake has magnitude somewhere in $[1,3]$. The original reports are $0.5$ and $3.5$. The proposed reports are both 2. The original average error is 1.5 throughout the interval. The new average error is at most 1. If the two stations could face separate labels, the adversary could use 1 and 3 and the change would be **+0.5**. With one earthquake it is at worst **−0.5**.

This suggests using the event structure when training a correction. There is no need to know the event identity or consult other stations when applying the fitted rule. The question below is what information is lost by treating the training rows separately.

## Relative loss and a projection

Take one event with a common target $y$ in a closed interval $I=[l,u]$. The proposed reports are $a_i$, the reference reports $b_i$, with positive weights $w_i$ summing to one. Drop zero-weight rows. Write $E$ for the weighted average. Define

\[
 R_I(a,b)=\max_{y\in I}E\{|a-y|-|b-y|\},\qquad
 c_i=\min(u,\max(l,b_i)),\quad B=E|b-c|.
\]

For minimization, a negative value means a strict improvement for every allowed target. This is a **paired** problem. Taking the difference of two worst losses can give the wrong sign. The maximum is attained at $l$, $u$ or some $b_i$ inside the interval. On each intervening interval the reference term is affine and the candidate term convex. In particular the list of possible worst labels is independent of the fitted parameter. One can evaluate the maximum by a sorted sweep.

Write $z\preceq_{\rm cx} c$ if $E f(z)\le E f(c)$ for every convex $f$. For finite data this means equal means and all the stop-loss inequalities $E(z-t)_+\le E(c-t)_+$. It suffices to test the combined knots. Equivalently, $z_i$ is the average of the $c_j$ in row $i$ of a nonnegative coupling whose two margins are $w$. This is the finite martingale characterization of convex order.

**Shared-label identity.** The robust excess is a distance to this set, less a constant that only uses the reference.

\[
 \boxed{\quad R_I(a,b)=
 \min_{z\preceq_{\rm cx}c} E|a-z|-B .\quad} \tag{1}
\]

By contrast, the excess with a separate uncertain label on each row is exactly $E|a-c|-B$. The same reference clipping applies in both cases. Sharing the label permits a redistribution of the clipped targets across the stations of **that event**. It can reduce the penalty for moving some reports up and others down. All-absolute-loss improvement means that the distance in (1) is at most $B$, with strict inequality for strict improvement.

### Proof and algorithm

For $y\in I$, $|b_i-y|=|b_i-c_i|+|c_i-y|$. By the triangle inequality and convex order, $E|a-y|-E|c-y|\le E|a-z|$ for every admissible $z$. For a single observation use $y=c_i$ for equality, which proves the separate-label formula.

For equality with a common label use the one-dimensional projection construction of [Alfonsi, Corbetta and Jourdain, Theorem 2.5](https://arxiv.org/pdf/1709.05287). We give a finite proof to make the constants, ties and witness explicit. Couple the sorted quantiles $x$ of $a$ and $v$ of $c$ on their common partition of the unit interval. Each piece is weighted by its own length. Fit the nondecreasing isotonic regression $d$ of $x-v$ by merging adjacent blocks of decreasing weighted mean. Put $z=x-d$.

* Each isotonic block has zero total residual $x-v-d$, nonnegative prefix residuals and nonpositive suffix residuals. This follows by merging blocks. In a left prefix the previous block mean is at least the new mean. In a right suffix the previous mean is at most the new mean. Each proper prefix is of the first type or the complement of a suffix of the second type.
* Within a block $z$ is nondecreasing. At its left end $z\ge v$ and at its right end $z\le v$. Thus successive blocks are ordered, and $z$ lies within the range of $v$ on each block. Wherever $x$ is tied, $x-v$ is nonincreasing, so there is no strict rise of $d$ across that tie. This gives a single $z_i$ for each original row even when atom weights require splitting the common partition.
* The integrated lower quantiles of $z$ dominate those of $v$, with equality at block boundaries. This follows from the prefix residual inequality. It implies convex order since $E(t-z)_+$ equals the maximum over prefix lengths $q$ of $tq-\int_0^q z(s)\,ds$. The means agree, so the call inequalities hold as well.
* Choose $y$ at the boundary between strictly negative and nonnegative blocks of $d$, taking the largest value of $v$ in the negative blocks, or $l$ if none exist. This is in $I$. Both $v$ and $z$ stay on the same side of $y$ throughout each block and have equal means there. Consequently $E|z-y|=E|v-y|$. On the negative blocks $x\le z\le y$ and on the others $x\ge z\ge y$. Therefore $E|x-y|-E|z-y|=E|x-z|$. This attains (1).

Sorting dominates the $O(n\log n)$ cost. The isotonic construction and the breakpoint maximization are computational alternatives. The second is particularly convenient for learning because the maximizing label gives a supporting plane directly.

For pinball loss $\rho_\tau(s)=\tau s_++(1-\tau)(-s)_+$ on $s=y-a$, the maximum of paired excess is $\tfrac12 R_I(a,b)+(\tfrac12-\tau)E(a-b)$. The witness and the optimal projected targets are unchanged. The distance formulation replaces $|a-z|$ by $\rho_\tau(z-a)$ and $|b-c|$ by $\rho_\tau(c-b)$. This follows by expansion since $E z=E c$. Even the worst choice of $\tau$ over a specified interval is an endpoint.

## How much can sharing help?

There is another exact calculation. For each upward change $a_i>b_i$ place mass at density $w_i$ on the interval between $b_i$ and $a_i$, intersected with $I$. Add the densities to obtain $U$. Do the same for downward changes to obtain $D$. Endpoints have zero Lebesgue mass. Write $R_{\rm sep}$ for the separate-label excess.

\[
 \frac{R_{\rm sep}-R_I}{2}
 =\min_{y\in I}\left\{\int_l^y U(t)\,dt+\int_y^u D(s)\,ds\right\}
 =\max_{\pi}\ \|\pi\| .\tag{2}
\]

Here $\pi$ is a partial matching from the upward mass to the downward mass. Its margins cannot exceed the two measures, and every matched pair must have $t\le s$. Thus the two uncertainty models differ exactly when some upward movement can be paired with downward movement at a greater magnitude. The pinball gap is $\|\pi\|$ for **every** quantile.

**Proof.** An upward change attains its worst excess at $l$. Moving the label to $y$ costs it twice the length of the upward segment to the left of $y$. A downward change is symmetric from $u$. This gives the first equality. For the second, every possible pair must have $t\le y$ or $s\ge y$, giving the upper bound. Sweep the interval from left to right, carrying unused upward mass. In a segment of constant density couple the common part at the same location. Match any excess downward density first to the carried mass. Bank any excess upward density. The final unmatched downward mass is the largest positive prefix deficit $\max_y\int_l^y(D-U)$, since unmet demand accumulates exactly at new maxima of the deficit. Subtracting from total downward mass gives the minimum in (2). The proof includes zero gaps and coincident endpoints. This is an ordered matching calculation on the **changes**. It does not require matching stations across earthquakes.

For example, if all updates go upward, the two robust objectives coincide even when hundreds of stations saw the same event. A method claiming to benefit from the common-label geometry needs signed corrections and an ablation that assigns separate labels.

## A bound for multiple references

For one event let reference $j$ have clipped mean $\mu_j$ and clipping cost $B_j$. Even a forecaster that can choose an arbitrary vector after seeing the interval cannot beat the following minimax excess

\[
 \min_a\max_j R_I(a,b^j)
 =\frac{\max_j(\mu_j-B_j)-\min_j(\mu_j+B_j)}{2}.\tag{3}
\]

Indeed, (1) lower bounds each excess by $|E a-\mu_j|-B_j$. Equality holds for the constant vector $a_i=x$ using $z_i=\mu_j$ for each reference. Set $x$ to the midpoint of the two displayed extrema to minimize the maximum. The expression can be negative. Intersection of the open intervals $(\mu_j-B_j,\mu_j+B_j)$ is necessary and sufficient for a strict common improvement. An event whose references lie inside the uncertainty interval can block strict improvement even with side information. A deployed station cannot take this oracle action in general. One may average eventwise bounds when the comparator can change by event, while a single fixed reference across events leads to a different optimization.

## What may be new

Convex order, martingale couplings and one-dimensional Wasserstein projection are established tools. See [the projection construction](https://arxiv.org/abs/1709.05287), [its stability](https://projecteuclid.org/journals/electronic-communications-in-probability/volume-28/issue-none/Lipschitz-continuity-of-the-Wasserstein-projections-in-the-convex-order/10.1214/23-ECP525.full) and [tests for convex order](https://arxiv.org/abs/2406.02840). [Cheng et al.](https://proceedings.mlr.press/v202/cheng23a.html) and [Pukdee, Ke and Gupta](https://arxiv.org/abs/2510.20925) address learning from interval targets. [Kallus and Zhou](https://proceedings.neurips.cc/paper/2018/hash/3a09a524440d44d7f19870070a5ad42f-Abstract.html) optimize worst-case performance relative to a baseline in policy learning.

Our proposed use is **relative regression with several measurements of a single uncertain target**, a predictor restricted to one measurement at inference, and a tail defined by the target itself. The finite proof relates a reference-dependent uncertainty set to a projection, a matching correction and a multiple-reference bound. These are consequences of familiar mathematics. Publication value would depend on what this lets us learn or certify that simpler rowwise or nominal training cannot. Shared targets and interval coverage are assumptions. Neither follows from observing a decimal grid.
