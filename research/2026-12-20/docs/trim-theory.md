# How much paired evidence must we give up for one forecast to dominate?

[Design](protocol-136.md) · [Two-deadline construction](protocol-144.md) · [Sparse optimizer](../experiments/trim_proxy.py) · [Independent checks](../experiments/trim_checks.py) · [Numerical examples](../experiments/trim_gap.py) · [Earthquake application](trim-vote.md)

Suppose two models see the same station recording at three deadlines. We want to know whether one model consistently estimates higher magnitudes in the part of the scale where an underestimate is certain. A simple average can hide gains at one deadline cancelling losses at another. Discarding each error separately can also retain a recording at one deadline yet remove the same recording at another.

This note asks how expensive it is to make the second model weakly dominate the first at **every threshold below a cutoff at each deadline**, while retaining both predictions for any recording with the same weight at all deadlines. Other applications could link repeated lab tests or forecasts made at several horizons. Here the empirical inputs are restricted to high-labelled training examples. Nothing in the calculation licenses selecting evaluation cases by performance.

## Definition and exact interpretation

Let $p_{it}$ and $e_{it}$ be the two scalar estimates on row $i$ at deadline $t$. Denote its positive weight by $w_i$. All observed target values in the diagnostic sample are at least $T$. Partition the rows into groups $G$ and retain a fraction $x_G\in[0,1]$ of each group. In the usual case each group is a single recording. Define

$$
D_{tz,G}=\sum_{i\in G}w_i\left(1\{e_{it}\le z\}-1\{p_{it}\le z\}\right),\quad z<T.
$$

At each time, $D_{tz}x\le0$ at every $z<T$ means the retained second forecast, clipped at $T$, first-order stochastically dominates its paired first forecast clipped at the same value. This uses **marginal** orders at the different times with one set of retained weights. It does not assert a joint order on the vector of forecasts.

For any nondecreasing function $u_t$ of the clipped value, the absolute error to a clipped high target is $u_t(T)-u_t(\min(a,T))$. On a finite support we can write this error as the sum of $1\{a\le z\}$ times the nonnegative increment of $u_t$ to the next level, including the last increment up to $T$. Thus the inequalities are equivalent to nonincreasing weighted error for **every** such set of functions, separately or added across deadlines. Necessity follows by putting all increments on a single threshold and deadline. This equivalence is about clipped values. It ignores the sign of a movement entirely above $T$, which can help or hurt actual absolute error. If nothing remains the inequalities hold vacuously and there is no normalized retained law.

Charge each group its original weighted movement length

$$
c_G=\sum_{i\in G,t} w_i|e_{it}-p_{it}|,\qquad M=\sum_G c_G.
$$

The fraction of movement discarded is

$$
b=\frac{1}{M}\min_{0\le x\le1,\ Dx\le0} c^\top(1-x).
$$

This is a cost per unit of displacement. A long movement and a short movement have different values. Even the part of a movement above $T$ counts toward the cost of dropping that recording. Define $b=0$ for zero total movement. With unit weights, a value of 0.2 means 20% of movement had to be set aside. It says nothing about the fraction of earthquakes affected.

## Sparse formulation and dual certificate

Only sorted distinct endpoints strictly below $T$ at the given time are needed. An endpoint at $T$ contributes no row, since both indicators then agree after clipping. Let $E$ contain successive differences of $D$, resetting at each new deadline. For each original pair add $+w_i$ at $e_{it}$ when below $T$ and $-w_i$ at $p_{it}$ when below $T$, accumulating into the group column. Tied contributions cancel. If $B$ is the block diagonal first-difference matrix with entries 1 on the diagonal and −1 just below within a block, $E=BD$. Therefore

$$
Dx\le0\quad\Longleftrightarrow\quad Ex+Bs=0,\quad s\ge0.
$$

The slack is $s=-Dx$. The representation uses at most two contributions per pair, plus at most two per threshold for the slack. In particular, the number of matrix entries is linear in the number of observations times deadlines. Sorting adds a log factor. This describes assembly, without a linear-time claim for solving the LP.

For a nonnegative vector of threshold prices $\lambda$, add $\lambda^\top Dx$ to the unnormalized objective and minimize over the box. The contribution of each group becomes $\min(c_G,(D^\top\lambda)_G)$. The feasible set contains the zero vector and is compact, so finite linear programming duality gives

$$
Mb=\max_{\lambda\ge0}\sum_G\min\{c_G,(D^\top\lambda)_G\}.
$$

At an optimum a column priced strictly above cost must be discarded, and one priced strictly below cost must be retained. Partial retention is possible at equality. Prices can be placed only at tight inequalities. These statements also handle groups helping at some thresholds while hurting at others. A group can have a negative contribution to the dual sum.

The equality-constrained minimization of $-c^\top x$ uses solver multipliers $y$ with $B^\top y\le0$. Undo objective scaling and set $\lambda=-B^\top y$. Then $D^\top\lambda=-E^\top y$. We project small numerical nonmonotonicities of $y$ into the nondecreasing, nonpositive cone in each block and recompute the bound from that price. We also measure the maximum positive retained demand as a fraction of total observation weight. The checks recompute both quantities on explicitly constructed threshold rows without using the difference representation.

## The price of keeping rows together

The following lower bounds use the **same** denominator throughout.

1. Take the positive part of total additional shortfall below $T$, after summing signed shortfall differences over deadlines and rows.
2. Integrate the positive part of the signed demand $D_{tz}\mathbf 1$ over $z<T$, then sum over time. This is exact if one can discard portions of each harmful interval independently at each level. The minimum local deletion has weight equal to the excess of harmful over helpful movement. Keeping all other portions attains it.
3. Permit one fraction per row and deadline. Solve one LP for each time and sum the unnormalized objectives.
4. Require a common fraction for a recording's entire path.
5. Require a common fraction for a whole sequence.

The first is bounded by the second by subadditivity of the positive part. The second is bounded by the third because any interval removal creates a feasible pointwise repair with no more than its full cost. The last inequalities follow by nesting. They can all be strict.

* One upward move from 1 to 2 and a downward move from 4 to 3 have zero net shortfall and positive pointwise violation equal to half the movement.
* With a good move from 1 to 2 and a bad move from 3 to 1, level-by-level removal costs 1/3. Whole-interval removal costs 2/3.
* A single row with an upward move at the first deadline and a downward move of the same length at the second costs 1/2 under separate trimming and 1 under linked trimming.
* Consider three records moving down by one on the same interval, each on a different pair of the three deadlines, plus one moving up by one at all three. Keeping the helpful record and half of each harmful one discards 3/9. Summing the three pair inequalities proves optimality. Keeping only whole records discards 4/9, while linking all four into a single group requires giving up everything.

## Whole records change the problem

**One deadline.** For separate observations, write retained mass as $v_i=w_i x_i$. Each column is a block of consecutive ones or its negative between two ordered endpoints. Alternating signs on any ordered subset of rows bounds the signed column sums by one in absolute value. This is the total-unimodularity criterion. Adding individual upper and lower bounds preserves it. Integer $w_i$ thus permit an optimum with integer **mass** retained. For unit weights this is a whole-record solution. Weight two may still be cut in half. Arbitrary pre-tied groups can destroy the interval structure. See the standard [interval scheduling argument](https://sites.math.washington.edu/~vinzant/teaching/409/DisOpt409-Spring2024.pdf#page=71).

**Two deadlines.** Maximum independent set for unit intervals on two tracks with the representation given is hard. The relevant constructions are discussed in [Scheduling Split Intervals](https://epubs.siam.org/doi/10.1137/S0097539703437843) and [the account of hardness for two tracks](https://www.sciencedirect.com/science/article/pii/S0166218X19304834). For each represented vertex put a **downward** movement over its unit interval on each track. Introduce one always-beneficial record moving upward across the extent of each track. Retaining this record can only help and strictly increases retained cost. Each track now allows at most one retained downward movement at any point. Thus feasible whole records correspond exactly to an independent set. Every vertex has cost two and the supply path is fixed, so the lost cost is twice the number of omitted vertices. Closed intervals on the input side can be uniformly lengthened by a positive rational smaller than any positive gap to turn endpoint intersections into overlaps, then rescaled to length one. The reduction preserves polynomial encoding length. This proves NP-hardness even with unit observation weights. A binary certificate is directly verifiable for rational data.

**Three deadlines.** A second proof reduces [three-dimensional matching](https://www2.seas.gwu.edu/~simhaweb/champalg/tsp/papers/KarpOriginal.pdf) to the same question. Allocate a disjoint unit interval to each distinct coordinate value on its own track. Give each triple the three downward movements at its coordinates. One upward supply record covers all coordinates on all tracks. Feasible selected triples do not repeat a coordinate. Discarded cost is three times the number of omitted triples. This proof needs only integer endpoints.

## A sharp gap with just nine equally weighted recordings

The LP can keep almost all of the value when **every** binary solution loses almost all of it. This can happen at two deadlines, with all forecasts below $T$ and no differences in observation weights. The supremum of the absolute gap of the normalized discarded costs is one. There is no finite upper bound on their ratio in general.

Take two copies of four records $a_i,b_i,s_i,x_i$ and a ninth record $y$. Use $\epsilon$ in $(0,1/4]$. Let the same symbols denote retention fractions.

* At the first deadline use two separate intervals of length $\epsilon$. On interval $i$ make $a_i,b_i$ harmful and $s_i$ helpful. On a third disjoint interval of the same length make $x_1,x_2$ helpful and $y$ harmful. This gives $a_i+b_i\le s_i$ and $y\le x_1+x_2$.
* At the second deadline allocate two disjoint adjacent intervals of length $\epsilon$ to each copy. Let $x_i$ move down across both while $a_i,b_i$ move up on the respective halves. Thus $x_i\le a_i$ and $x_i\le b_i$. Give $y$ an additional helpful motion of length one in a disjoint interval. Unspecified movements are zero. One can use $T=3$.

All helpful-only $s_i$ can be set to one. Each pair has $a_i+b_i\le1$, so $x_i\le1/2$. Fractional retention $a_i=b_i=x_i=1/2$ and $y=1$ attains every upper bound on the retained cost of these parts. Each pair loses $2\epsilon$ and each $x_i$ loses $3\epsilon/2$. For whole records both $x_i$ must vanish, forcing $y=0$. Retaining one of each pair is optimal. Consequently

$$
b_{\rm fraction}=\frac{7\epsilon}{1+17\epsilon},\qquad
b_{\rm whole}=\frac{1+11\epsilon}{1+17\epsilon}.
$$

The difference tends to one. The long helpful movement is essential in this example. It is charged even though it was harmless, because selecting the same record also selects its short harmful movement on the first track. This is a reason to avoid interpreting the fractional solution as evidence that a comparably good **subset** of events exists.

## Verification and prior work

* [1,200 dense comparisons](../results/trim_checks/verification.csv) include 790 exhaustive binary enumerations. The largest absolute difference between the sparse objective and an independently calculated primal or dual value was $2.99\times10^{-14}$. Maximum positive demand divided by observation weight was below $8\times10^{-17}$. The whole-record restriction increased loss in 134 enumerated cases. These are designed tests rather than frequencies estimated for a population.
* [Two-track and matching checks](../results/trim_checks/reductions.csv) include 200 random instances on two tracks and all 255 nonempty subsets of a two-by-two-by-two triple set. We enumerated both ways, directly from the conflicts and directly from the threshold inequalities. All objectives agreed within the declared tolerance. [Eleven nine-record cases](../results/trim_checks/gap.csv) match the formula above, reaching a normalized difference of 0.999999999988 at $\epsilon=2^{-40}$.
* Existing work treats [contamination and separate trimmings](https://arxiv.org/abs/1412.1920), [partial dominance via optimal transport](https://www.sciencedirect.com/science/article/pii/S0167637720300948), [empirical likelihood for paired dominance](https://www.dept.aueb.gr/sites/default/files/econ/WP%2010_2026_Arvanitis_McGee_Post.pdf) and [optimization based on trimmed distributions](https://link.springer.com/article/10.1007/s10107-021-01724-0). Reweighting, threshold comparisons, stochastic orders, sparse interval matrices and LP duality have extensive precedents. The narrower proposed contribution concerns **one** deletion fraction on both sides of a paired comparison across multiple deadlines, charged in full movement units, with the two-deadline gap under those constraints. This search cannot establish priority.

Run the checks with `python -m experiments.trim_checks` and `python -m experiments.trim_gap` from the research directory. The LP uses floating-point optimization. The construction and the bounds above do not depend on its numerical output.
