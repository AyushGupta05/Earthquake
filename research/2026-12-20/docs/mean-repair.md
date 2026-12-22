# An exact adjustment when a forecast implies negative error

[Initial method](threshold-means.md) · [Scope](protocol-271.md) · [Implementation](../experiments/mean_repair.cpp) · [Independent programs](../experiments/repair_checks.py) · [Checks](../results/mean_repair/linear.csv)

A forecast can give a reasonable mean, exceedance probability and estimated excess magnitude at each cutoff while their combination implies a negative expected absolute error. The first [station test](protocol-269.md) exhibited this on GEOFON. We would like a single law that explains all these expectations, without sacrificing the stability of the decision.

Here is a proposed exact formula for the joint adjustment of a **convex** stop-loss curve and one probability. It takes linear time on an ordered grid. The preliminary conversion of independent regressions to that convex reference is a separate step. We claim no exact projection of an arbitrary raw regression vector onto the joint set.

## Representation

Let $x_0<\cdots<x_n$ include an interior threshold $T=x_c$. On this support let $m$ be the specified mean and $G_i=E[(Y-x_i)_+]$. Write $B_i=(m-x_i)_+$. A valid curve is convex on the grid, dominates $B$ and equals it at both endpoints. Indeed its interval survivals $(G_i-G_{i+1})/(x_{i+1}-x_i)$ are then decreasing in the weak sense and between zero and one. Successive drops, extending the survivals by one on the left and zero on the right, give the masses of a law with this mean.

A high probability $p$ is compatible if
$$
                         G_i\ge G_c-p(x_i-T)\quad\text{for every }i .
$$
The slope condition puts $p$ between the adjacent survivals. Split any mass at $T$ to fill the difference between the left survival and $p$ on the low side, and between $p$ and the right survival on the high side. These are two distinct tagged outcomes at the same magnitude. They give the exact costs on the grid of actions. The low tag at $T$ represents a **limit** from below. A differentiable distribution avoids this issue. For an actual catalogue restricted to a fixed discrete support with an inclusive threshold, a low tag at $T$ is inadmissible. Our class includes the closure for continuous magnitudes. It does not enforce that stricter discrete constraint.

The ordinary and high-contribution absolute errors at $x_i$ are now $2G_i+x_i-m$ and $2G_{\max(i,c)}-G_c+|x_i-T|p$. Both are nonnegative. Repeated abscissas are merged, using the smaller input value, and restored on output.

## The optimization problem

From estimates of the expected positive parts, clip at each node between $B_i$ and the chord connecting the fixed endpoints. Take the greatest convex minorant, denoted $F$. This gives a valid reference because $B$ is convex. Let $p_0$ be the original probability and $W=2F_c+T-m$ be the implied expected distance to the threshold. A small $W$ means a probability error should matter less locally.

Find a compatible pair $(G,p)$ minimizing

$$
        \max\{\max_i |G_i-F_i|,\ W|p-p_0|\}.
$$

The reference mean remains exact. The optimum also describes the smallest tolerance containing any common law under this metric. We will produce both the pointwise smallest and pointwise largest compatible curves at that tolerance, attained simultaneously across all nodes.

## Formula and proof

Let $q_i=1$ on interior nodes and zero at endpoints, $d_i=x_i-T$. For $i\ne c$ compute

$$
 a_i=\frac{F_c-F_i-p_0d_i}{|d_i|+(1+q_i)W},
 \qquad
 b_i=\frac{B_c-F_i-p_0d_i}{|d_i|+q_i W}.
$$

Take $\gamma$ to be the maximum of zero and all these numbers. If it is positive, pick any attaining index $j$ and set $p=p_0+\operatorname{sign}(d_j)\gamma$. Otherwise keep $p=p_0$. The optimum is **$\delta=W\gamma$**.

To see this, suppose a candidate tolerance is $z$. Define the permitted high and low edges $U_i=F_i+q_i z$ and $L_i=\max(B_i,F_i-z)$. For a fixed $p$, a compatible curve exists exactly when

$$
                         L_c-p d_i\le U_i\quad\text{for all }i .
$$

Necessity follows from the supporting line. For sufficiency use $G_i^-=\max(L_i,L_c-pd_i)$. This is a maximum of convex functions, lies in the tube, has the correct endpoints and touches the line at the cutoff.

For $W>0$, each constraint requires $p$ to move by at most $z/W$ while satisfying two linear inequalities. In particular it requires $z/W\ge a_i,b_i$. These individual lower bounds suffice jointly. At $z=0$ the constraints on $p$ alone already have a common feasible value, any negated subgradient of $F$ at $T$. All positive violations at $p_0$ must therefore point in the same direction. Moving by the largest required fraction $\gamma$ never passes that common feasible interval. Substitution verifies both inequalities at $z=W\gamma$. A positive maximum forces equality in the displacement constraint, so the stated $p$ is unique. For $W=0$ the reference law is concentrated at $T$ and all tag splits are compatible.

At the optimal $p$ and $\delta$, the formula for $G^-$ is pointwise smallest because every admissible curve dominates $L$ and that supporting line. For the largest curve, set
$$
                 v=\min_i (U_i+p d_i)
$$
and replace only $U_c$ by $v$. Every admissible height at $c$ is at most $v$. Take the greatest convex minorant of the modified $U$. It dominates $G^-$, and the line of slope $-p$ through $(T,v)$ lies below it, so it touches that line. This gives $G^+$, the largest feasible curve. The two hull passes use a stack on ordered points. Each point enters once and can be removed once. All other work is linear. Any fixed convex blend of the two curves is also feasible.

## Stability after the correction

Suppose the raw mean error is at most $\epsilon$, the stop-loss error at most $B\epsilon$ and the probability error multiplied by the **true** expected distance $H$ at most $A\epsilon$, as in [the reduction](threshold-means.md). Take $B\ge1$. Both clipping bounds change by at most $\epsilon$. A greatest convex minorant is monotone and commutes with adding a constant, so the preliminary $F$ still differs from the true grid values by at most $B\epsilon$. Thus $|W-H|\le(2B+1)\epsilon$.

There exists a comparison law with the fitted mean and with stop-loss error at most $\epsilon$. Move the true law toward a point mass at the appropriate support endpoint by just enough to fix its mean. The expected absolute displacement is exactly the mean change. Its probability shift multiplied by $H$ is at most $2\epsilon$. For a move to the lower endpoint $l$, use $P(Y\ge T)H\le2(EY-l)$, from $H\le(EY-l)+(T-l)$ and $P(Y\ge T)(T-l)\le EY-l$. The upper endpoint follows by reflection. No move is needed for coincident means.

This law shows $\delta\le(A+2B+3)\epsilon$. The recovered curve is within $B\epsilon+\delta$ of truth. Its probability error multiplied by $H$ is at most $(A+2B+1)\epsilon+\delta$. The argument comparing actions in Theorem 2 then gives linear regret for bounded downstream premiums, independent of grid spacing. The constants are conservative. For continuous labels this statement concerns the finite action grid. A denser set of actions or a separate approximation argument is needed for unrestricted actions.

## What the checks establish

Across 768 small problems we solved 2,304 linear programs over the probabilities of the actual grid outcomes plus a second tagged copy of $T$. The first program minimized the adjustment. Two more at the optimal tolerance minimized and maximized the sum of call values. We checked every node against the two proposed extremal curves. Maximum discrepancies were $8.94\times10^{-16}$ in the optimal radius and $1.58\times10^{-14}$ in the curve values. The first lower hull matched exhaustive chord enumeration within $4.45\times10^{-16}$. These tests cover the stated projection, with no claim about the accuracy of the resulting point forecasts.

~~~sh
python -m experiments.mean_repair
python -m experiments.repair_checks
~~~

## Precedents

[Durfee et al.](https://arxiv.org/abs/1905.02149) already give efficient algorithms for error tubes with first- and second-order shape constraints, including an exact linear-time special case for ordinary unweighted convex regression. [Cohen, Reisinger and Wang](https://arxiv.org/abs/2008.09454) study repair of inconsistent option prices by linear programming. Both a probability and an expected positive part appear in the joint set analyzed by [Zhuang](https://arxiv.org/abs/2607.25353), where closure matters for discontinuous payoffs. We do not claim priority for the convexity conditions, the finite mass representation, the supporting-line identity or the idea of probability repair. The candidate contribution is the closed-form joint minimum **around an already convex reference with a separate noisy probability**, the simultaneous extremal curves and the effect on regret in the weighted-mean reduction. This still requires independent prior-art and proof review.
