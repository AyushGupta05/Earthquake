# Equal treatment of scenarios does not give the smaller bound

[Question](protocol-238.md) · [General bound and the special case of a top-k sum](regret-repair.md) · [Fixed dimension](regret-geometry.md)

Averaging the worst k regrets cannot require more than a factor of $4/3$ to issue an ordered menu. A nonnegative weighted sum of those averages may require **3/2**. This holds even with permutation symmetry, equal scenario multipliers, the same four possible labels for all laws together, and a single arbitrarily small cost increase. The number of laws grows in the example.

## One large weight and a block of small ones

For integer $m\ge2$ let $K=m^2$ and use $2K+2$ laws. Write $S_K$ for the sum of the K largest absolute entries. Use
\[
 N(r)=\max_i|r_i|+\frac{1}{m} S_K(r).
\]
This is a norm, permutation invariant and coordinatewise nondecreasing on nonnegative vectors. A common rescaling makes the rank weights sum to one if desired.

On $[0,1]$ take the following limiting regrets. All entries have been divided by the same positive constant.

| Type | Count | Earlier | Later |
|---|---:|---:|---:|
| A | K | $x/m$ | $x/m$ |
| B | 1 | $1-x$ | $1-x$ |
| E | K | $1/m$ | 0 |
| F | 1 | 0 | 1 |

At x equal to 1 the earlier cost is $1+1/m$. At zero the later cost is $1+2/m$. At a common point x the earlier cost is at least B plus all the E terms divided by m, or $2-x$. The later cost is at least F plus all the A terms divided by m, or $1+x$. At $x=1/2$ both are at least $3/2$. For sufficiently large m, convexity makes one of these lower bounds at $1/2$ apply to any ordered pair. Either the earlier report is at or below $1/2$ or the later is at or above $1/2$. Thus a factor at least $(3/2)/(1+2/m)$ is necessary in the limit. Let m increase and apply the general upper bound. Strictly positive and strictly decreasing rank weights can approximate this example by continuity for each fixed m.

### Actual two-point laws

Write $a=1-\tau$, $b=\tau$ and choose $0<\lambda<\min(a,b)$. Take all initial prices one and raise only the price at the largest label to $1+\epsilon$. Set
\[
 D=\lambda/(m\epsilon ab),\qquad H=\lambda/(\epsilon ab)>1 .
\]
The A and B laws put masses $b+\lambda/m$ and $b-\lambda$ respectively at 0, the rest at 1. The E and F laws have masses $b(1+\epsilon)/(1+\epsilon b)$ and b at $-D$, the rest at H. Divide all regrets by $\lambda$. On the unit interval E has original cost $\epsilon ab(x+D)/[\lambda(1+\epsilon b)]$ and later cost zero. F has original cost zero and later cost $\epsilon ab(H-x)(1+\epsilon a)^{-\alpha}/\lambda$. The other entries match the table exactly. First let $\epsilon$ shrink at fixed m, then increase m. As elsewhere, rescale to any fixed outcome interval. No variation in the individual multipliers was needed.

These are **two scales of rank weights**, not just one top-k rule. A lower bound for a sum of objectives need not equal a convex combination of the separate lower bounds. As with the other examples the result concerns worst-case ratios under the model laws, with small absolute risks possible.

## Must the implementing proxy be a mixture of the original scenarios?

No. Consider two deterministic labels, 0 and 1, with the worst of their two raw absolute regrets. The report at price k on the high label is $k/(1+k)$. Any one mixture law on these two points has its weighted median at an endpoint except at a single indifference price. Take two prices $1-\epsilon$ and $1+\epsilon$ for $0<\epsilon<1$. At least one report must be 0 or 1. Their risk ratios at price k are $1+k$ and $1+1/k$ respectively. Even allowing a different choice within each tied median interval, the worst ratio over these two prices is therefore at least $2-\epsilon$. It is attained by tying at the larger price and reporting zero at the lower. A general proxy on additional labels can implement both optima [exactly](regret-proxy.md). The $3/2$ order result alone does not imply even that factor for implementation by one fixed mixture of the original scenarios.
