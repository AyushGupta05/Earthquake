# How far backwards can a forecast go?

[Question](protocol-236.md) · [Model and notation](regret-order.md) · [Classification proof](regret-converse.md)

Take n plausible distributions for one scalar label. Each has its own optimal report. Penalize a common report by its **k largest excess losses**, giving them equal weight. Use the same quantile and label prices in every scenario, with any allowed normalization from [P234](regret-order.md). If the relative cost of higher labels rises, how far **down** can a minimizing report move?

## A proposed sharp answer

Measure the drop as a fraction of the width of the allowed label interval. Follow either the smallest optimizer consistently or the largest optimizer consistently. The table gives the supremum of the positive part of the drop over all scenarios and increasing price ratios.

| Excesses averaged | Largest possible fraction |
|---|---:|
| Worst one, or all n | 0 |
| Worst two, $n\ge3$ | **1/2** |
| Worst k, $3\le k<n$ | **1** |

The lower bounds require only **three possible labels**, the same for all scenarios. They hold for arbitrarily small upward changes in a single relative price with an interior cutoff. The support locations can be chosen on the given interval, with the step between the two lower labels. For a prescribed fixed cutoff see the qualification on rescaling below. The relevant notion of uncertainty here includes distributions with probability close to the point of indifference between very different optimal reports. We do not assume a density lower bound. Individual scenario regrets may be multiplied by different fixed positive constants in the upper bounds. No such multipliers are needed for the lower bounds.

There is a contrasting result when the scenarios lie on a single line of probabilities. For exponents $0\le\alpha\le1$ and equal individual scales, **any** convex ordered weighted average of the regrets preserves the order. This includes every row in the table. The restriction concerns the distributions, not the number of models.

## Proof of the half-range bound

Rescale the outcomes to $[0,1]$. Suppose a drop occurs, with old optimal report to the right of the new one. Choose interior points $y<x$ strictly between the two reported optima. We first assume the old objective has strictly negative derivative at x and the new one has strictly positive derivative at y. A tie issue is addressed below. Use differentiability points of all individual and aggregate functions. Such points have full measure.

Take one active pair of largest regrets at each point. Every active pair gives the same derivative there. In the old pair at x pick an index j with negative derivative $-B$ and in the new pair at y pick an index i with positive derivative A. Both A and B are strictly positive. By convexity and the common scale inequality $D_{\rm new}(z)\le c(z)D_{\rm old}(z)$ of [P234](regret-order.md), for $y\le z\le x$,
\[
 D_{i,\rm old}(z)\ge A/c(z)>0,\qquad
 D_{j,\rm new}(z)\le -B c(z)<0
\]
almost everywhere. The indices are distinct. The old regret of j at x is at most $(1-x)B$, using a tangent at x and the distance to its optimum. The new regret of i at y is at most $yA$ by the reflected argument.

* **If i is in the old pair**, its old derivative at x is strictly smaller than B. If j is in the new pair, $A>-D_{j,\rm new}(y)$. Both inclusions cannot hold. Indeed $A\le c(y)D_{i,\rm old}(y)<c(y)B\le -D_{j,\rm new}(y)$. Thus j is excluded from the new pair. Its new regret at y cannot exceed that of i. Throughout $[y,x]$ its new derivative is at most $-Bc(y)<-A$. Its new regret at y exceeds $(x-y)A$. Consequently $x-y<y$ and the drop between the two interior points is below one half.
* **If j is in the new pair**, reflect outcomes and interchange price schedules to get $x-y<1-x$. The same conclusion follows.
* **If both are excluded from the opposite pairs**, compare regrets at x and y and integrate the two displayed bounds. This gives
\[
 A\int_y^x c(z)^{-1}dz\le (1-x)B,\qquad
 B\int_y^x c(z)dz\le yA .
\]
By Cauchy–Schwarz, $(x-y)^2\le y(1-x)$. In this case $x-y\le1/3$.

For a possible flat minimum, use the leftmost optimizer at both prices first. The old derivative is strictly negative at x. The new derivative at y need only be **nonnegative**. If its active pair has a positive derivative component, the argument still works with the one non-strict inequality $A\ge -D_{j,\rm new}(y)$ if j is active. If neither component is positive, both must be zero, so both regrets are zero. That would force every new regret to vanish, impossible since the new derivative of j is strictly negative. Let x tend to the old optimizer and y to the new. The rightmost convention follows by reflection. Selecting different ends of a tie without a fixed convention can itself cause a drop.

## The lower bounds

Use labels $-d,0,1$. Work with all prices equal to one at first. For any small positive s we can realize regret $s x$ on $[0,1]$ by assigning probability $b+s$ to zero and the rest to one, where b is the chosen quantile. Call this a left scenario. A right scenario with probability $b-s$ at zero has regret $s(1-x)$. A special scenario with probability $b+s$ at $-d$ and the rest at one has regret $s(x+d)$.

Reduce the price only at $-d$ by multiplying by
\[
 1-\frac{s}{a(b+s)},\qquad a=1-b,
\]
using s from the special scenario. Its derivative between its atoms now vanishes, so its regret becomes **zero throughout**. The other scenarios have not changed. This is equivalent, up to a common objective factor, to raising the relative price of all nonnegative labels. Use an arbitrary common small positive scale $\epsilon$ for the slopes in the following constructions. It makes all probabilities valid, and makes the price change arbitrarily small. Extra scenarios, when needed, place probability b at zero and a at one, giving zero regret on the unit interval.

### Worst two

Take $0<\delta<1/4$ and $d=2\delta/(1-2\delta)$. Use a right scenario of slope magnitude $(1-\delta)\epsilon$, a left one with slope $\epsilon$, and a special one with slope $(1-2\delta)\epsilon$. The special regret is no smaller than the left regret on $[0,1]$. Hence the sum of the two largest is the special regret plus the maximum of the left and right. It strictly decreases then strictly increases, attaining its minimum at
\[
 x=\frac{1-\delta}{2-\delta}.
\]
After the price change we sum just the left and right, and the slope is positive. The new minimum is at zero. On the part below zero all nonspecial scenarios improve as we move right toward zero. Convexity gives global optimality in the first problem as well. The fractional decrease is $x/(1+d)$ and tends to one half.

### Worst three or more, excluding at least one

Take $0<\delta,\eta<1/4$ and $d=2\delta/(1-\delta)$. Use the following four slopes, all in units of $\epsilon$.

| Scenario | Slope on the unit interval before the change |
|---|---:|
| Right | −1 |
| First left | $1-\eta$ |
| Second left | $\eta(1+\delta)$ |
| Special | $\eta(1-\delta)$ |

The special regret dominates the second left regret on the unit interval. The first left also dominates the second. The three largest therefore sum to the first left plus the special plus the larger of the right and the second left. This sum is strictly decreasing up to
\[
 x=\frac{1}{1+\eta(1+\delta)}
\]
and strictly increasing after that. When the special regret vanishes, the three remaining regrets sum to an increasing function and the optimum moves to zero. Again points below zero cannot improve the new optimum.

To cover general $3\le k<n$ use **k−2 copies of the first left law**, each with slope $(1-\eta)/(k-2)$ in the same units. For every fixed k choose $\eta$ small enough that each copy dominates the second left law. There are now $k+1$ active candidates. Add zero-regret laws to reach n. The same calculation applies. Taking both parameters to zero gives $x/(1+d)\to1$. A larger decrease is impossible. The P234 sufficiency proof supplies the zero cases.

**Location of the cutoff.** The fractional limits use the full label interval with a cutoff between the smallest two labels. If the cutoff is fixed in advance strictly inside a prescribed outcome interval, an affine placement of the three atoms always produces a reversal over the stated fraction of the **occupied support span**. To use the full interval one must also be able to put the cutoff sufficiently near its edge. The global sharp constants take a supremum over schedules, including cutoff location. The examples have no positive uniform margin of strict optimality as the price change tends to zero.

## Why one line of models behaves differently

Let the scenarios be $(1-\theta_i)P+\theta_i Q$ with $0\le\theta_i\le1$. Give each the same scale and use a nonincreasing nonnegative sequence of weights on the sorted regrets, largest first and with at least one strictly positive coefficient. Work at a common differentiability point x. If the old aggregate derivative is negative, a negative component must remain negative at the new prices. To obtain a nonnegative new aggregate derivative, we would also need a positive new component, which must already have been positive before. Otherwise the only weighted terms would make the new derivative strictly negative, since positive regret at a differentiability point requires a nonzero derivative.

With opposite signs at both prices, orient the line so that positive derivatives come first in $\theta$. This orientation is common by persistence of the indicated two components and affinity of the **unnormalized** slopes. At fixed x, the possible savings by moving left and by moving right are separately convex in $\theta$ under raw costs. Each is a supremum of linear comparisons in the probability law, including zero. The saving for moving left therefore decreases strictly on its positive part toward the zero set on the right, and the reverse holds for moving right. For normalization by total weight, the same conclusion follows by using the mixing proportion of the two normalized laws. This is an increasing reparameterization of $\theta$. For intermediate exponents take the geometric interpolation of these two savings. Thus the order among positive components and the order among negative components cannot change while they remain on their respective sides.

A component that remains positive can only move down the regret ranking. It keeps its place relative to positive components, including those which have switched side because these were later in line. Negative components can overtake it by (4) in P234, but the opposite crossing cannot occur. Likewise a component that was negative can only move up, since it precedes newly negative terms in the ordering of negative regrets. At ties between opposite signs place the positive terms first at the old price and last at the new price. Repeated identical scenarios can use the same tie order. These choices also work for the derivative comparison, and at a differentiability point all active orderings give the same aggregate derivative.

Consequently every persistent positive term receives weakly less weight and every persistent negative term weakly more. Any change of sign is favorable. By the common-scale derivative bound the new aggregate derivative is at most c(x) times the original negative derivative. Reflection proves the other endpoint. This proves the claim, including arbitrarily many intermediate mixtures. It applies to the **model line** used by P235. It does not require the component forecasts to be ordered in the same direction as the mixing proportion at every price.

## Three labels suffice for the norm converse

In [step 3 of the classification proof](regret-converse.md#3-an-elementary-experiment-that-isolates-two-marginal-costs), choose the two derivatives of opposite signs with $d_i>0$, $d_j<0$, swapping names if necessary. Set $A=r_i/d_i$, $B=r_j/(-d_j)$. Both designated scenarios can use the same two labels $-A,B$ with probabilities $b+d_i,b+d_j$ at the lower atom respectively.

Choose $\eta>0$ small and a distant third label $-D<-A$. In each remaining scenario h set
\[
 z_h=\frac{r_h-A\eta ab}{D-A+A\eta a},\qquad
 d_h=\eta a(b+z_h).
\]
Give the three ordered atoms masses $b+z_h,d_h-z_h,1-b-d_h$. These are valid since for small $\eta$ and sufficiently large D we have $0<z_h<\eta ab/(1-\eta a)$ for all the finitely many h. The regret at zero is $(D-A)z_h+A d_h=r_h$ and its slope there is $d_h$, which tends uniformly to zero. Multiplying the price at $-D$ by $1-\eta$ makes every such slope zero, with zero regret in a neighborhood of the report. This gives exactly the gradient comparison needed in that proof. Therefore three labels suffice to force the power-norm conclusion for all n. With two labels all distributions lie on one line. At raw or probability-normalized costs the ordered weighted averages above then demonstrate why that is insufficient for $n\ge3$.

## A negative exponent can break the line result

The lower endpoint zero for the line guarantee is sharp. For **any** $t=-\alpha>0$ consider the worst two regrets of three laws $P,(P+Q)/2,Q$. Use labels $-D,-1,L$, with $D>1$, $L>0$. Pick z positive and small. Set $d=az/2$ and $e=2d z^t$. Initially take the price at the lowest atom to be
\[
 w=\frac{bz+\delta}{1-az+\delta}
\]
and one elsewhere. Use sufficiently small $0<\delta<d$. Specify
\[
 P=(1-az+\delta,\ d-\delta,\ az-d),\qquad Q=(0,b-e,a+e).
\]
The total weights are z and one. At zero the unnormalized derivatives are d for P and −e for Q, and $(d-e)/2$ for their midpoint M. After applying the scenario scales $Z^t$, the slopes for P and M satisfy
\[
 z^t d=e/2< e < H=((1+z)/2)^t(d-e)/2
\]
for sufficiently small z. The minimizers of P, M and Q are respectively $-D,-1,L$ since $\delta<b$. At zero their regrets are $z^t[d+(D-1)\delta],H,eL$. Choose D and L so that both outside regrets strictly exceed H. The original objective has strictly negative derivative.

Now multiply w by $1-\delta/[a(bz+\delta)]$. This makes the P derivative between the lower two labels zero. Its new regret and derivative at zero both equal $(z-\delta/a)^t(d-\delta)<e$. M still has optimum −1, with regret and derivative tending to H as $\delta$ decreases to zero. Q is unchanged. For small enough $\delta$ the new active pair is M and Q with strictly positive total derivative. The construction is consistent since the choice of D does not affect these new derivatives or regrets. It gives a strict reversal with collinear laws and just one change of relative price. This behavior does not contradict the power-norm characterization, since the sum of the worst two of three is outside that class.

For **two labels** and the allowed negative exponents the order among the component slopes is preserved. At an interior report let p be the probability of the lower atom with prices u there and v at the upper one. The slope is $Z^t[apu-b(1-p)v]$. Its derivative in p is $Z^t[u(a+t\mu)+v(b-t\mu)]$, with $\mu\in[-b,a]$ the probability-normalized slope. The derivative is nonnegative for $0\le t\le\min(a/b,b/a)$. All regrets of one sign multiply the absolute slopes by the same distance to the corresponding endpoint. Hence the same within-sign ranking argument proves order for the two-label setting throughout (1).
