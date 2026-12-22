# Which mixture curves can come from one pair of loss distributions?

[Audit problem](shortfall-library.md) · [Plan](protocol-253.md) · [Worst-case query counts](shortfall-complexity.md)

Fix the fraction p of losses averaged in the upper tail. Two populations are mixed with shares $1-s$ and s. How restrictive is it for all points on an expected shortfall curve to come from the **same two bounded loss laws**?

The optimized reference in the [library calculation](shortfall-library.md) can change actions with s. For one fixed action, concavity and the slope restrictions from supporting lines are insufficient. We propose an exact test. Beyond those shape checks, it involves evaluating the curve at a single point determined by its endpoints and endpoint slopes, in either orientation.

## Characterization

Take $0<p<1$ and a loss range $[0,H]$ with $0<H<\infty$. At $p=1$ the possible curves are exactly the affine functions in this range. For smaller p all affine functions in this range are possible too, using losses equal to H with probabilities $pf(0)/H,pf(1)/H$ and zero otherwise.

For a nonaffine curve require concavity, values in $[0,H]$ and finite one-sided endpoint derivatives. Let $\mu=-f''$ be its nonnegative curvature measure on $(0,1)$, in the distributional sense. For a polygon the masses are its drops in slope. Define
\[
 \begin{array}{rlrl}
 a&=f(0),& b&=f(1),\\
 u&=b-f'_-(1)=a+\int c\,d\mu,&
 v&=a+f'_+(0)=b+\int (1-c)\,d\mu,\\
 q&=\min(u,b),& r&=(1-p)/p.
 \end{array}
\]
Thus u is the height of the last supporting line at zero, and v that of the first at one. Test this orientation and, if needed, repeat for $f(1-s)$. Require $u\le H$ and
\[
 M=\begin{cases}
 1 & u\le b,\\
 (H-u)/(H-b)& u>b
 \end{cases}
 \quad\text{strictly positive},\qquad c_*=\frac{M}{M+r}.
\]
Here $c_*$ is the pivot for this orientation. The following two tests are equivalent.
\[
 \boxed{\quad \int \max\{c/M,(1-c)/r\}\,d\mu(c)\le q.\quad}                 \tag{1}
\]
\[
 \boxed{\quad f(c_*)\ge H(1-c_*/p)+c_*v.\quad}                                \tag{2}
\]
**Theorem.** A nonaffine curve satisfying the initial shape requirements is realizable by a single pair of loss distributions if and only if one of the two orientations passes.

To see the equivalence, use the integral identity for a concave curve
\[
 f(s)=(1-s)a+sb+\int[\min(s,c)-sc]\,d\mu(c).
\]
It follows by matching endpoints and second derivatives. Subtract the minimum of the two integrands from their sum to express the maximum in (1). The minimum is $(1/M+1/r)[\min(c_*,c)-c_*c]$. Multiplying (1) by $Mr$ now gives
\[
 (M+r) f(c_*)\ge r u + Mv - Mr q.
\]
Finally $u-Mq=H(1-M)$ in both branches. This yields (2).

## Why the cost in (1) is necessary

Write $S_i(t)=P(X_i>t)$ for the two survival functions. The curve is the integral from zero to H of
\[
 \min\{1,[(1-s)S_0(t)+s S_1(t)]/p\}.
\]
All component slopes are bounded in absolute value by $1/p$. The integrand can have curvature only where one survival probability is strictly below p and the other strictly above. Monotonicity in t forces a single orientation throughout. After exchanging the populations if necessary, take this strip to be $S_0<p<S_1$. Up to interval boundaries, below the strip the integrand is 1, and above it both probabilities are at most p and the integrand is affine. Equalities at p cause no problem.

Inside the strip put $x=1-S_0/p$, $y=S_1/p-1$. The first variable is nondecreasing, the second nonincreasing, with $0<x\le1$ and $0<y\le r$. Write $d=x+y$ and $c=x/d$. Then the contribution per unit length is
\[
                    1-x+d\min(s,c).
\]
Thus $\mu$ is the image of $d\,dt$ under the location c. Let Q be the upper end of the strip. From the contributions at zero and one we get
\[
 u=Q+\int_Q^H S_0(t)/p\,dt,\qquad b=Q+\int_Q^H S_1(t)/p\,dt.
\]
It follows that $Q\le q$ and $u\le H$. If $u>b$, every x in the strip is at most $(H-u)/(H-Q)\le (H-u)/(H-b)$ by monotonicity. Otherwise $x\le1$ suffices. Hence $M>0$ and the left side of (1) is the integral of $\max(x/M,y/r)$ on the strip. This is at most its length and so at most q.

## Constructing the two laws

Write $w(c)=\max(c/M,(1-c)/r)$ and $I=\int w\,d\mu$. Reserve the interval $[q-I,q]$ on the loss axis. Traverse this strip from left to right with c in increasing order, giving c length measure $w(c)d\mu(c)$. More formally push forward Lebesgue measure on that interval by the increasing quantile of this measure. Set
\[
 x=\frac{c}{w(c)},\qquad y=\frac{1-c}{w(c)},\qquad
 S_0=p(1-x),\qquad S_1=p(1+y).
\]
The two survival functions are nonincreasing on the strip since x increases weakly and y decreases weakly. Their ranges lie in $[p(1-M),p]$ and $[p,1]$. Before the strip take both survival functions to be one. After it, when $q<H$, set
\[
 S_0=p\,\frac{u-q}{H-q},\qquad S_1=p\,\frac{b-q}{H-q}.
\]
The first is at most $p(1-M)$ and the second at most p. Extend each function by zero at and above H and choose right-continuous versions. These are valid survival functions including any mass at zero. The resulting integral has the desired curvature and the original endpoints. This proves sufficiency for atomic and continuous laws alike.

## A finite interpolation test

Suppose we are given ordered samples including 0 and 1. Check their range and nonincreasing secant slopes. Affine samples pass. Otherwise let d and e be the first and last secant slopes and put
\[
 u_0=\max(b,b-e),\qquad v_0=a+d .
\]
Use $u_0$ in the definitions of M and $c_*$ to obtain $M_0,c_0$. Reject this orientation if $u_0>H$ or $M_0\le0$. Define
\[
 h_0=H(1-c_0/p)+c_0 v_0.
\]
Check $v_0\le b/p$. Insert the point at $c_0$ with height the **larger** of $h_0$ and the current polygon value there. If the point is already sampled its observed value must be preserved. Require that the resulting polygon still lies in $[0,H]$, is concave, and has first slope at most d and last slope at least $b-u_0$. These latter slope checks matter when the extra point would be in the first or last interval.

**Claim.** This test, tried in both orientations, is exact. An interpolating pair, if any exists, can be constructed with at most one extra interior knot in its mixture curve.

For necessity take any realizing f in its correct orientation. Then $v\ge v_0$ and $u\ge b-e$, so $M_0\ge M$ even if $u<b$. Inequality (2) and the final supporting line, evaluated at the pivot, imply $v\le b+r u$ when $u\le b$ and $v\le b/p$ otherwise. Thus $v\le b/p$ in both cases. In particular the right side of (2), treated as an affine function of the argument, stays below f from $c_*$ to 1 by concavity. At $c_0\ge c_*$ we may also lower v to $v_0$. Hence $f(c_0)\ge h_0$. Lowering the inserted height to the specified one while staying above the chord preserves concavity of the polygon through the observations.

It remains to check the first and last slopes. At the original pivot the first supporting line lies above the right side of (2). This is equivalent to $M\ge1-a/H$. Therefore $M_0\ge1-a/H$, which yields $a+c_0 d\ge h_0$. The last admissible line $(1-c_0)u_0+c_0 b$ is at least $h_0$ by $v_0\le b/p$. Both lines dominate the sample polygon. Thus neither endpoint slope check can fail.

For sufficiency the new polygon has $v'=v_0$ and $u'\le u_0$. Its pivot is at or to the right of $c_0$. The required affine lower bound holds at $c_0$ by construction and at 1 by $v_0\le b/p$. It holds between them by concavity. Apply the characterization to this polygon.

## What this means for queries

For any realizable f, its straight-line interpolation on **any** grid containing the endpoints and its own pivot $c_*$ is realizable by one pair. Indeed the interpolant has $v'\le v$, $u'\le u$ and $M'\ge M$. The affine lower bound for $v'$ holds at $c_*$ and at 1. This covers its actual pivot. An affine interpolant needs no test.

Consequently the [library lower bound](shortfall-library.md#theorem-3-optimal-value-queries-on-a-line) for a length tolerance is within **one query** for a single reference. Let $N$ be the fewest queries, endpoints included, that give chord error at most $\epsilon$ for the candidate. Querying this grid works for a single reference. On any adaptive strategy's path with replies identical to the candidate, insert the known candidate pivot into the resulting grid. The new interpolant is a valid single-pair reference matching every reply. Fewer than $N-1$ queries leave an undetectable error larger than $\epsilon$. The argument concerns the ambiguity **on this one edge**, with exact value replies. If the pivot is mandatory the chord criterion is exact on grids subject to that requirement.

It is unsafe to omit the pivot from the proof. Let the first loss always be zero and the second always H. Then $f(s)=H\min(s/p,1)$. Query 0, some $t\in(0,p)$ and 1. The first answer forces the first loss to be zero. The second answer is $tH/p$, which forces the second loss to have mean H and hence be constant H. There is no ambiguity for a single pair, although the chord over $[t,1]$ has a positive gap. An optimized library can realize that chord.

## Relation to other representations

The curvature representation used above is standard. In particular [Reid and Williamson](https://www.jmlr.org/papers/v12/reid11a.html) give integral representations for binary risk curves. [Tselishchev](https://arxiv.org/abs/1910.00640) establishes mixture concavity of expected shortfall. Our proposed additional condition comes from coupling the two *monotone survival functions on the same loss axis*. It depends on the finite loss bound. The argument should not be used with an estimated maximum unless that bound is part of the specified comparison model.
