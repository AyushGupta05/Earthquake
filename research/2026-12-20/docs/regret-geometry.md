# A finite optimization for the price of order under any given norm

[Question](protocol-239.md) · [Known bounds within this study](regret-repair.md) · [Symmetric case](regret-symmetric.md)

Fix a coordinatewise nondecreasing norm N on nonnegative vectors in dimension n. Use quantile loss with a fixed $\tau=b$, $a=1-b$ and any normalization exponent allowed in [P234](regret-order.md). For each possible forecast problem measure the least factor that lets us keep the whole decision menu nondecreasing as the relative price of high labels increases. Take the worst such problem, the laws, common price schedules and menu size all unrestricted. Call this factor $C(N)$.

The following proposed formula removes the probabilities, pricing rules, quantile, normalization and number of queries from the problem. For nonzero $u,v\ge0$ take
\[
 0<t<1,\qquad s_i\in[\min(0,v_i-u_i),\max(0,v_i-u_i)] .
\]
Then
\[
 C(N)=\sup_{u,v,s,t}
 \min\left\{\frac{N(u+(1-t)s)}{N(u)},\frac{N(v-ts)}{N(v)}\right\}. \tag{1}
\]
It suffices to use **two schedules**, with one arbitrarily small price increase at one threshold, and at most **three atoms per law**. An affine change of coordinates places all labels and reports in any given nontrivial compact interval. The same factor thus also describes an ordered family implemented by one proxy distribution with a choice among ties, for finite menus of labels priced by such schedules. [P234's representation](regret-proxy.md) permits additional supporting labels for the proxy.

## Upper bound

At a conflicting pair, take the notation from [the pair comparison](regret-repair.md#two-inequalities-at-a-common-report). The two vectors at an interior report are X and Y. If $X_i>u_i$, put $s_i=(X_i-u_i)/(1-t)$. Then $0<s_i\le v_i-u_i$ and $Y_i\le v_i-ts_i$. If $Y_i>v_i$, put $s_i=-(Y_i-v_i)/t$. Then $v_i-u_i\le s_i<0$ and $X_i\le u_i+(1-t)s_i$. Otherwise set $s_i=0$. These cases are disjoint by the first inequality in that comparison. Coordinate monotonicity of N proves the bound on the smaller relative objective at every differentiability point. Pass to the equalizing point by continuity. Zero optima and ordering over the entire price set follow as in P237.

## Lower bound with a single high price

Given $u,v,s,t$, it suffices to obtain on $0\le x\le1$ the following limiting regret functions for each coordinate i, using **the same** two price schedules:
\[
 R_{0i}(x)\longrightarrow u_i+(1-x)s_i,\qquad
 R_{1i}(x)\longrightarrow v_i-x s_i. \tag{2}
\]
For a ratio in (1) strictly greater than one, at x equal to t the first objective is then strictly larger than at 1, and the second strictly larger than at 0. For any ordered pair, either its first report is at most t or its second is at least t. By convexity the corresponding cost cannot be smaller than at t. Comparing to the two **feasible** reports 1 and 0 gives the claimed lower bound as a limit. We need not assume the minima occur at those particular reports. A factor of one is immediate.

Rescale $u,v,s$ together to have $|s_i|<\min(a,b)/2$. Drop the subscript i. Give all labels unit cost initially. Raise the cost on labels at or above a fixed threshold T greater than 1 to $1+\epsilon$. Choose T above every finite $1+u/s$ from the first case below. Total weights approach one, so it suffices to check the raw limits. For raw quantile loss the slope away from labels is mass to the left minus b times total mass, using the priced masses.

* **Positive s.** Put masses $b-s,s,a$ at $0,r=1+u/s,H$ with $H=T+1+(v-u-s)/(\epsilon ab)$. At the first prices the slope between 0 and r is $-s$ and beyond r up to H it is zero. Thus regret is $s(r-x)$. Raising the price adds $-\epsilon ab$ to the slope up to H, giving extra regret $\epsilon ab(H-x)$ on the unit interval. This tends to $v-u-s$.
* **Negative s.** Put $d=-s$, $r=-v/d$, $\eta=\epsilon b(a-d)/(1+\epsilon b)$ and $D=1+(u-v-d)/\eta$. Give labels $r-D,r,T+1$ masses $b+\eta,d,a-d-\eta$. Before the increase, slopes between consecutive atoms are $\eta$ and $d+\eta$. After it they are 0 and d. The regrets on the unit interval are $\eta D+(d+\eta)(x-r)$ and $d(x-r)$. They have precisely the limits in (2).
* **Zero s.** Put $\eta=\epsilon ab/2$, $\gamma=\epsilon b(a-\eta)-\eta>0$ for small $\epsilon$. Set masses $b+\eta,a-\eta$ at $-D,H$ with $D=1+u/\eta$, $H=T+1+v/\gamma$. The initial positive slope is $\eta$ and the later negative slope is $-\gamma$. Regrets $\eta(x+D)$ and $\gamma(H-x)$ converge uniformly to u and v respectively.

All masses and spacings are valid for sufficiently small $\epsilon$. The nonnegativity of $v-u-s$ and $u-v-d$ in their respective cases is exactly the constraint on s. The possible large distances can be compressed together after constructing each problem. Compression makes the absolute losses small and preserves relative factors. This completes (1).

## Dimension three and a sharper bound when only one coordinate rises

The worst factor over all admissible norms is 1 in one and two coordinates, **4/3** in three, and 3/2 in every higher dimension. P234 proves the first case. P237 proves the bound and gives a four-coordinate example, extendible by zero regret coordinates on the unit interval.

For three, a positive gap in (1) requires both signs in s. By exchanging u and v, reversing s and replacing t with $1-t$, assume only one coordinate i has $v_i>u_i$. Write $s_i=h(v_i-u_i)$ where $0<h\le1$ and $U=N(u),V=N(v)$. We have the coordinatewise inequalities
\[
 u+(1-t)s\le u+(1-t)h v,\qquad
 v-ts\le(1-th)v+t u.
\]
For the second, at i use $h u_i\le u_i$. Elsewhere $-s_j\le u_j-v_j$. Thus with $z=hV/U$, the two relative increases are at most $(1-t)z$ and $th(1-z)/z$. A positive common gap needs $0<z<1$. Replacing h by one and optimizing t gives $z(1-z)/(1-z+z^2)\le1/3$. This argument works in any dimension whenever only one coordinate increases or only one decreases between the two scaled endpoint vectors.

To attain the limit use $N(A,B,E)=|B|+\max(|A|,|E|)$ and
\[
 u=(1,0,1),\quad v=(0,1/2,0),\quad s=(-1,1/2,0),\quad t=1/3.
\]
Both ratios in (1) are $4/3$. The realization above gives actual three-law problems. The norm treats B differently from the other two. For the sum of the worst two of three the [sharper constant is 8/7](regret-repair.md).

## A certified grid approximation for polyhedral norms

Suppose $N(z)=\max_{p\in P} p\cdot z$ for nonnegative z and P a finite set of nonnegative vectors. Fix t and a target $\rho>1$. For each assignment of signs of $v_i-u_i$ and each $p,q\in P$, seek nonnegative u,v,U,V and signed s satisfying the coordinate constraints and
\[
 U+V=1,\qquad r\cdot u\le U,\quad r\cdot v\le V\quad(r\in P),
\]
\[
 p\cdot(u+(1-t)s)\ge\rho U,\qquad q\cdot(v-ts)\ge\rho V .
\]
These are linear feasibility programs. Neither U nor V can be zero in a feasible solution at $\rho>1$. Any slack in a norm bound only tightens the ratio test. Conversely normalize any candidate by $N(u)+N(v)$ and take active p and q. Thus a finite search with bisection works. This can be expensive as dimension grows.

A grid containing 0 and 1 with maximum spacing h loses at most **h/2** in the factor. For any interior choice with both ratios above one, take supporting rows p and q at its two numerators. Their fixed linear lower estimates for the ratios have slopes $-A=-p\cdot s/U$ and $B=-q\cdot s/V$, where now U and V are the actual norms. Positivity of both increases implies $A,B>0$. Also $A\le V/U$, $B\le U/V$ by the coordinate constraints. If the nearest surrounding grid points are at distances a and b, one can lose at most $\min(Ba,Ab)\le\sqrt{ab}\le h/2$ by using the better one. The endpoints contribute a trivial factor of one. This argument also applies to a general norm using nonnegative supporting vectors.

The exact linear feasibility statement and grid error are mathematical bounds. Numerical linear programs solved with tolerances do not by themselves certify a sharp value.
