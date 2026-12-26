# What does a monotone forecast cost?

[Question fixed before computation](protocol-237.md) · [Model](regret-order.md) · [Sizes of reversals](regret-reversals.md)

Suppose a forecaster offers a menu of numbers for the same signal. One report corresponds to equal costs, the others to progressively larger relative costs for high labels. The independently robust decisions may move **down** when those costs rise. How much of their robustness must we give up to rule this out?

For the sum of the worst two of three scenario regrets, an ordered menu always exists within **8/7** of the minimum at every price. No smaller constant works universally. A movement arbitrarily close to half the label range is possible in this case, so the location of the selected prediction and the cost of repairing the entire menu are quite different questions.

## Proposed sharp bounds

Use [P234](regret-order.md) with any fixed quantile, any allowed power normalization and an arbitrary fixed coordinatewise nondecreasing norm N on nonnegative regrets. Fix the laws across the menu. The prices are totally ordered and every later-to-earlier weight ratio is nondecreasing in the label. Let $F_j(x)=N(R_j(x))$, $m_j=\min_x F_j(x)$. For a factor $\rho$ require a nondecreasing selection $x_j$ with
\[
 F_j(x_j)\le \rho m_j \quad\text{for every }j.
\]
At an optimum of zero this requires zero regret. A compact real interval of possible reports is assumed throughout.

* Uniformly over all the norms and all finite dimensions the sharp factor is **3/2**. A norm on four coordinates already needs this factor in the limit.
* For the sum of the largest k of n regrets, $1\le k\le n$, put $d=\min(n-k,k-1)$. The sharp factor is
\[
 \boxed{\displaystyle 1+\frac{d}{k+1+2\sqrt{k(d+1)}} .}
\]
It also holds for averages of those k entries, and for arbitrary fixed positive scenario multipliers. Sharpness is over unrestricted laws, with equal multipliers already sufficient. The endpoints $k=1,n$ require no repair. At $n\ge 2k-1$ the factor is $1+(k-1)/(3k+1)$, approaching $4/3$.
* Both bounds include arbitrary ordered price sets, even infinite ones. The lower bounds use two prices, one label cutoff, a price ratio arbitrarily close to one, and two-point laws. They concern **model regret**. They provide no guarantee on true forecast error.

## Pairwise feasibility and the exact instance factor

At factor $\rho\ge1$, each allowed set is a nonempty closed interval $[a_j,b_j]$. Feasibility is equivalent to $a_i\le b_j$ for every $i\le j$. Indeed $x_j=\sup_{i\le j}a_i$ works and is the smallest feasible rule. The largest rule is $\inf_{i\ge j} b_i$. Thus the optimal factor is the supremum of two-price factors, counting singletons as one. The supremum works, since each pair's optimum is attained on a compact set.

If consistent choices of two separate optima are already ordered, the pair's factor is one. Otherwise take an earlier optimum r above a later optimum l. For any ordered pair of proposed reports, there is a common report in $[l,r]$ doing at least as well on both objectives. Project both reports to $[l,r]$, then use any point between the projections. Convexity ensures the first objective is nonincreasing and the second nondecreasing on this interval. When both minima are positive, equalize $F_0(x)/m_0$ and $F_1(x)/m_1$ by continuity. This minimizes their maximum, even if there are flat pieces. A finite menu can therefore be solved by one-dimensional searches over conflicting pairs or one search for a feasible factor with a running maximum of left endpoints.

## Two inequalities at a common report

Put $x=l+t(r-l)$, $0<t<1$. Work first at a point where all individual losses are differentiable. Use the [common-scale comparison](regret-order.md#a-local-derivative-inequality) with $c=c(x)>0$. For law i write
\[
 u_i=R_{0i}(r),\quad X_i=R_{0i}(x),\qquad
 v_i=R_{1i}(l)/c,\quad Y_i=R_{1i}(x)/c .
\]
Division by c leaves the later relative objective unchanged. Fixed scenario multipliers can be included in these entries. Write $p_i$ for the earlier derivative at x and $q_i$ for the later one divided by c. We have $q_i\le p_i$. Convexity gives
\[
 (X_i-u_i)/(1-t)\le -(r-l)p_i,\qquad
 (Y_i-v_i)/t\le(r-l)q_i .
\]
In particular
\[
 t(X_i-u_i)+(1-t)(Y_i-v_i)\le0. \tag{1}
\]
If $X_i>u_i$, then $p_i<0$ and $Y_i\ge X_i$ by the inequality for savings from moving right. If $Y_i>v_i$, then $q_i>0$ and $X_i\ge Y_i$ by the inequality for savings from moving left. Inserting these comparisons into (1) gives
\[
 X_i\le u_i+(1-t)(v_i-u_i)_+,\qquad
 Y_i\le v_i+t(u_i-v_i)_+ . \tag{2}
\]

Put $U=N(u),V=N(v)$. By monotonicity and the triangle inequality
\[
 N(X)-U\le (1-t)V,\qquad N(Y)-V\le tU .
\]
If $m_0=0$, the second inequality gives $F_1(x)=m_1$ at a dense set of interior points, hence at r. If $m_1=0$, use the first inequality and l. Otherwise the product of the two relative increases is at most $t(1-t)\le1/4$. The relative objectives are continuous in x even if the common scale jumps, so the product bound holds at the equalizer. This proves the general $3/2$ guarantee.

## Why a sum of the k largest is easier to repair

Let I and J be sets of the k largest entries of X and Y, using the same index priority to break ties. Write $u(S)=\sum_{i\in S}u_i$ and similarly for the other vectors. It suffices to bound
\[
 \delta=\min\{N(X)/U,N(Y)/V\}-1
\]
when positive, at the differentiability points above. Continuity will extend the bound to the equalizer.

We cannot have both $i\in I\setminus J$ with $X_i>u_i$ and $j\in J\setminus I$ with $Y_j>v_j$. That would imply $Y_i\ge X_i\ge X_j\ge Y_j\ge Y_i$, inconsistent with the fixed tie order. Interchange the two sides and replace t by $1-t$ if necessary. We can assume **no increase on the later side outside the intersection**, meaning $Y_j\le v_j$ on $J\setminus I$.

Let $C=I\cap J$, $D=\{i\in I\setminus J:X_i>u_i\}$. Since $Y(J)>V\ge v(J)$ we have $z=(Y(C)-v(C))/t>0$. Thus C is nonempty. By (1), $X(C)-u(C)\le-(1-t)z$. From (2) we need
\[
 s=v(D)-u(D)\ge [X(D)-u(D)]/(1-t)>z .
\]
Consequently $1\le e=|D|\le d$. This already rules out a positive gap when $d=0$.

Divide every entry by s, continuing to use the same symbols, so $s=1$. Let $h=V-v(J)\ge0$. The two increases obey
\[
 \delta U\le(1-t)(1-z),\qquad \delta V\le tz-h,\qquad 0\le h<z<1 . \tag{3}
\]

Two costs of excluding D must be counted.

1. Since $v(D)\ge1$ and D is outside J, replacing the e smallest entries in J by D shows their sum is at least $1-h$. Hence $V\ge k(1-h)/e+h$.
2. Replacing any one entry in J by the largest entry of D shows that every $v_j$ on J is at least $1/e-h$. On the nonempty set $G=\{i\in C:Y_i>v_i\}$, (2) gives $u(G)-v(G)\ge z$. Thus $U\ge u(G)\ge z+\max(0,1/e-h)$.

Using the weaker bound $U\ge z+1/e-h$ and eliminating t in (3) yields
\[
 \delta\le\frac{(z-h)(1-z)}{z(z+1/e-h)+(1-z)[k(1-h)/e+h]} .
\]
At fixed z the right side decreases in h. Indeed writing the denominator as $D_0-hM$ gives $D_0-zM=z/e+(1-z)^2k/e+z(1-z)>0$. Set $h=0$. With $q=z/(1-z)$ the reciprocal of the resulting bound is
\[
 (1+1/e)q+(k+1)/e+k/(e q).
\]
It is smallest at $q=\sqrt{k/(e+1)}$. The bound increases with e and gives the claimed factor at $e=d$.

## Sharp example for the sum of the k largest

Suppose $d>0$, set $q=\sqrt{k/(d+1)}$, $z=q/(1+q)$. As in P234 write $a=1-\tau$, $b=\tau$. Choose a fixed small $\lambda>0$. All initial prices are one. Increase the price above 1 by $1+\epsilon$. The following laws realize the indicated regrets on $[0,1]$.

* Take d copies with atoms 0 and 1 and lower probability $b-\lambda/d$. Each regret is $\lambda(1-x)/d$ at either price.
* Take one law with atoms $-1/(dz)$ and 1 and lower probability $b+\lambda z$. Its regret is $\lambda(1/d+zx)$ at either price.
* Take $k-1$ copies with atoms 0 and H and lower probability b. The old regret vanishes. Put $\sigma=\epsilon ab(1+\epsilon a)^{-\alpha}$ and $H=\lambda/(d\sigma)>1$. Each new regret is $\lambda/d-\sigma x$.
* Use any remaining laws with atoms 0 and 1 and lower probability b. Their regrets vanish on the unit interval.

At report 1 the earlier sum is $\lambda(z+1/d)$. At report 0 the later sum is $\lambda k/d$. These are upper bounds on the two separate minima. For **all** reports x the earlier sum is at least $\lambda[1+1/d-(1-z)x]$, by using the first two groups, which together contain at most k entries. The later sum is at least $\lambda[k/d+zx]-(k-1)\sigma x$ by using the second and third groups. The affine bounds extend from the unit interval by convexity of the individual regrets.

For any ordered pair the earlier decreasing lower bound and later increasing lower bound therefore force relative excess at least the value where the two normalized lines cross, minus one. As $\epsilon\downarrow0$ this is the common value of
\[
 (1-z)(1-x)/(z+1/d),\qquad dzx/k
\]
at their intersection. Its reciprocal is exactly the expression above minimized at q with $e=d$. This proves sharpness. Affinely compress all labels and reports to fit any nondegenerate compact interval. Relative losses are unchanged.

## Sharp example for a general norm

Use four coordinates A, B, E, F and $N(r)=\max(|r_B|+|r_E|,|r_A|+|r_F|)$. At both prices use laws on 0 and 1 with lower probabilities $b+\lambda$ and $b-\lambda$ for A and B. On $[0,1]$ their regrets are $\lambda x$ and $\lambda(1-x)$. Set $H=\lambda/(\epsilon ab)>1$. E and F both use atoms $-H,H$, with lower probabilities $b(1+\epsilon)/(1+\epsilon b)$ and b respectively. Raise only the high price, as before.

At the earlier prices E has regret $\epsilon ab(x+H)/(1+\epsilon b)$ and F has zero. At the later prices E has zero and F has regret $\epsilon ab(H-x)(1+\epsilon a)^{-\alpha}$. Divide all costs by $\lambda$. At the separate reports 1 and 0 the two objectives tend to one. The affine global lower bounds from B plus E and A plus F converge in coefficients to $2-x$ and $1+x$. For sufficiently small $\epsilon$ the first is decreasing and the second increasing. Their intersection forces a factor tending to $3/2$ for any ordered pair. This norm is asymmetric between groups of coordinates. The example does not settle the sharp uniform factor over all permutation-invariant norms.
