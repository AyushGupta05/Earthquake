# From a pointwise floor to the actual average high-label objective

26 December 2026 · [Normalization and sharp floor result](direction-floor.md) · [Investigation plan](direction-localization-plan.md)

The preceding result might look overly conservative. The user only wants lower **average** high MAE. Here is a precise sense in which a uniform lower bound on movement is sometimes unavoidable, and an optimization for when it is avoidable. The restriction is on what is known about a predictor. This is a proposed result requiring independent priority and proof review.

## Summary information

The allowed change is $d u$ for $u\in[0,1]$, where $0\le d\le(T-b)_+$ can be any fixed input-dependent limit. The normalized weighted law, residual $Z$, old clipped suggestion $V$ and loss change $L(v,z)=|v-z|-z$ are as in the [first result](direction-floor.md). The marginal law of $(Z,J)$ is fixed, where $J=1\{Y\ge T\}$ and $J=1$ implies $Z=1$ under the weighted law. The only extra information is $-\mathbb E L(V,Z)\ge S$. Use the supplied lower bound $S$ here even when the constant-action baseline is better. The promise is an inequality. Exact knowledge of a bad score could rule out some pairings. Define

$$
p=\mathbb E J,\quad m=\mathbb E Z,\quad N=m-p,\quad
e=(S-N)_+/p .
$$

Assume $p>0$ and $S\le m$. For $p=0$ the actions cannot help high cases. A decision rule acts on the normalized suggestion alone, conditional on any grouping fixed in advance. We want the greatest robust conditional movement $\inf\mathbb E[q(V)\mid J=1]$ under the weighted law while requiring $\sup\mathbb E L(q(V),Z)\le B$. Both extrema range over **all** pairings satisfying the summaries. They can be attained by different pairings. A movement guarantee $r$ saves at least $r E[d\mid Y\ge T]$ of high MAE in original units. To compete with a stronger high reference, subtract the gap to that reference. $B=0$ is the original ordinary cap against $b$ and $B<0$ demands additional improvement.

## Why rare gains can be unidentified

Non-high labels can supply at most $N$ of the normalized saving since $-L(v,z)\le z$. On a high label the saving is $v$. Therefore the set of possible conditional distributions of the high suggestions is **exactly** all distributions on $[0,1]$ of mean at least $e$. Necessity follows from the inequality. For sufficiency generate the proposed distribution on high labels and assign $V=Z$ on every other label.

When $S\le N$ we have $e=0$. In particular the high suggestions can all occur at any value of $V$. For a continuous converter the worst average movement is exactly $\min_v q(v)$. Equation (1) of the [floor result](direction-floor.md) then solves the original robust average problem. This is a statement about an unknown pairing. Even very strong realized tail improvements can coexist with almost no certified improvement from these summaries.

When $S>N$ some of the ordinary saving has to come from high cases. $q(V)=V$ alone then guarantees $e$ of the available weighted movement whenever $-S\le B$. This is one reason to record how much of the ordinary gain could have come from non-high cases, rather than only its magnitude.

## An exact reduction to four scalars

For continuous $q:[0,1]\to[0,1]$ and $0\le e<1$ the optimal robust average fraction is the following maximum whenever the constraints are feasible.
$$
\begin{aligned}
\max\quad &a+c e\\
\text{subject to}\quad &0\le c\le l\le1,\quad 0\le k\le a,\quad
 a+c\le k+l\le1,\\
&-\ lS+\mathbb E_\mu\max\{-k,\ k-2(1-l)Z,\ a+(c+l-2)Z\}\le B .
\end{aligned} \tag{4}
$$
Here $\mu$ is the marginal law of $Z$. Issue $q(v)=\max(k+lv,a+cv)$. For a finite empirical $\mu$, one epigraph variable and three inequalities per distinct residual make (4) a linear program. Only the four displayed scalars determine deployment. If $e=1$ then $S=m$ forces $V=Z$ almost surely. The identity is optimal for every feasible cap $B\ge-m$, and a lower cap is impossible.

### Sufficiency

The proposed rule lies in $[0,1]$ and is at least $a+cv$, so its worst average movement is at least $a+ce$. Since $L(v,z)\ge-v,v-2z,-z$, we have
$$
L(q(v),z)-lL(v,z)\le
\max\{-k,\ k-2(1-l)z,\ a+(c+l-2)z\}.
$$
For the third term maximize $a+cv-2z-lL(v,z)$ over $v$. The maximum is at $v=z$ because $0\le c\le l$. Integrating proves ordinary feasibility. The feasible scalar set is compact when nonempty.

### Necessity

Let a continuous rule $q$ be feasible. The worst high movement is
$$
\min_{\nu:\int v\,d\nu\ge e}\int q(v)\,d\nu
=\max_{c\ge0}\left\{ce+\min_v[q(v)-cv]\right\}.
$$
This is the lower convex hull of the graph with a one-sided mean constraint. A supporting line suffices by separation. A maximizer exists for $e<1$ since the expression is bounded above by $1-c(1-e)$. Write $a=\min_v(q(v)-cv)$. Thus $a+cv\le q(v)$, $a+c\le1$. At this stage $a$ may be negative.

For the ordinary comparison use compactness and a single moment constraint. Given any joint law of $(Z,V)$ with marginal $\mu$, draw $J$ conditionally on $Z$ from the fixed joint marginal. Thus $J$ imposes no extra constraint on the ordinary comparison. With $S<m$ the coupling $V=Z$ gives strict feasibility of the moment constraint. The upper boundary of the compact convex set of attainable pairs of mean losses has a supporting multiplier $l\ge0$, giving
$$
\sup\mathbb E L(q(V),Z)=\min_{l\ge0}
\{-lS+\mathbb E_\mu\phi_l(Z)\},\qquad
\phi_l(z)=\max_v[L(q(v),z)-lL(v,z)] .
$$
For a fixed multiplier the pointwise maximum can be integrated, for example by approximating the maximization with finer finite grids and using uniform continuity. The objective grows at least as $l(m-S)-1$ so the minimum exists. Choose a minimizing $l$.

Suppose first $0\le l\le1$. Write $\phi=\phi_l$. For all $x,z$,
$$
\phi(x)+\phi(z)\ge-2(1-l)\min(x,z).
$$
Indeed for the smaller endpoint use $q(v)-2\min(x,z)$, for the other use $-q(v)$ and take $v$ between the endpoints. The sum of old losses there equals $-2\min(x,z)$. In particular $\min\phi\ge -(1-l)$. If $k_0=\max(0,-\min\phi)$ then $0\le k_0\le1-l$ and
$$
\phi(z)\ge\max\{-k_0,\ k_0-2(1-l)z\}.
$$
Using $q(v)\ge a+cv$ at $v=z$ and $v=1$ further gives
$$
\phi(z)\ge\max\{a+(c+l-2)z,\ a+c-l-2(1-l)z\}.
$$
Set $k=\max(k_0,a+c-l)$. This preserves the displayed lower bounds needed in (4), with $k\le1-l$. If $a\ge k$, then $c\le l$ already. Otherwise replace $(a,c)$ by $(k,l)$. This line dominates the former at both endpoints. Its third bound duplicates the second one. The scalar objective has not decreased and ordinary cost has not increased.

If $l>1$, using $v=z$ gives
$$
\phi_l(z)\ge(l-1)z+\max\{0,a+(c-1)z\}.
$$
The excess contribution $(l-1)(m-S)$ is nonnegative. Set the new $l=1,k=0$. If $a\ge0$ we have $c\le1$ and (4) is feasible. Otherwise the identity line dominates $a+cv$ and its cost bound is $-S$. In all cases (4) matches or improves the original guarantee. Together with sufficiency this proves optimality. Independent randomization conditional on $V$ cannot improve it, since conditional averaging preserves the high objective and convexity can only reduce ordinary cost.

## Example where average and uniform protection diverge

Take mass 0.9 at zero and 0.1 at one, all ones high. Suppose a normalized saving of 0.05 is known. The best uniform floor at zero extra cost is $1/17$. In contrast, $e=1/2$ and $q(v)=(1+16v)/17$ guarantees high movement of at least $9/17$. Its ordinary cost is at most $C(1)/17-16(0.05)/17=0$ by convexity. For sharpness put $V=0$ at every zero and split the high mass equally between zero and one suggestions. Then $0.85 q(0)\le0.05 q(1)$ is necessary, so the average high movement is at most $9/17$. The difference comes entirely from the ordinary saving revealing something about high suggestions.

## Grouping and distribution shift

For prespecified strata $g$ let $D_g=E[d1_g]$, with their own $\mu_g,p_g,S_g$. Assume these summaries and weights are valid for the target and that **all separate couplings are allowed simultaneously**. Separate conditional rules use the same reduction. Maximize $\sum_g D_g p_g(a_g+c_ge_g)$ and cap the sum of ordinary expressions weighted by $D_g$ in original units. Groups without high mass contribute zero objective and may simply use the better of their auxiliary forecast and a minimizing constant for the best robust ordinary saving. A group with $S_g=m_g$ can use its identity action. The reduction is sharp because each adversary may choose a distinct coupling in each group for each comparison. Sharing parameters or imposing cross-group restrictions can make this construction conservative.

If the same candidate clears the ordinary and high requirements in every named environment, the signed numerator argument preserves them under mixtures, including changes in prevalence induced by those mixtures. This assumes the same available information and appropriate within-environment sampling. Unknown performance on new instruments, labels or geography is outside those assumptions. Similarly, the worst-case high numerator divided by a high prevalence from a different population is not covered.

The theorem gives a concrete learning problem. Design **few** strata from independent training features that concentrate high-label movement, then check on fresh groups whether each summary is estimable. A prospective experiment must compare with simply testing the original paired predictions on those same groups. If the complete joint data are available, throwing away their dependence often costs power.

## Wider application of the first theorem

The uniform-floor result (1) extends to an arbitrary random convex loss curve $L_0(u)$ on $[0,1]$ with $L_0(0)=0$ and all slopes in $[1-r,1]$ for a known $r>1$. Assume bounded one-sided slopes including the relevant endpoints. Suppose only its **mean curve** $C$ and a lower bound $-E L_0(V)\ge S$ on the mean saving of a supplied decision $V$ are known. As in (1), below the best constant saving we can ignore the supplied decision. Exact knowledge of a strictly worse saving could instead reveal negative association. Use a right-continuous version of $(1-L'_{0,+}(x))/r$ on $[0,1)$ as a conditional survival and set it to zero at one. Integration gives
$$
L_0(u)=E[L_r(u,Z)\mid L_0],\qquad
L_r(u,z)=u-r\min(u,z).
$$
Here the auxiliary random $Z$ is drawn conditionally independently of $V$ given the entire curve. Its marginal survival is $H=(1-C'_+)/r$. This representation covers non-smooth convex losses. It includes the check loss at quantile level $1-1/r$, up to scaling and centering.

In (1) replace $A_h$ by $\min((r-1)H,(rH-h)_+)$, take $S_0=\int(rH-1)_+$, and use crossings at $h$ and $h/r$. The converter has the same form. Indeed (2) uses the three terms
$$
-(r-1)k,\quad k-r(1-\lambda)z,\quad \rho-[r-\lambda(r-1)]z .
$$
Their maximum in the middle regime equals $\rho-\lambda\min(z,a)-r(1-\lambda)\min(z,c)$. Use $S=rM(c)-M(a)-(c-a)h$. For equality couple endpoints with survivals $A_h/(r-1)$ and $rH-A_h$. The former is smaller since $A_h\le(r-1)H$. Both are valid since the slope of $A_h$ as a function of $H$ is between zero and $r$. Put probabilities $(r-1)/r$ and $1/r$ on the lower and upper endpoints. The conditional loss is minimized on the entire interval, the initial expected saving is $(r-1)E U=S$, and a floor above the upper endpoint costs its overrun. This proves the same sharp result for the full random-curve ambiguity class, which includes these extremal curves. For a smaller known parametric family of loss curves only the upper guarantee is automatic. This generalization concerns (1). The average-high reduction (4) above was derived for the original absolute loss.
