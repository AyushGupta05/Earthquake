# If two further evaluations remain, where should the first one go?

[Design](protocol-232.md) · [One fixed batch](report-grid.md) · [Switch representation](report-batches.md)

Günter Rote's [paper on the Sandwich algorithm](https://page.mi.fu-berlin.de/rote/Papers/pdf/The%2Bconvergence%2Brate%2Bof%2Bthe%2BSandwich%2Balgorithm%2Bfor%2Bapproximating%2Bconvex%2Bfunctions.pdf) asks, on page 19 of the paper, how to partition an interval to minimize worst-case error given the starting information and a fixed number of further evaluations. It explicitly mentions a symmetric start with **two** evaluations remaining. The following is a proposed solution of this case, and a recursion for finite horizons. I have not established priority.

## Result

Suppose a convex function is known at both ends of an interval of width w, with a supporting line at each end. The endpoint slopes differ by m and the supports intersect at the interval's midpoint. At each new point observe the value and a supporting slope. Measure error by the largest vertical distance from the chordal upper bound to the pointwise maximum of the supporting lines. With two sequential queries, deterministic minimax play has the following form when $mw>0$.

* Place the first at about **.343142751** of the interval, or its reflection **.656857249**. These are the only two optimal positions.
* On receiving the response, evaluate next in the child with the larger current vertical gap. Use the optimal one-query position for that child.
* The worst final error is about **.0463375284 times mw**. A midpoint first gives $.0625mw$. Fixing both queries before seeing either response gives about $.0596219723mw$. These are three different information restrictions.

For comparison, in two-risk minimization consider the **negative** of the optimal weighted cost as the convex function. A returned risk pair gives a support and its slope. The vertical gap at termination is the worst weighted loss under all completions consistent with the answers. This is also the worst simultaneous error of reusing two reports for a comparator. An ideal training oracle gives more information than a small sample of noisy estimates.

## Budget variables and independent intervals

Use the concave sign convention for the rest of this note. Subtract the chord on one interval and rescale positions to $[0,1]$. The adjacent supports meet at z and their slopes differ by mw in the rescaled coordinates. Define $A=mwz$ and $B=mw(1-z)$. The maximum current gap is
\[
 S_0(A,B)=\frac{AB}{A+B}.
\]
Define this as zero if both vanish. The variable A is the total distance-weighted mass of slope drops measured from the **left** end and B the same from the **right** end. The [switch construction](report-batches.md) realizes every split of a nonnegative measure with these two moments, with the corresponding values and supporting slopes. Only the aggregate mass and mean in a child affect its fitted endpoint information. If one moment vanishes the child can be ignored.

At $0<x<1$ the possible pairs of child budgets $(u,l)$ on the left and $(r,v)$ on the right satisfy
\[
 \begin{split}
 (1-x)A&=(1-x)u+r+xv,\\
 x B&=(1-x)u+l+xv,
 \qquad u,l,r,v\ge0 .
 \end{split}\tag{1}
\]
Indeed the masses on the children in the rescaled parent are $(u+l)/x$ and $(r+v)/(1-x)$. A switch at x may split its mass between the children. Conversely put each child mass at its specified centroid. Every feasible response can be represented this way, and all subsequent completions in separate children are independent once the response has been given. Global consistency follows from decreasing supporting slopes. An interior derivative jump can use any intermediate support.

These calculations permit endpoint atoms. If the true one-sided derivatives are required at the original endpoints, take suprema. Positive-mass cells with centroids strictly inside can realize their moments with switches strictly inside. Boundary splits are approached by mixing in arbitrarily little of a continuous strictly positive density with the same parent mean. For a given interior parent mean such a density exists, for example by exponential tilting of the uniform. This keeps both parent moments and gives both child centroids in their interiors. Continuity of the continuation values justifies taking the limit, including if a child loses all mass. No continuity of the querying strategy is needed.

### More than one live interval

Write $S_k(A,B)$ for the worst final gap under optimal sequential play with k new evaluations. Consider live intervals $I$ with their own budgets. For a total of k evaluations the value is
\[
 \min_{\sum k_I=k}\ \max_I S_{k_I}(A_I,B_I).
 \tag{2}
\]
The upper bound commits to the indicated allocation. For the converse take any threshold strictly below the right side. Each interval requires some minimum remaining number of evaluations to reduce its worst error below that threshold, capping infeasible counts at $k+1$. These requirements sum to more than k. On any evaluation in an interval needing j positive calls, the adversary can make the resulting subproblem require at least $j-1$. This follows from the one-step game, using a strict inequality or a slightly lowered threshold for unattained suprema. A precise version is to count the entries **strictly above** the threshold among $S_0,\ldots,S_k$ in each interval. If the count is j, $S_{j-1}$ is strictly above, so for $j\ge2$ some reply keeps the value with $j-2$ further calls strictly above the threshold. Use induction on the horizon for the resulting intervals, truncating counts at the remaining horizon plus one. Other intervals are unaffected. The strategy cannot reduce the total requirement by more than one per call before truncation. This proves (2), even with interleaving across intervals. Equivalently, the value is the $(k+1)$-st largest entry of the combined nonincreasing lists.

For a single initial interval the recursion is therefore
\[
 S_k(A,B)=\inf_{0<x<1}\ \sup_{(1)}
 \min_{0\le i\le k-1}\max\{S_i(u,l),S_{k-1-i}(r,v)\}. \tag{3}
\]
The inner minimum uses integer i. The finite-horizon recursion has continuous subproblems and can be expensive for large k. It uses only linear constraints and rational operations at the base, so values and optimality conditions can also be specified by real polynomial inequalities with quantifiers.

For continuity, let $p=(1-x)A$, $q=xB$, $h=\min(p,q)$. Set $l=q-s$, $r=p-s$, $(1-x)u=as$ and $xv=(1-a)s$ with $0\le s\le h$ and $0\le a\le1$. This parametrizes all answers by the fixed unit square using $s/h$ and a. Compact maximization and continuity give continuity on the interior. As x tends to zero the left budgets both vanish, while right budgets satisfy $r\to A,v\le B$. The limiting worst continuation is $S_{k-1}(A,B)$ since the whole mass can be put in the right child for sufficiently small x when A is positive. Use reflection at one. The values are nondecreasing in both budgets because increasing either adds a known endpoint atom. Indeed adding a leftmost atom increases only B and it can be passed down to the leftmost child in (1), and likewise for A. This proves monotonicity by induction. Continuity at vanishing budgets follows from $S_k\le S_0$. These facts justify the limiting argument above.

## One more call

Define $z=A/(A+B)$ with A and B positive. For a call at q define
\[
 W_L(q)=\max_{0<t<q}\min\{A/t,B/(1-t)\}\ t(q-t)/q
\]
and $W_R(q)$ by reflection, exchanging A and B. These are exactly the largest possible remaining left and right gaps by the [conditional formula](report-batches.md). The left function increases strictly from zero, the right decreases strictly to zero. The optimal point equalizes them and their common value is $S_1(A,B)$. Define
\[
 a(q)=\frac{1+\sqrt q}{1-\sqrt q},\qquad b(q)=a(1-q).
\]
Then $W_L(q)\le B/b(q)$ and $W_R(q)\le A/a(q)$ with both equalities when
\[
 1-\sqrt{1-q}\le z\le\sqrt q .
\]
Outside this range the constrained maximum on the affected side is at t equal to z. These statements follow from the stationary points of the two pieces. In particular $S_1$ is **strictly** increasing in A at fixed positive B. At the old equalizer the right gap increases strictly since it is $A/a(q)$ or $B(z-q)/(1-q)$, and the left gap cannot decrease. A new equalizer to the right would have strictly larger left gap, and one to the left would have strictly larger right gap. The other coordinate follows by reflection.

## Two more calls with a symmetric start

Normalize $A=B=1$ for now, so $mw=2$. It suffices to take $x\le1/2$. In (1) write $r=l+\Delta$ with $\Delta=1-2x$. The constraint becomes
\[
 (1-x)u+l+xv=x.
\]
After a response, the value with one call left in either child is exactly the largest of $S_1(u,l)$, $S_1(r,v)$ and $\min(S_0(u,l),S_0(r,v))$ by (2). Take the worst response separately for each of these three terms. Denote the right-only worst value by R(x) and the last, simultaneous one by M(x). The left-only value is $R(1-x)$.

**R is decreasing.** Given any distribution of switches and any x, moving the first evaluation left extends the right child. Its A budget grows strictly if the right child has positive mass, its B budget cannot decrease. Use the same switches, including any tie portions. Thus $S_1$ grows strictly for a positive maximizing right child, and the maximum is attained in the closed budget model. This proves strict decrease for interior x. Hence $R(1-x)\le R(x)$ on the chosen half.

### Keeping both children difficult

A common gap at least d requires $l>d$, $u\ge dl/(l-d)$ and $v\ge d(l+\Delta)/(l+\Delta-d)$. With $s=l-d$ the largest feasible d is the unique root in d of
\[
 F(d,x)=\min_{s>0}\left(2d+s+\frac{(1-x)d^2}{s}
                +\frac{xd^2}{s+\Delta}-x\right)=0. \tag{4}
\]
The minimum is unique for positive d. The nonconstant part is strictly convex in s and its derivative vanishes at
\[
 1=(1-x)(d/s)^2+x(d/(s+\Delta))^2.
\]
In particular $d/(s+\Delta)\le1$. Thus at fixed d the derivative of the minimized expression in x is
\[
 -d^2/s+d^2/(s+\Delta)+2x d^2/(s+\Delta)^2-1<0
\]
for $x<1/2$. Since F increases strictly in d, $M(x)$ increases strictly on this half. At the midpoint it equals $1/8$.

### Keeping the right child difficult

Only the range $1/3\le x\le7/20$ is needed. For every answer $r+xv\le1-x$. At the equalizer q for $S_1(r,v)$, the bounds for one call give
\[
 R(x)\le\frac{1-x}{\min_q[a(q)+xb(q)]}. \tag{5}
\]
The unique minimizing q satisfies
\[
 x=\frac{\sqrt{1-q}\,(1-\sqrt{1-q})^2}{\sqrt q\,(1-\sqrt q)^2}.
\]
The right side increases from zero to infinity. Its logarithmic derivative multiplied by $q(1-q)$ is $1/2+\sqrt q+\sqrt{1-q}$. In the stated x range, $.36\le q\le .37$ by substitution. Let d be the right side of (5) and set $r=d a(q)$, $v=d b(q)$. Since $4\le a(q)<4.11$ and $8.69<b(q)\le9$, we have $r\ge .65(4)/(4+.35(9))>1/3\ge\Delta$. Taking $u=0,l=r-\Delta$ is feasible. Also $r/(r+v)$ lies strictly between $1-\sqrt{1-q}$ and $\sqrt q$. Both one-step bounds hold with equality. This proves equality in (5).

### Finishing the comparison

At $x=1/3$, $q=.36$ and $R=2/21$. Substituting this d in (4) gives $F\ge2d(1+\sqrt{1-x})-x>0$, so $M<R$. At $x=7/20$, (5) gives $R<.093$, and substituting $d=.093,s=.075$ in (4) gives a negative value, so $M>R$. Consequently $R=M$ has a unique crossing in this bracket. This is the global minimum of $\max(R,M)$ on the half interval and there are exactly two reflected optimal initial locations.

Solving these equations gives $x\simeq .3431427509$ and $R=M\simeq .0926750568$ **in the normalization $mw=2$**. More generally multiply this error by $mw/2$. At the midpoint $M=1/8$ dominates since R is decreasing. The fixed-pair comparison uses the endpoint-constrained [four-query result](report-grid.md) divided by two for unit mw.

## Optional extension for checking the entire half interval

For $0<x\le1/2$ let $q_0$ be the unconstrained minimizer in (5). If $a(q_0)/b(q_0)<\Delta$, replace it by the larger $q_1$ solving $a(q_1)/b(q_1)=\Delta$. Call the result q. Then
\[
 R(x)=\frac{1-x}{a(q)+xb(q)}.
\]
Indeed, to achieve the upper bounds simultaneously at price q in the right child requires $r=d a(q)$ and $v=d b(q)$. At budget equality $r+xv=1-x$, the requirement $r\ge\Delta$ becomes $a(q)/b(q)\ge\Delta$. Below that price the possible value is bounded by $1/b(q)$ since $v\le1$. This increases up to the boundary. Above the boundary minimize the earlier denominator.

To verify attainment throughout, the selected q belongs to $[1/3,1/2]$. The upper endpoint follows by symmetry of the costs and $x\le1/2$. If $q_0<1/3$, then x is below the displayed increasing derivative ratio at $1/3$, which is less than .28. Consequently $\Delta>.44>a(1/3)/b(1/3)$. This implies $q_1>1/3$. On the resulting interval, $z=a(q)/(a(q)+b(q))\le1/2<\sqrt q$. For q up to .4 this z is above .27 while $1-\sqrt{1-q}<.23$. For q from .4 on it is above .34 while the latter stays below .30. Thus both stationary points are feasible and the answer construction of (5) works on the whole interval.

For an independent check on a grid, write the unknown reply at x between the normalized endpoint policies $(0,1)$ and $(1,0)$ as $(p,s)$. Feasibility is $p,s\ge0$, $(1-x)p+xs\le x$. The child budgets are $(p,x-(1-x)p-xs)$ and $(1-x-(1-x)p-xs,s)$. Enumerate $p=xi/[(1-x)K]$, $s=j/K$ for nonnegative integers with $i+j\le K$. Rounding any response down to this grid changes every child coordinate by at most $1/K$. The current and one-step losses are nonexpansive in the maximum norm. For the current loss use the sum of partial derivatives, at most one. For the one-step loss each term in the maximization is a minimum of scaled coordinates with scale factors in [0,1]. Taking further maxima or minima preserves this property. Thus a grid of responses can underestimate the exact adversary by at most $1/K$ apart from evaluation roundoff.
