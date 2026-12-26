# Two batches of optimizations suffice for two risks

[Plan](protocol-231.md) · [Fixed design](report-grid.md) · [Interpreting the error](coverage-design.md)

## Proposed theorem

Consider two risks in [0,1]. One call at t returns an optimizer of $(1-t)a_0+ta_1$ over attainable risk pairs and the two risks of this optimizer. An algorithm calls the oracle n times. It keeps returned decisions and may mix them after a target is specified. Error is the largest difference between the best returned and attainable weighted risk over $0\le t\le1$. Equivalently it is the worst simultaneous additive loss against a comparator when using mixtures. Take the supremum over compact attainable sets and admissible replies. Consider **deterministic** designs.

| When we can change the fitting weights | Minimax error |
|---|---|
| All weights fixed before fitting | $(\log 2)/(2n)+o(1/n)$ |
| Once, after seeing a first batch of replies | $(4\log 2-2(\log 2)^2)/n^2+o(1/n^2)$ |
| Arbitrary sequential adaptation | Between $1/(4n^2)$ and the two-batch upper bound |

The proposed second constant is about 1.812. We also solve the exact finite last batch conditional on earlier noiseless replies **including both endpoints**. The lower examples work within binary-label conditional MAE. They concern an information model in which the previous risk pairs are the available information. Extra access to labels, the task distribution or internal model parameters can change the answer.

This does not establish a statistical learning rate in the number of earthquakes. It concerns how many different trade-offs must be fit given a scalarized optimization oracle. For a numerical optimization error e, with the two achieved risks still reported exactly, a simpler two-batch rule loses at most $2e+O(n^{-2})$. Estimation error in the reported risks needs separate analysis.

## A simple two-batch procedure, allowing inexact optimizers

Choose $M+1$ equally spaced prices including 0 and 1. At each price choose the best **among the first replies** and record the slope $s_i=a_1-a_0$ of this active line. These slopes are nonincreasing, even with inexact optimization. For cell i between consecutive prices put $m_i=s_i-s_{i+1}\ge0$. Their sum is at most two. With K more calls split cell i into
\[
 r_i=1+\lfloor K m_i/2\rfloor
\]
equal intervals by querying its interior division points. Remaining calls may be used anywhere. The maximum error for $K>0$ is at most
\[
 2e+1/(2MK).
\]
Taking M and K nearly equal gives the order and an asymptotic coefficient of two in the exact case.

**Proof.** Let H be the lower envelope of all returned lines, V the attainable optimum, and $[a,b]$ a first cell. At every queried price the gap is at most e. Take a refined interval $[l,u]\subset[a,b]$ and interior t. The left secant slope of H between l and t is bounded above by that between a and t by concavity. This is at most $s_i+e/(t-a)$ because the old line touches the old envelope at a and this point fell by at most e. Similarly the right slope is at least $s_{i+1}-e/(b-t)$. Multiply this slope difference bound by $(t-l)(u-t)/(u-l)$ to bound H above its chord. The e terms contribute at most e in total since $a\le l<u\le b$. The slope drop contributes at most $m_i/(4Mr_i)$. Concavity of V and the endpoint errors supply the remaining e. This proves the inequality.

## Exact solution given the earlier answers

Assume from here that all calls are exact, one per distinct price. Start with any first grid including 0 and 1. The first optimal lines at the ends a and b of a cell of width w have slope drop m. When m is positive they meet at $a+wz$ with $0\le z\le1$. Equivalently z is the fraction of the way across the cell at which the two returned decisions give the same cost. For zero m or an endpoint intersection there is no hidden gap.

Work in **local** coordinates from 0 to 1. Define
\[
 f_z(t)=\min\{z/t,(1-z)/(1-t)\}.
\]
Given a last batch in this cell and any two successive queried points $l<u$ in local coordinates, including the earlier ends, the exact worst remaining error at an interior t is
\[
 mw\, f_z(t)\frac{(t-l)(u-t)}{u-l}. \tag{1}
\]
The largest of these quantities across all intervals and cells is the conditional worst error.

**Upper bound.** Subtract the chord through the two first endpoint values and divide by mw. The final envelope is concave, zero at both ends after subtraction, and lies below the minimum of the two original lines, now $\min((1-z)t,z(1-t))$. The left minus right secant slopes at t for [l,u] are bounded by that difference using [0,1], hence by the height divided by $t(1-t)$, at most $f_z(t)$. Apply the chord argument of the [fixed-grid result](report-grid.md).

**Matching construction.** Interpret the slope drop m as a mass of switches in the cell. Preserve the mean switch position z. In local coordinates put fraction $f_z(t)$ of this mass at l and u in proportions $(u-t)/(u-l),(t-l)/(u-l)$. Place the remaining fraction at 1 if $t<z$, or at 0 if $t>z$. The mean is z. When $t=z$ there is no remainder. The new calls can return decisions which never split l from u. The hidden gain at t from splitting them is exactly (1). A tie at the edge shared by two cells may be assigned separately for each signal.

To verify compatibility with **all** first responses, let a switch of mass c at global position r add $cr$ to the first risk and subtract $c(1-r)$ from the second when turned on. Sum these changes from the very first risk pair. Across one cell the total change is exactly that between its original endpoints by their slope difference and intersection. Switches in the other cells can be concentrated at their own original means. All constructed risk pairs remain in the unit square by coordinate monotonicity. Ordered activation is optimal since a switch reduces cost precisely above its location. Thus the set of prefix pairs alone suffices with arbitrary observed endpoint offsets. When the minimum of each coordinate is zero, the construction is also realized by conditional MAE on binary labels as in the [fixed-grid proof](report-grid.md), with leftover class masses on perfectly predictable signals. Splitting a high-probability signal into several indistinguishable subgroups is unnecessary. Each switch may be a distinct signal.

### Computing the last batch

Let $F_k(z)$ denote the smallest possible maximum of (1) for $k$ new queries in one unit cell with $mw=1$. In particular $F_0(z)=z(1-z)$. For an interval its maximum occurs at

* $1-\sqrt{(1-l)(1-u)}$ when this is at most z,
* $\sqrt{lu}$ when this is at least z,
* z otherwise.

For $0<z<1$ use the same strict monotonicity as for fixed grids. The optimal k prices equalize the $k+1$ maxima. One can bisect on a trial error, advancing each time to the furthest admissible point. In the first case the ratio $(1-u)/(1-l)$ is $((1-z-e)/(1-z+e))^2$ for active cost e, in the second $u/l=((z+e)/(z-e))^2$. In the crossing case $(z-l)(u-z)/(u-l)=e$. Feasibility for a whole batch is the sum of the required numbers of extra points. Equivalently, start with no extras and allocate one each time to a cell with the largest current $mwF_k(z)$, recomputing its **entire** final design when its budget changes. This removes the largest head from nonincreasing lists and minimizes the final maximum. No additional oracle replies are needed to plan this batch.

## The price of starting a cell

Write $c=4/\log 2$. The following bound is useful even for a small k.
\[
 F_k(z)\ \le\ \frac1{4+ck}, \qquad \lim_{k\to\infty} kF_k(1/2)=1/c. \tag{2}
\]
For the limit, $f_{1/2}$ equals half the factor $1/\max(t,1-t)$ of the fixed-grid problem. Use its exact endpoint-constrained solution with $k+2$ prices.

For the bound, integrate $f_z$. Its total integral is the binary entropy $H(z)=-z\log z-(1-z)\log(1-z)\le\log 2$. An equalized interval on either side of z with error e uses at least $4e$ of this integral. On the left this follows from the logarithmic ratio formula above and $\operatorname{atanh}(x)\ge x$. The right is symmetric.

At most one interval contains z in its interior. It uses at least $4e\log 2$. To see this, let t attain its maximum, $a=t-l,b=u-t$. To the left of t, $f_z(v)\ge f_z(t)(1-t)/(1-v)$, and to the right $f_z(v)\ge f_z(t)t/v$. Thus the integral divided by $f_z(t)$ is at least
\[
 (1-t)\log(1+a/(1-t))+t\log(1+b/t)
 \ \ge\ b\log(1+a/b)+a\log(1+b/a).
\]
Here $1-t\ge b,t\ge a$ and $x\log(1+y/x)$ increases with x. The right side equals $(a+b)H(a/(a+b))$, at least $4(\log 2)ab/(a+b)$. The entropy inequality $H(x)\ge4(\log 2)x(1-x)$ follows by expanding $\log 2-H(x)$ in even powers of $2x-1$. The coefficients $1/[2j(2j-1)]$, $j\ge1$, are positive and sum to $\log 2$. This proves the crossing bound. Summing over intervals gives $(4k+4\log 2)e\le\log 2$, as claimed.

## Sharp two-batch upper bound

Use a uniform first grid of M cells. Ask how many extra calls are required to bring every cost to at most d. If cell i needs $j_i\ge1$ then by (2)
\[
  m_i/M>d\,[4+c(j_i-1)].
\]
Consequently the total required, if positive, is strictly less than $2/(cMd)+(1-4/c)M$. Thus K available calls suffice for
\[
 d=\frac{2}{M[c(K+1)-(c-4)M]}
\]
whenever the denominator is positive. This uses integrality of the number of calls. With $n=M+1+K$ choose M nearest to $cn/[4(c-2)]$, about 38.3% of n. The resulting asymptotic coefficient is
\[
 C_*=\frac{16(c-2)}{c^2}=4\log 2-2(\log 2)^2.
\]

## Matching lower bound even for a nonuniform first batch

We give the details since a uniform-grid counterexample would leave open the main design question. Fix $0<C<C_*$. Give the algorithm free endpoints if necessary. After adding them and removing duplicates there are M cells with widths $h_i$ and at most $n+1-M$ paid calls left. Write $x_i=n h_i$, so $\sum_i x_i=n$. We construct feasible first replies that demand **more** than this remaining budget to reduce the worst cost below $C/n^2$.

In each cell we will use center $z=1/2$. For integer $j\ge1$ write $A_j=1/F_{j-1}(1/2)$ and $A_0=0$. By (2), $A_1=4$ and $A_j/j\to c$. Giving the cell mass $C A_j/(n x_i)$ forces at least j extra calls for strict improvement, by (1). It suffices to keep the total mass times the global midpoints at most one and the total mass times their complements at most one. These are exactly the two class budgets. We can specify the internal switches after the second batch has been selected, since the mass and centroid fix all first replies.

**Allocation argument.** Choose small $\rho>0$ so that $D=C/(1-\rho)<C_*$. Start with per-cell allowable mass in expectation $2(1-\rho)h_i$. In units of $A_j$ this gives allowance $v_i=2x_i^2/D$. With mixtures over j, the following expected demand can be approached from below on every bounded interval of v:
\[
 g(v)=\min\{v/4,\ 1+(v-4)/c\}.
\]
Up to four mix zero and one. Above four mix one and a sufficiently large fixed J with mean cost v. The latter line has slope $(J-1)/(A_J-4)$ tending to $1/c$, so the approximation is uniform over bounded v. The random choices here are only a proof of existence of a **fixed** hard instance.

For all $x>0$,
\[
 \frac{1+g(2x^2/D)}{x}
 \ \ge\ \min\{\sqrt{2/D},\ 2\sqrt{2(2-4/c)/(cD)}\}>1.
\]
This follows by minimizing each branch over all positive x and using $D<C_*<2$. Choose a positive slack $\xi$ below the difference from one, with $\xi<1/2$. For $x<1/2$ use no mass. For $x>L$ with L a sufficiently large constant choose $j=\lceil(1+\xi)x\rceil$ deterministically. Its cost is within $2x^2/D$ because $A_j=O(j)$. On $[1/2,L]$ use the finite mixtures above independently, taking J large enough and reducing $\xi$ if needed. Hence the expected sum of $1+j_i$ is at least $(1+\xi)n$.

The expected class totals are at most $1-\rho$ since the midpoint rule integrates both linear class weights exactly. Only the middle cells are random. Each contributes bounded demand and mass $O(1/n)$. There are at most $n+1$ cells. The variance of total demand is $O(n)$ and of each class total $O(1/n)$. By Chebyshev and a union bound, for large n some fixed realization satisfies both budgets and $\sum_i(1+j_i)>n+1$. At least one cell must be underfunded. By the conditional construction the error can be at least $C/n^2$ there. This works against any deterministic second-batch rule, even if it sees the endpoint replies for free. Let C increase to $C_*$. Together with the upper bound this proves the asymptotic claim.

## Limits of further adaptation

Take a continuum of binary switches with density two on [0,1]. Each class probability integrates to one. The optimum pair at q is $(q^2,(1-q)^2)$. At t its excess risk is exactly $(t-q)^2$. Every n returned prices leave some point at distance at least $1/(2n)$, even if the oracle is otherwise known. The best available mixture cannot reduce the weighted gap there. This proves the stated lower bound for any number of rounds. It does not identify the optimal constant for three or more batches or for randomized query designs.
