# Which n trade-offs should we fit before seeing any answers?

[Plan](protocol-230.md) · [Simultaneous error interpretation](coverage-design.md)

This is a proposed result for two normalized risks. Let $L_t(a)=(1-t)a_0+ta_1$ for $a\in A\subset[0,1]^2$. We can request an optimizer of $L_t$ at n predetermined values of t. The oracle returns **one** risk pair at each request, with arbitrary ties. Let B contain these answers. Write V and H for the lower envelopes over A and B, respectively. We wish to minimize the maximum of $D=H-V$ over prices and possible A. By the [minimax identity](coverage-design.md), this protects both coordinates of a comparator using a mixture of two answers. This ideal oracle is stronger than training a neural net at each price.

## The error of an arbitrary grid

Write $m(t)=\max(t,1-t)$. Between consecutive prices $l<u$, at any $l<t<u$, the **exact worst error** is
\[
 W(l,u,t)=\frac{(t-l)(u-t)}{(u-l)m(t)}. \tag{1}
\]
If we care about prices from a to b and all queries lie there, the analogous worst errors over the unqueried left and right ends are
\[
 (q_1-a)/m(q_1),\qquad (b-q_n)/m(q_n).
\]
For example, a study may take $a=p,b=1$ where p is the prevalence of the high class. Prices on low and high conditional risks then cover exactly the nonnegative trade-offs between overall and high error. A restricted price maximum protects the two endpoint **linear combinations** of the risks, by the same minimax argument.

**Proof of the interior bound.** V is concave. At the two queried prices the envelopes coincide. The gap at t is bounded by H minus its chord on [l,u], namely $(t-l)(u-t)/(u-l)$ times the difference of left and right secant slopes at t. Concavity of H bounds this difference by the same expression in slopes with outer points 0 and 1. Writing $h=H(t)$, the restrictions $0\le a_i\le1$ imply
\[
 H(0)\ge[(h-t)/(1-t)]_+,\qquad H(1)\ge[(h-1+t)/t]_+.
\]
Consequently the difference of the two slopes is at most $1/m(t)$. For $t\le1/2$ the maximum is reached for $h\in[t,1-t]$, and otherwise by reflection. If the oracle is only within e of optimal at each queried price, add e to (1) by interpolating errors at the endpoints.

**Attainment in regression.** Use low and high conditional MAE with labels 0 and 1. Create two signals with switch prices l and u and respective masses
\[
 c_l=\frac{u-t}{m(t)(u-l)},\qquad c_u=\frac{t-l}{m(t)(u-l)}.
\]
Signal r takes probability $c_r r$ in the low class and $c_r(1-r)$ in the high class. Totals are $t/m(t)$ and $(1-t)/m(t)$. Send remaining probability to class-revealing signals on which everyone is correct. A policy predicting 0 on signal r pays $c_r v(1-r)$ at price v. Predicting 1 costs $c_r (1-v)r$. Thus it switches at r. All queried optima can set both signals to 0 or both to 1, choosing ties accordingly. At t the two constant-on-this-pair policies tie and the split policy saves exactly (1). Interior perturbations of the switches give the same supremum without relying on ties at l or u. Averaging the returned reports cannot improve the bound, since loss against labels 0 and 1 is affine on [0,1]. If switches are at the boundaries of [0,1], the perturbation also gives interior switches.

**End gaps.** To the left of q, compare its answer with the optimizer at v below q. The two coordinate differences $x,y\in[-1,1]$ satisfy $(1-q)x+qy\le0$. Maximizing $(1-v)x+vy$ gives $(q-v)/m(q)$, largest at $v=a$. A single switch at q with mass $1/m(q)$ and the higher report at the tie attains it. Reflect for the other end. For an e-accurate answer add at most $2e$ since one can use the constraint to eliminate the variable with coefficient $m(q)$ and retain the unit bound on the other. The bound can always be capped at one.

## Worst price in a gap

The maximum of (1) over t is as follows. Differentiate on each half of [0,1]. The left stationary point is at least the right stationary point by Cauchy–Schwarz.

| Condition | Maximizer | Value |
|---|---|---|
| $1-\sqrt{(1-l)(1-u)}\le1/2$ | $1-\sqrt{(1-l)(1-u)}$ | $(\sqrt{1-l}-\sqrt{1-u})/(\sqrt{1-l}+\sqrt{1-u})$ |
| $\sqrt{lu}\ge1/2$ | $\sqrt{lu}$ | $(\sqrt{u}-\sqrt{l})/(\sqrt{u}+\sqrt{l})$ |
| Otherwise | $1/2$ | $2(1/2-l)(u-1/2)/(u-l)$ |

These formulas are for an unknown attainable set in the unit square. If we already know risks at earlier weights there is a narrower family of possible completions.

## Exact optimal design on [0,1]

If both endpoints are required let $c=0$, otherwise let $c=1$. Put $R(d)=((1+d)/(1-d))^2$. With $n\ge2$ the unique optimal radius d and a symmetric grid obey

\[
\begin{array}{ll}
 n=2j+1: & (1+cd)R(d)^j=2,\\
 n=2j:   & (1+cd)(1+2d)R(d)^{j-1}=2 .
\end{array}
\]

Use $1-q_i=1/[(1+cd)R(d)^{i-1}]$ for $i=1,\ldots,j$, reflect to form the right half, and include 1/2 for odd n. With one unrestricted query any choice has radius one. The centered choice is canonical.

**Proof.** If free, the first query has left omission d exactly when $q_1=d/(1+d)$. On the left, adjacent gaps with error d have successive complements in ratio $1/R(d)$ by the first formula in the table. Odd grids land at 1/2, even grids put the innermost pair at $1/2-d$ and $1/2+d$. Their central value is then d. The displayed equations have unique positive solutions below one. Every interior gap cost strictly increases as its right point moves right, and strictly decreases as its left point moves right, by (1) at the maximizing point of the smaller interval. Hence a design with smaller maximum would need to start weakly to the left, then be strictly to the left at every later point, contradicting the last endpoint requirement or the last end gap. The same argument with weak inequalities and any first strict change shows uniqueness. A shorter interval [a,b] can use a one-dimensional feasibility search, always taking the furthest possible next price.

In both cases $nd\to(\log 2)/2$. Thus even an optimal fixed grid can miss an improvement of order $1/n$. The constant depends on the oracle model, the error units, and the allowed family of losses. More predictions can help when a training procedure gives other decision rules for free. A stronger example is the [all-price model](universal-rank.md), whose assumed structure can produce a complete path from a single fitted distribution.
