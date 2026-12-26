# One point forecast suffices to test consistency

[Question](protocol-208.md) · [Basic game](conditional-cuts.md) · [Construction](../experiments/order_witness.py) · [Checks](../tests/test_order_witness.py)

Suppose that one set of label distributions is credible near magnitude 5 and another near magnitude 6. Would solving a robust binary problem separately at each threshold give the correct value of the original problem? Here is a proposed strengthening of P204. The allowed sets may change. Whenever the condition fails, a **deterministic** reference with at most three possible magnitudes can expose the loss. We give a lower bound and also show why near satisfaction of the condition alone can be misleading.

## The setting

Partition the label interval into H consecutive open segments of positive lengths, ignoring endpoints for integration. On segment h let the vector of conditional signs $u_i(z)=1-2P(Y_i\le z)$ belong to a nonempty compact convex $K_h\subseteq[-1,1]^n$. Assume that at least one decreasing selection exists. Decreasing here and below allows equality. The benchmark is a point forecast for each of n signals, with its value on the grid of segment boundaries. More generally it can be a finite lottery on those boundaries. Its CDF vectors $a_h$ increase. Let $b_i>0$ and $c_i\in\mathbb R$ be as in [P204](conditional-cuts.md).

Use the exact ordered minimum of the sum of segment costs, weighting by length. The independent minimum drops the requirement $u_h\ge u_{h+1}$. The cost per unit length is

$$
D_a(u)=\sum_i b_i\{(1-a_i)(c_i-u_i)_+ + a_i(u_i-c_i)_+\}.
$$

P204's minimax and point recovery argument still applies. Segment averages stay in their own sets, and every ordered sequence defines actual laws on the knots. We are characterizing **equality of optimal values**, without assuming that every independent choice of minimizing signs is ordered.

## The proposed characterization

The following are equivalent.

1. Independent optimization is exact for every b and c and every deterministic benchmark using at most three distinct grid values.
2. It is exact for every b and c and every lottery on the grid.
3. For every $h<k$, $x\in K_h$, $y\in K_k$,

$$
x\vee y\in K_h,\qquad x\wedge y\in K_k .
$$

This is the **strong set order** of Veinott, applied in the direction of decreasing signs. On a fixed grid, checking consecutive pairs suffices by the proof below. If the grid may be refined arbitrarily, impose this condition also between two copies of each individual set. It then requires each set to be closed under coordinatewise minimum and maximum. Individual closure alone does not suffice. For example, take $K_1=[-1,0]$, $K_2=[-1,1]$, equal lengths, $b=c=1$ and a benchmark at the right endpoint. The independent value per unit length is .5 and the linked value is one.

**Sufficiency.** On each segment choose a minimizer with the largest coordinate sum. For consecutive segments replace the first minimizer u by the maximum of the pair and the next v by the minimum. On every coordinate with $u_i<v_i$, the change in the sum of *unweighted* costs per unit length is $-b_i(a_{h+1,i}-a_{h,i})(v_i-u_i)\le0$. Both replacements are feasible, so both remain optimal individually, whatever the segment lengths. A strict increase of even one coordinate of u contradicts its chosen sum. Thus the chosen minimizers already decrease. This argument does not require a largest minimizer. It is an application of classical monotone comparative statics.

## Proof of necessity with a point comparator

Consider any ordered pair of segments h and k. Suppose $c=x\vee y$ is missing from $K_h$. Separate c from this compact convex set with a normal p of 1-norm one,

$$
p\cdot(c-u)\ge d=\mathrm{dist}_\infty(c,K_h)>0,\qquad u\in K_h .
$$

The separating plane exists by separation from the open infinity ball about c. Divide coordinates into three sets,

* Y contains $p_i>0$ and $y_i>x_i$,
* X contains the other coordinates with $p_i>0$,
* N has $p_i\le0$.

Set the point reference at the right endpoint on Y, at a boundary between h and k on X, and at the left endpoint on N. Take $w_i=(|p_i|+1/n)/2$. Give Y mass $t w_i$ and the others $w_i$, for $0<t\le1$. Let

$$
A(u)=\sum_{i\in X}w_i(c_i-u_i)_+ +\sum_{i\in N}w_i(u_i-c_i)_+ ,
\quad B(u)=\sum_{i\in Y}w_i(c_i-u_i)_+ ,
\quad f(t)=\min_{u\in K_h}\{A(u)+tB(u)\}.
$$

This is exactly the earlier independent cost. Here $A(x)=0$, $B(x)\le2$, $f(t)\le2t$, and $f(1)\ge d/2$ by separation. At the later segment y gives cost zero, because it matches c on Y and is no larger elsewhere. If its sign vector must be below an earlier u, its Y cost alone is at least $t B(u)$. Consequently these two segments add at least

$$
\Delta_h\big[f((1+\Delta_k/\Delta_h)t)-f(t)\big]
$$

to the difference between the ordered and independent values. Every other segment contributes a nonnegative difference. Taking successive t equal to negative powers of $1+\Delta_k/\Delta_h$ yields a strictly positive bracket somewhere by telescoping. This proves necessity for a missing maximum. For a missing minimum reverse the grid and negate all signs and c, exchanging the lower and upper endpoints of the reference. The cost and monotonicity constraints transform exactly. This proves all three equivalences.

**Quantitative version.** With two equal segments take $m=\lceil\log_2(8/d)\rceil$. Since $f(1)-f(2^{-m})\ge d/4$, at least one of the m choices $t=2^{-1},\ldots,2^{-m}$ has a gap of at least **$d/(8m)$** after division by total length and total mass. The latter is at most one before renormalization. The same holds after reflection. A fixed set on both segments therefore needs only a three-value point benchmark to reveal each type of failure of lattice closure.

## The converse is unstable in the other direction

For two segments define the defect D as the largest distance of a maximum or minimum to its required set in the infinity norm. With unit total mass and length there is a useful upper bound if there is a strict feasibility margin. Suppose $u_0\in K_1$, $v_0\in K_2$ and $u_0-v_0\ge \tau\mathbf{1}$ with $\tau>0$. For equal lengths the gap is at most

$$
D+\frac{4D}{\tau+2D}.
$$

Start with independent minimizers and sort them coordinatewise. This cannot increase the sum. Approximate their maximum and minimum by feasible vectors within D. The normalized cost increases by at most D, and every order violation is now at most $2D$. Mix this pair with the strictly feasible pair using weight $2D/(\tau+2D)$. The resulting signs are feasible and ordered. Since the cube has diameter two and the normalized hinge costs are 1-Lipschitz, the bound follows.

Even a **full-dimensional** set need not have a uniform margin. For $0\le e\le1/2$ take the same set twice,

$$
K_e=\{(t,(1-e)t+er,-et+e^2s):\ t,r,s\in[-1,1]\}.
$$

The sets converge to a diagonal segment closed under both operations. Their defects are at most $4e$, by approximation through that segment and the Lipschitz continuity of maximum and minimum. Let c be $(1,-1,1)$ with equal masses. Put the first two references at the middle knot and the third on the left. The independent value is zero. Write t for the first coordinate in segment one and q for that in segment two. For positive e the third coordinate forces $t-q\le2e$. The normalized cost is at least

$$
\frac{1-t+(1-e)(q+1)}{6}\ \ge\ \frac{(1-e)^2}{3}.
$$

Equality holds at $t=1$, $q=1-2e$, using $r=s=1$ at the first segment and $r=s=-1$ at the second. At zero the extra order constraint disappears and the linked cost is zero. A tiny coupling to a third conditional law can determine how the other two are allowed to vary. Bounding the geometric defect without any feasibility margin cannot give a vanishing upper bound.

## Checks and priority

The [128 constructed violations](../results/order_checks/witness.csv) use 3 to 9 signals, missing maxima and minima, and both constant and changing sets. The point constructions all gave strict gaps above the displayed bound. The [thin sets](../results/order_checks/thin.csv) reproduced the discontinuity. The tests also represent the same set by vertices and by facet inequalities and compare the two LP implementations. We ran an exploratory check, fixed a factor of two in the independent test's length normalization and reran the checks. These examples verify algebra. They do not test label assumptions in any catalogue.

The set order itself and the positive direction are classical. See [Topkis](https://doi.org/10.1287/opre.26.2.305), [Milgrom and Shannon](https://web.stanford.edu/~milgrom/publishedarticles/Monotone%20Comparative%20Statics.pdf) and [Dziewulski and Quah](https://doi.org/10.3982/ECTA19738). For a weaker notion of ordering see [Che, Kim and Kojima](https://arxiv.org/abs/1911.06442). The candidate contribution here is necessity from equality of values using only coupled one-sided hinge costs with a common score vector and deterministic reference, plus the quantitative construction and its instability. This is a priority assessment for further review.
