# A sharp bound on what splitting one uncertain observation can buy

[Classification](label-spectra.md) · [Motivation](interval-tail-results.md)

The result below quantifies failures of the two integral tests in the classification. It also gives a finite calculation of the largest gap on an individual row, including for a weighted combination of tail levels.

## Exact relative cost

Keep one uncertain row of mass m. The other rows have arbitrary fixed, finite joint loss pairs. Use the notation from the [integral version](label-spectra.md#a-version-using-only-ordinary-integrals). Define $\kappa_m$ to be the supremum, including zero, of the following numbers over the offsets and $0\le h\le m$ in tests (A) and (B). Omit a ratio with zero denominator.
\[
  \frac{I_h(i,j)}{I_m(i,j)}-\frac{I_h(u,v)}{I_m(u,v)},\qquad
  \frac{I_h(i,j)}{I_m(i,j)}-\frac{W_h(u)}{W_m(u)}.
\]
For this row write $V(s)$ for the risk difference along the path $(F(s),s)$. Start the path at its smallest budget. Let D be the largest deterministic increase over that start, R the largest increase with a randomized label, and P the total positive variation of V. Then
\[
             0\le R-D\le \kappa_m(P-D). \tag{1}
\]
For ordered additive losses the coefficient cannot be reduced uniformly. Here P can be viewed as an infeasible benchmark that collects all improvements on the path while paying none of the decreases. Only the difference P minus D is available to a randomized label. When that difference is zero, one label always suffices on this row.

**Proof.** Subdivide at the other-atom ranks, path corners and support of the randomized label, as in the classification. For the signed full-row contributions $c_j$ let $S_k=\sum_{j\le k}c_j$, including $S_0=0$. Then $D=\max_k S_k$ and $P=\sum_j(c_j)_+$. Scan from left to right. Store unmatched negative amounts. At each positive amount match as much as possible to these previous negatives. New unmatched positive mass is created exactly when the prefix sum exceeds its previous record, by the increase in that record. Hence unmatched positive mass totals D and matched mass totals $P-D$.

For any amount matched from an earlier negative piece i to a later positive piece j, the realized fraction $r_j$ of the later gain exceeds the realized fraction $r_i$ of the earlier cost by at most $\kappa_m$. This follows directly from (A) or (B) with a common h equal to the later mass, since the earlier mass is at least that large. Other negatives can be discarded for an upper bound. Unmatched positives contribute at most D. This gives (1) for each finite randomization. Approximation gives the general case.

**Sharpness.** Use the two-piece constructions for violations of (A) and (B). Set the initial decrease and final increase equal in size, so $D=0$ and $P>0$. Placing h mass at the upper endpoint and the remaining mass at the lower endpoint realizes exactly the chosen difference of normalized integrals as a fraction of P. Supremizing proves sharpness, including cases approached only by limits.

### A small extra tail level can have the largest possible relative effect

Suppose w has a downward jump at p, has positive mass to its right, and $0<p<1-m$. Let $i=p-\epsilon$, $j=u=p$ and $h=\epsilon$. For a step weight, choose m small enough that no other jump lies between p and $p+m$. Then $I_h(i,j)=I_m(i,j)>0$ for all sufficiently small $\epsilon$, while $W_h(p)/W_m(p)\to0$. Thus $\kappa_m=1$. In particular **the supremum over row masses is one for any finite mixture of two or more distinct upper-tail means**, even if one receives arbitrarily small positive weight. This is a normalized statement. Both P and the absolute discrepancy may be very small.

For an arbitrary weight with that jump, the conclusion about the supremum over m still holds. Write $I_m(p-\epsilon,p)$ as the integral of w on the first interval of width $\epsilon$ minus that on the interval ending at $p+m$. At a right continuity point $p+m$ the limit of $I_\epsilon/I_m$ as $\epsilon\downarrow0$ is
\[
 \frac{w(p-)-w(p)}{w(p-)-w(p+m)}.
\]
Take m down to zero through continuity points. The ratio tends to one. The second normalized integral in (B) still vanishes for each fixed m.

## Exact solution for one row and finitely many tail levels

Assume the outcome loss is additive along segments and H is a piecewise linear distortion, for example the average of several tail means. Keep all other rows fixed. Split the path at the ranks and corners. For its k-th piece of length $L_k$ and offsets $x_k,y_k$, define
\[
    f_k(h)=L_k\{s_k W_h(x_k)-W_h(y_k)\},
\]
where $s_k$ is 1 on a rising candidate piece and 0 on a plateau. A distribution of budgets determines a nonincreasing function of the budget coordinate, the mass still traversing the path. Within a piece the integrand per unit length depends only on this mass. One may replace its variation there by a constant mass maximizing the integrand between the essential infimum and supremum on that piece. Doing this on every piece preserves monotonicity. Therefore
\[
         R=\max_{m\ge h_1\ge\ldots\ge h_K\ge0}\sum_{k=1}^K f_k(h_k).
\]
Let G contain 0, m and all interior numbers obtained by subtracting each relevant offset from each knot of H. There is an optimum with every $h_k$ in G. Indeed, once the grid cells are fixed the objective is linear. A constant block of coordinates strictly inside a common cell can move together until the block meets a cell boundary or joins another. Equivalently, a vertex of the order polytope intersected with these boxes must put every block on a box boundary.

In increasing order of h in G, update
\[
        B_k(h)=f_k(h)+\max_{z\in G:z\ge h} B_{k-1}(z),\qquad B_0=0 .
\]
A suffix maximum gives linear work per row of the table once the increments are known. The final maximum gives R, and maximizing prefix sums of $f_k(m)$ gives D. Recording the maximizing transitions recovers the optimizing distribution. The differences between consecutive traversing masses go on the corresponding path endpoints, with the remainder at the start and finish. Any plateau point can be mapped back to a feasible actual label with at most that reference loss.

This problem concerns a single variable row with all other losses fixed. Solving it successively for several uncertain rows gives a sequence of conditional optimizations. It provides no general joint optimality guarantee. The classification instead proves when replacing each randomized row by a deterministic label never decreases the objective.
