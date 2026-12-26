# Computing the best common mixture and finding small obstructions

[Plan](protocol-244.md) · [Worst-case constants](mixture-price.md) · [Cost of the order constraint](regret-repair.md)

Consider n predictive laws on the same support $y_0<\cdots<y_{L-1}$. These may be sparse. At each of m prices the same original mixture weights must be used, before prices are applied. Ties among quantiles may be resolved in favor of the robust decision. The robust cost $F_j$ is a coordinatewise monotone norm of the n regrets at price j. This cost can include a different normalization for each law. It is convex as a function of the report. Write $M_j$ for the minimum cost.

## Two independent problems suffice

Let O be the best relative factor for keeping all reports in order without requiring any common model. Let H be the best factor achievable by using one fixed mixture, temporarily allowing any choice among tied quantiles at each price.

**The best ordered common-mixture factor equals $\max(O,H)$.** Necessity follows by dropping either requirement. To prove sufficiency, take an O-optimal ordered path x and an H-optimal mixture. Denote the latter's quantile intervals by $[a_j,b_j]$. Both endpoints are nondecreasing under the likelihood-ratio ordering of prices. Replace $x_j$ by its projection onto $[a_j,b_j]$. The new path remains nondecreasing. At each price the projected point lies between $x_j$ and an H-feasible point from the interval. Convexity gives the bound, also when $M_j=0$. Attainment follows from compactness. This proof works for any fixed normalization in the decision cost, because it is the quantile endpoints of the **priced probability mixture** that must be ordered.

## A compatibility test at factor R

For each price, find all support labels with $F_j(y_k)\le R M_j$. By convexity they are consecutive if nonempty. Let $d_{jk}$ be the vector of **raw** quantile loss slopes for the n laws in the open cell $(y_k,y_{k+1})$. Thus $d_{jki}$ is the priced mass of law i up to and including $y_k$ minus the chosen quantile times that law's priced total mass.

* If the accepted labels go from a to b, the constraints on the simplex variable $\pi$ are $\pi\cdot d_{j,a-1}\le0$ if $a>0$ and $\pi\cdot d_{j,b}\ge0$ if $b<L-1$. Necessity holds because no quantile set ending below a or starting above b can attain the bound. Indeed these sets have support labels as endpoints. Sufficiency holds because the constraints guarantee an intersection with the interval from a to b, all of which is accepted.
* If no label is accepted, the entire accepted interval lies strictly in a single open cell k. Take the cell containing any independent optimum. The mixture must be indifferent throughout it, which is equivalent to $\pi\cdot d_{jk}=0$.

Thus a linear feasibility test with n variables and at most $2m$ rows suffices. A zero minimum is handled by accepting exactly the labels attaining zero. For a zero minimum every law has a common optimizer, which can be taken at a label, so this price cannot cause incompatibility. The test only changes at 1 and the finite ratios $F_j(y_k)/M_j$ for $M_j>0$. A binary search on these $O(mL)$ values is exact in exact arithmetic. We obtain the ordered solution by clipping to the optimal intervals of the returned mixture. The robust envelope can be supplied separately. The implementation uses the polyhedral solver of P237.

## How few prices can witness the obstruction?

**For $n\ge2$ the factor for the full menu is the largest factor for any subcollection of at most n prices. The number n is necessary.** This statement continues to hold with arbitrary fixed positive cost normalizations and tied quantiles. In particular it is independent of the number of labels and number of available prices.

For a given R the acceptable mixture weights at each price form a closed convex subset of the simplex, by the two-row test. If these sets have empty intersection, Helly's theorem in dimension $n-1$ gives a witness of at most n prices. Incompatibility of ordered sublevel intervals is witnessed by a pair of prices. Apply the preceding decomposition. For finite menus take the maximum over the subsets, then use the two tests to show feasibility at this value. For an infinite ordered family use a supremum and compactness of the simplex and the product of the report intervals. With one law the optimal ordered path always has factor one.

For sharpness choose the [single-cutoff construction](mixture-price.md#attaining-the-lower-bound-with-a-single-cutoff) with n unit coordinate blocks, h identically one and the maximum norm. Take $c=(n-1)(1-\eta)$ with $0<\eta<1/(n-1)$. On the interval assigned to price j, the raw slope of a mixture, up to common scaling, is $1-(1+c)\pi_j$. With all prices, at least one of these is positive. At that price the ratio is at least $1+c$, arbitrarily close to n. For **any proper subcollection**, assign mass $1/(1+c)$ to each required coordinate. This uses at most $(n-1)/(1+c)<1$. Put the remainder on unused coordinates. All required intervals are now flat for the mixture. They are in the right order, and each contains the optimum $c/(1+c)$ of its robust problem in local interval coordinates. This gives factor one simultaneously. All high masses are equal and the example works for any common power normalization. Even a search through all subcollections of size $n-1$ can therefore suggest perfect agreement when the true worst ratio is nearly n.

The clipping proof and small obstruction argument use classical convexity and Helly's theorem. The sharp statement concerns the geometry of this particular forecast problem. Its interpretation depends on permitting the best compatible choice at ties. A fixed lower-median convention may pay more.

## Numerical issue with repeated ties

For one cutoff, let the high-label price increase strictly while the low-label price stays one. Suppose an earlier row requires a nonpositive mixture slope in cell a, and a later row requires a nonnegative slope in cell b, where $b\le a$. Any intervening cell has a nonpositive earlier slope and a nonnegative later slope by convexity.

* In a cell below the cutoff, the raw slope decreases strictly with the high price if the mixture has positive high mass. Thus every law with positive high mass must have zero mixture weight. This argument includes the gap immediately before the first high label.
* For cells beginning at a high label divide the slope by the high price. It decreases strictly if the mixture has positive low mass. Every law with positive low mass must then have zero weight.

These are exact support restrictions even when the positive mass is much smaller than a linear programming tolerance. The implementation removes these impossible supports for strictly increasing two-tier prices before testing the inequalities. It also solves for minimum maximum signed violation, with an explicit check of the returned mixture or separating row combination. The real-data comparison exposed both an inconclusive solver status and a nearly repeated tie. We retained the [original version](../results/audit/initial/experiments/common_mixture.py.orig) and [change notes](../results/audit/corrections.json).
