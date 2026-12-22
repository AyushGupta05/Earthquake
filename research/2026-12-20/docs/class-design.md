# Choosing a price distribution when high-label errors count in full

[Question](protocol-227.md) · [Proof for a continuum](class-proof.md) · [Solver](../experiments/class_design.py) · [Independent tests](../experiments/class_checks.py)

Suppose one user cares about ordinary MAE, another about MAE on large earthquakes, and others use a trade-off. The [earlier guarantee](price-design.md) multiplied the high-only error by the prevalence of high labels. Here we give the two **conditional errors** separate units. No small prevalence divides the bound. The two errors can still be very difficult to estimate from a finite sample.

## Target and proposed result

For a physical label $Y\in[0,1]$ and signal X write $P_0,P_1$ for their joint laws conditional on $Y<T$ and $Y\ge T$. Both classes have positive probability. Report $x_t(X)\in[0,1]$ nondecreasing in t at each signal. Define
$$
 R_t(f)=(1-t)E_0|f(X)-Y|+tE_1|f(X)-Y|,\qquad
 D(t)=R_t(x_t)-\inf_f R_t(f).
$$
At $t=P(Y\ge T)$ this is ordinary MAE minus its Bayes optimum. At $t=1$ it is high-label MAE minus its own Bayes optimum. The comparator can choose an arbitrary measurable action at each signal and price. We seek a probability measure $\mu$ on the price set K with the smallest possible C in
$$
 \sup_{t\in K}D(t)^2\ \le\ C\int_K D(v)\,\mu(dv).
 \tag{1}
$$
This must work across all choices of cutoff, laws and ordered reports. Each user reads a **different point** on a common forecast path. Simultaneous improvement on both errors by a **single report** is a further task. For units with physical range B, clip reports to that range and multiply the right side by B.

The proposed sharp constant on $[0,1]$ is **6.66901763**, rounded. Our design has three parts.

* Each endpoint receives about **18.33%** of the probability.
* A constant density covers the entire interval and accounts for about **59.98%**.
* Additional probability, about **1.68% on each side**, lies inside the first and last 2.10% of the price range. This part is continuous. Its exact form follows a scalar differential equation given in [the proof](class-proof.md).

Applying the previous theorem to a population with class probabilities one half and scaling the losses gives 8. A bound of 6 based on unit endpoint masses and uniform interior density 4 fails. The reason is an interaction between errors at different signals.

### A counterexample to the factor 6

Take T just below one and two signals L and R. Half of the low class has signal L and label immediately below T. The rest of the low class has signal R and label zero. All high labels equal one with signal R. At L issue zero through a small price t inclusive, then issue the correct label. At R issue zero below t and one thereafter. The Bayes decision at R switches at 1/3.

As t tends to zero from above and the low label at L tends to one, the regret at t tends to one. The left endpoint costs $1/2$ and the right endpoint costs zero. Uniform density 4 contributes
$$
 4\int_0^{1/3}(.5-1.5v)\,dv=1/3.
$$
Thus squared worst regret tends to one while the proposed integral with total mass 6 tends to 5/6. It is possible to give each endpoint its individually necessary weight and still fail. Reversing the classes and prices gives the other edge.

## A reduction to at most two signals

Use the [binary decomposition](price-design.md) at a fixed physical cutoff s. Work below T first. Dominate the two signal laws by their sum and denote their densities by p and q. These integrate separately to one. At a given signal the cost of saying $Y>s$ minus the cost of saying $Y\le s$ is
$$
 (1-v)A-vq,\qquad A=p(2P_0(Y\le s\mid X)-1),\quad |A|\le p.
$$
For a price t at which the answer is wrong we need only errors forced at other prices by monotonicity. Discard all others, which can only make (1) easier. Each forced profile can be written as a positive sum of these types.

| Type | Low mass used | High mass used | Regret forced at v by a mistake at t |
|---|---:|---:|---|
| Switch at $r\in[0,1]$ | r | $1-r$ | $1_{\{v\ge t\}}(r-v)_++1_{\{v\le t\}}(v-r)_+$ |
| Within the low class | 1 | 0 | $1_{\{v\le t\}}(1-v)$ |

For $A\ge0$ use switch $r=A/(A+q)$ with mass $A+q$, skipping zero mass. For $A<0$ the optimal answer is always yes. Decompose an erroneous no into mass $-A$ of the within-class type and q of the switch at zero. This spends at most p and q. At or above T use the reflected construction, retaining the switches and replacing the within-class type by high mass one with cost $1_{\{v\ge t\}}v$. There is only **one** within-class direction at each s.

Denote the forced profiles by $f_i(v;t)$. For any nonnegative coefficients $a_i$ using at most one unit of each class mass, the test is
$$
 \left(\sum_i a_i f_i(t;t)\right)^2
 \ \le\ \sum_i a_i\int f_i(v;t)\,\nu(dv),\qquad \nu=C\mu .
 \tag{2}
$$
Indeed the actual error equals the left quantity before squaring at t and dominates the forced errors elsewhere. Integrate over s and apply Jensen on the unit physical interval. Conversely realize each switch as its own signal, with labels zero and one in its respective classes and with the indicated conditional signal masses. At a within-low signal use a low-only truth approaching one with T approaching one. At a within-high signal reflect. Give unused class mass a perfectly predictable signal. Issue each erroneous action over the interval forced by t and the correct action elsewhere, taking a Bayes tie either way. This realizes (2) in the limit. There is never a requirement to make T approach opposite endpoints in a single example.

For finite mixtures, left minus right in (2) is convex in the coefficients. A maximum occurs at an extreme point of the nonnegative polytope with two mass inequalities. Assign the within-low type low fraction 1 and the within-high type low fraction 0. There are two cases for nonzero vertices.

1. One type of fraction r with coefficient $1/\max(r,1-r)$.
2. A pair with fractions $r<1/2<u$ and coefficients $(2u-1)/(u-r)$ and $(1-2r)/(u-r)$, respectively.

Both mass inequalities bind in case 2. Zero coefficients reduce to case 1. For measures on the continuous switch interval, split each mass element onto its adjacent grid points in proportions preserving its low fraction. The switch profile is uniformly Lipschitz in r for t fixed. Pass to a dense grid while keeping the separate within-class type unchanged. Unused mass in case 1 can go to a second signal with no errors. This proves the two-signal reduction.

## Exact finite menu

For finite K the profiles are piecewise affine in r with knots at the menu prices. Therefore masses can be split exactly onto $K\cup\{0,1\}$, preserving both resources and the entire vector of errors. For each target t and each side of T, enumerate the pairs and singletons above. Minimize total mass of $\nu$ subject to (2) and nonnegativity. Every constraint is linear. Necessity and sufficiency show this linear program gives the exact optimum even for arbitrary bounded physical regressions.

The [implementation](../experiments/class_design.py) starts from severe violations for uniform weighting and adds the most violated remaining inequality for each t. Normalize each positive row by its error at t. Its t coefficient is then one. Any residual numerical deficit can be covered by increasing just that mass. Dual weights on the retained constraints, rescaled so each column has total at most one, supply a lower bound. The search terminates after finitely many additions in exact arithmetic.

For increasingly fine menus containing the endpoints, the optimal constants converge to the continuous one. To see the upper bound, move continuous mass between consecutive prices to their endpoints, preserving its location in expectation. Each forced profile for a menu t is convex in v inside such a gap, and its endpoint values are at least the one-sided limits. This cannot decrease its integral. Conversely take any weakly convergent subsequence of finite optimal measures and approximate each fixed t by menu points. The forced profiles are bounded and upper semicontinuous jointly in $(t,v)$ because the indicators use closed sets and multiply nonnegative continuous functions. Apply the upper bound of the Portmanteau theorem to the product of the point mass at the approximating price and the design measure, along a subsequence with convergent total masses. The limit satisfies (2) at every t for every pair and singleton. Compactness and the uniform upper bound give the assertion. The proof gives no rapid rate for uniform grids.

## Checks and implementation

The [independent calculation](../experiments/class_checks.py) builds two-signal laws by intersecting lines of tied actions at each price in the square of low and high conditional signal probabilities. For each law it enumerates every ordered binary report at each signal, including the limiting low-only or high-only physical errors. It forms the losses directly and subtracts the best action at each price. It then optimizes weights against the resulting price vectors without using the derived type constraints.

* [192 irregular and six regular small menus](../results/class_checks/menus.csv) supplied 306,682 rows, including repeated policies. The largest discrepancy with the proposed solver was below $1.45\times10^{-13}$. Across all 208 menus, 6,656 additional physical trials used four signals, concentrated random conditional probabilities and ten conditional label locations per signal. No violation occurred.
* At 161 prices the solver retained 553 of 2,138,724 inequalities in six rounds. Upper and lower bounds differed by less than $3.64\times10^{-12}$. These are numerical checks in floating point.
* [Direct integration on 257 limiting pairs](../results/class_checks/boundary.csv) matched the proposed continuum equality to within $5.45\times10^{-15}$. A [second grid check](../results/class_checks/boundary_grid.csv) tested 21,267 price and switch combinations.

| Equally spaced prices including endpoints | Optimal constant | Equal averaging |
|---:|---:|---:|
| 3 | 3.0000 | 3 |
| 5 | 3.8125 | 5 |
| 9 | 4.6718 | 9 |
| 17 | 5.2736 | 17 |
| 33 | 5.7060 | 33 |
| 65 | 6.0268 | 65 |
| 129 | 6.2485 | 129 |
| 161 | 6.3030 | 161 |

~~~sh
python -m unittest discover -s tests -p test_class_design.py
python -m experiments.class_checks
~~~

Divide the masses computed by the finite solver by its reported cost for probability weights. The continuous quadrature method approximates a smooth training integral. Finite quadrature by itself cannot protect a continuum of prices. A narrow interval of incorrect decisions can lie entirely between its nodes.

## Limits and prior work

The design works at the population level. Coupling a rare conditional law to a common one requires estimating the former, which may introduce high variance. A single expensive event can dominate a sample even if its repeated recordings are numerous.

Classification costs, cost weighting and binary-regret bounds have extensive precedents. See [the H-measure](https://link.springer.com/article/10.1007/s11634-021-00490-3), [Reid and Williamson](https://www.jmlr.org/papers/v12/reid11a.html), [Bao](https://proceedings.mlr.press/v195/bao23a.html), [Sharma](https://arxiv.org/abs/2611.23247) and the [earlier comparison](price-design.md). The narrower candidate contribution is the exact full-range design under **separately normalized physical label classes**, its within-class edge correction and the reduction to a finite menu program. No priority or peer-review claim is implied.
