# Checking shortfall audits when the reference can optimize

[Plan](protocol-253.md) · [Library result](shortfall-library.md) · [Inverse result](shortfall-inverse.md) · [Sharp constants](shortfall-complexity.md) · [Tables](../results/tail_queries)

These are numerical tests of proposed mathematical results. They cannot establish priority or prove the continuum claims. The experiment uses generated finite losses.

## Finite laws

We generated 2,048 problems with one to four populations, one to three reference actions per problem and one to eight atoms per population and action. Both discrete ties and continuous random values occur. Loss bounds were .5, 1 and 7. Tail fractions include point intervals, .01, .05 and 1. Deterministic seed pairs [253, i] identify the cases in [finite.csv](../results/tail_queries/finite.csv).

* The [candidate grid](../experiments/tail_edges.py) used 26,595 scenarios. For each, make the actual mixture, sort each action's losses and integrate the largest prescribed fraction with ties. Compare the maximum over this grid against the independent [reference-threshold algorithm](../experiments/paired_shortfall.py) for each action followed by maximization over actions. The maximum error across the comparisons, witness replay and tolerance bounds was $1.34\times 10^{-14}$ or less.
* Tolerances of .1%, 1% or 5% of the upper loss bound reduced the total number of queries to 19,480. In 84 problems a deterioration above $10^{-10}$ would have been missed in part by the smaller grid alone. All were covered by adding the interpolation error. For 13,479 edges with up to eleven knots we also checked the number of samples by subset enumeration.
* In the first 256 problems we issued up to four random grid queries and two additional convex combinations of grid points. The [two linear programs](../experiments/tail_library.py) gave different lower and upper endpoints by more than $10^{-9}$ in 160 cases. We turned the extremal solutions into actual two-point loss distributions, re-integrated their mixtures and recovered both the replies and the claimed extrema. The maximum error including containment of the true regret was below $2.2\times10^{-13}$.
* For every random problem the [single-comparator reconstruction](../experiments/tail_inverse.py) recovered an admissible pair of loss distributions for seven queried values and recovered the entire pure-line interpolant at additional random locations. The maximum discrepancy was $4.61\times10^{-11}$ or less.

## Worst possible error after k intervals

The [construction](../experiments/tail_complexity.py) returned actual loss laws for 234 settings and achieved the proposed gap on each interval. We independently optimized the curvature cost by dynamic programming over ordered kink subsets. This finite set included the proposed kinks **and** additional fixed grid values for the search. It can find a counterexample on that grid. It is not a global optimization over continuous positions.

The independent cost calculation uses the fact that two kinks $a<b$ of weights $w_a,w_b$ have a shared boundary x minimizing $w_a/(x-a)+w_b/(b-x)$. Its optimized contribution is $(\sqrt{w_a}+\sqrt{w_b})^2/(b-a)$. This removes every interior boundary. Add the costs to the endpoints and solve for the lowest-cost ordered sequence of k kinks.

Among the 117 pair settings, 53 used a kink at p and 64 used the alternative split. The maximum absolute discrepancy across the direct witness, reflection check and alternative finite optimization was below $1.16\times10^{-15}$. Here are worst-case interval lengths for unit loss range. The pure column allows the tail fraction to vary from .01 to 1 on one population. The pair columns vary population shares at fixed fraction. A budget of k intervals uses $k+1$ values including endpoints.

| k | Pure | Pair at .01 | Pair at .50 |
|---:|---:|---:|---:|
| 1 | .818182 | .990000 | .500000 |
| 2 | .259747 | .354131 | .085786 |
| 5 | .045255 | .055004 | .014035 |
| 10 | .011462 | .013960 | .003464 |
| 25 | .001841 | .002241 | .000555 |

## Implementation notes

The first run stopped at seed 154, where averaging values at the loss cap returned both 7 and the floating-point number immediately below 7. This made an endpoint ratio numerically indeterminate. Normalize to the stated bound within 32 machine epsilons of 1. A second run at seed 467 exposed two interpolations differing in their last digit at a tolerance of .025. We retain the actual grid gap. In subset verification three counts fell on opposite sides of such ties. Each count lies between the exhaustive optima at the tolerance plus and minus 32 machine epsilons times the loss bound. Both discovery seeds are [regression tests](../tests/test_tail_queries.py). Two final runs produced byte-identical tables.

Run from the research directory with the Python environment in the [training guide](fresh.md).

~~~sh
python -m unittest discover -s tests -p test_tail_queries.py
python -m experiments.tail_checks
~~~

The [implementation](../experiments/tail_checks.py) uses floating point. The linear programs use HiGHS and check attained residuals. Very close knots or extremely small probabilities can be numerically ill-conditioned. The results concern the sampled designs and the stated comparator class. A good approximation to the optimum over a library does not imply good performance on new data.
