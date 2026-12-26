# Two adaptive queries from symmetric starting information

[Question and design](protocol-232.md) · [Proof](report-sequential.md) · [Solver](../experiments/two_queries.py) · [Independent enumeration](../experiments/two_query_checks.py) · [Results by first query](../results/two_queries/first.csv)

The [Sandwich paper](https://page.mi.fu-berlin.de/rote/Papers/pdf/The%2Bconvergence%2Brate%2Bof%2Bthe%2BSandwich%2Balgorithm%2Bfor%2Bapproximating%2Bconvex%2Bfunctions.pdf) by Günter Rote describes the endpoint and subgradient observations and the vertical error criterion. Page 19 asks explicitly about the symmetric case with two evaluations left. Our proposed solution places the first query at **.3431427509** or its reflection. If the first query were at the midpoint, an adversary could leave two equally difficult intervals. The last query could help only one. Moving the first point away from the center reduces this risk until the larger interval becomes challenging even with another query.

## An example in risk coordinates

Take the observed endpoint risk pairs to be $(0,1)$ and $(1,0)$. A price x means giving the first coordinate weight $1-x$ and the second weight x. Both coordinates are errors to minimize. The starting maximum vertical gap is .5. In this normalization width times slope change is **two**.

| Strategy | Price or prices | Worst possible remaining gap |
|---|---|---:|
| Start in the middle, optimize the second | .5 then adaptive | .12500000 |
| Best fixed pair given endpoints | .38075606 and .61924394 | .11924394 |
| Optimize both sequentially | .34314275 then adaptive | **.09267506** |

The last row reduces worst-case loss by 25.86% against starting at the midpoint and 22.28% against the best fixed pair. For arbitrary width times slope change multiply all gaps by half that product. The fixed-pair result here conditions on both endpoint answers and counts only **additional** prices. The [unconditional fixed designs](report-results.md) count all calls.

Two possible first responses explain the optimum.

* If the oracle returns $(0,.82396748)$, the remaining uncertainty lies on the right. Choose a price close to .58192603.
* If it returns $(.20590700,.11472189)$, either child left alone will incur the same worst loss. One choice is approximately .18370611.

## Independent check

The [calculation](../experiments/two_query_checks.py) tests 1,024 regular first prices in $(0,.5]$, the analytical optimum, one third and .35. For each it enumerates all 8,385 feasible answers on a triangular grid of order 128. It evaluates the continuation in **both** children by separate bisections of length 49, using the stationary points of the one-query gap. It takes the better option after each response then the worst response. This step uses neither formula for the two hard responses. The proof bounds the shortfall from rounding a response to this grid by $1/128$.

Over **8,611,395** candidate replies, the largest shortfall in the grid maximum was .000639014 or less. The largest positive excess over the predicted maximum was below $10^{-15}$. We also evaluated both constructed replies directly, including a check on the reflected strategy. The largest recorded discrepancy in the value checks was below $10^{-15}$. Agreement on a finite grid does not establish optimality. The [separate argument](report-sequential.md) treats the continuum and the boundary cases.

## Scope and priority

The state of the problem matters. The oracle reveals an exact value **and** a supporting slope. Recent work by [Bonito et al.](https://arxiv.org/abs/2606.04190) studies reconstruction and optimal sample choice from point values. That paper and the [approximation literature](report-results.md#how-close-is-this-to-earlier-work) are substantial prior art. I searched for optimal sequential partitioning, minimax information, adaptive convex recovery, slope or support queries, Sandwich variants and follow-up work citing Rote. I did not locate the same two-query solution. This does not establish a first solution.

In the earthquake application, a pair of measured errors is itself uncertain. A neural fit need not return an optimal pair for a stated price. These numbers concern a benchmark for planning evaluations under exact feedback. They supply no estimate of a magnitude improvement.

## Reproduce

~~~sh
OMP_NUM_THREADS=1 python -m experiments.two_query_checks --trials 1024 --divisions 128
python -m unittest discover -s tests -p 'test_two_queries.py'
~~~
