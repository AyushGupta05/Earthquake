# How much can protection cost?

[Estimator and proofs](origin.md) · [Simulations](../experiments/origin_signs.py) · [Exact table](../results/origin_checks/exact.csv) · [Simulation table](../results/origin_checks/simulation.csv)

One sign indicates which direction a proposed forecast moves. Another sign indicates the direction of a large earthquake's magnitude relative to the baseline. It is zero on ordinary cases. The product is the change in absolute error on high cases in units of the move. See [the explicit magnitude example](origin.md#4-a-sharp-cost-tied-to-the-required-precision). These checks concern estimates of a fixed mean gain. They use simulated observations, never seismograms.

## Exact calculation

We enumerated the possible paths of counts in a two-by-three table. Full ordered observations that share the same counts had the same transition probabilities to the next table. For each possible marked position we reweighted the stationary path probability by the ratio of actual to assumed likelihood at that position. The calculation includes the chance of **each** position being the original one. It does not assume that the positions are equally probable given the path under an incorrect model.

For n=4 observations, half of labels high in the population, a conditional sign agreement parameter of .8 and a correctly specified five-state path, direct MSE was .08500. The path mean achieved .07001. Clipping each measurement toward the average by one within-path standard deviation produced bias −.00540 despite the correct model. With the same limit, the constrained adjustment had bias below $10^{-14}$ in absolute value and MSE .07210. Halving the limit gave .07677. The theoretical radii were so large at this size that the result coincided with averaging. Across all the exact tests, the largest mean drift under the constrained rules was below $4\times10^{-15}$.

## Larger simulated panels

We varied the number of observations, high frequency and computation independently. Each of 72 scenarios used 4,096 repetitions. The simulator draws the count of mixed-sign pairs in a random matching, the number exchanging labels and the composition of both switched subsets using hypergeometric and binomial draws. It preserves the two margins. The observed position is random and each branch starts at that position. At independence all 18 estimates of the unprotected path risk were within 1.76 Monte Carlo standard errors of the exact stationary formula.

The following example has 65,536 rows, 8,192 expected nonzero labels and 512 states. The assumed model is independence. The unit of MSE is the direct estimator's population risk at independence, $m/n^2$. Numbers above one are possible. The critical tilt is $\sqrt{2\log(512)/8192}$. Double uses twice that tilt. Strong uses .8.

| Estimate | Independent | Critical | Double | Strong |
|---|---:|---:|---:|---:|
| Observations | .9874 | 1.012 | .972 | .925 |
| Average of path | .00581 | 12.335 | 49.350 | 5,181.490 |
| P162 count | .00585 | 11.831 | 21.542 | 21.532 |
| P162 precision capped at four | .00848 | 7.226 | 8.105 | 8.066 |
| P163 observed second moment | .00616 | 10.574 | 14.874 | 14.841 |
| P163 centered variation | .00610 | 10.796 | 15.632 | 14.532 |
| One path standard deviation | .1522 | 2.000 | 2.098 | 18.772 |
| Half a path standard deviation | .4142 | 1.254 | 1.246 | 5.384 |

The observed-second-moment standard errors across these columns were .00037, .045, .117 and .113. The theoretical protection helps a great deal relative to the unprotected path under severe error and is still much worse than direct measurement there. The tighter empirical limit retains much less of the gain at independence. This is the tradeoff the [constrained-risk result](origin.md) addresses. Its leading constant describes a growing-scale worst case, not an accurate numerical prediction for these sample sizes.

## Reproduction

From the research directory run the commands below. When reading the simulation CSV in pandas, preserve the literal string `null` in the condition column with `keep_default_na=False, na_values=['']`.

~~~sh
python -m unittest discover -s tests -p 'test_origin*.py'
python -m experiments.origin_signs
~~~
