# Numerical checks on the switch and its price

[Theory](resolvent.md) · [Numerical method](resolvent-computation.md) · [Code](../experiments/resolvent_checks.py) · [Protocol](protocol-186.md)

The question is how early a model can be overridden while limiting the variance of **estimated differences in error**, assuming the supplied means and tests are valid. These small experiments have known answers. They say nothing by themselves about how often the model is wrong in real use.

## An optimizer that does not use the formula

On the binary example, sum the squared estimator at each possible number of successes under the binomial law. Fix the all-success weight at one. The sum is a quadratic form with only neighboring weights coupled, since among s successes a success sees s−1 others and a failure sees s. We eliminated the other weights in exact rational arithmetic, then separately averaged products over subsets and evaluated the proposed closed form.

All [45 solutions](../results/resolvent_checks/optimizer.csv), for one through 63 other measurements and five probabilities, agreed **exactly**, both in the weights and the attained price. The covariance price equaled the sum of mean squared weight and sensitivity to replacing a group. The best function of the product was strictly worse in all 40 tests with at least two others. In [64 separate floating-point trials](../results/resolvent_checks/threshold.csv) up to 4,095 others, the maximum absolute difference between the target fraction and direct variance at the theoretical threshold was below $1.02\times10^{-13}$ before the numerical adjustment.

For 31 others and a quarter budget, the level falls from 11.77043 to 10.14675, a **13.8% reduction in the required product**. That is a single-test inequality. It is neither a prediction error reduction nor a guarantee at the same level for a mixture of tests.

## Several outcomes and tests

We [enumerated 126 settings](../results/resolvent_checks/vector.csv) with two to eight independent, nonidentical groups. Each result uses three measurements per group with an exactly singular covariance matrix. There are dependent evidence columns, including all ones, all zeros and factors with expectations below one. The largest bias norm was below $3.45\times10^{-16}$. The smallest eigenvalue of the covariance allowance less the actual covariance was above $-1.69\times10^{-15}$.

The [48 parity settings](../results/resolvent_checks/parity.csv) include two different averages of product tests on fair bits. In one of these, with 257 other groups and budget .25, the variance ratio of an uncorrected rule using the averaged product reached **7.235**. Averaging over how many factors to retain brought it to **.06274**. The second version shares each group's likelihood factor across the different possible omissions. It gave 3.692 and .06298 respectively. The uncorrected numbers use P183's single-product response.

## Numerical integration

We evaluated the [whole Bernstein basis](../results/resolvent_checks/basis.csv) at each of 18 sizes. At degree 16,383 there were 616 nodes versus 8,192 for a rule exact on every such polynomial. The largest measured relative discrepancy was $8.03\times10^{-13}$, above the mathematical quadrature bound of $6.90\times10^{-15}$ **which excludes floating-point effects**. We did not certify those effects. The reference integrator uses blocked sums of logs from the two sides. Tests include factors at zero, contradictory evidence, and very large factors. The order bound for the number of nodes addresses a class of fixed quadrature rules, not the complexity of every algorithm for forming the weights.

Run from the study directory with the project environment.

~~~sh
python -m experiments.resolvent_checks
python -m unittest discover -s tests -p 'test_resolvent.py'
~~~

The [next regression](protocol-188.md) and [earthquake](protocol-189.md) experiments compare gain estimates and their consequences for selected forecasts separately.
