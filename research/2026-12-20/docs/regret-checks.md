# Independent checks of the robust decision rules

[Plan](protocol-234.md) · [The proposed characterization](regret-order.md) · [Converse](regret-converse.md) · [Proxy distribution](regret-proxy.md) · [Forecasting test](regret-results.md)

All calculations here are artificial probability examples. The [forecast experiment](regret-results.md) separately tests how well the proposed rule predicts observed earthquakes. The simulations below are fallible checks of the code and the proposed mathematics.

## Discrete outcomes

The [solver](../experiments/regret_order.py) accumulates positive and negative loss slopes separately. The [verification program](../experiments/regret_checks.py) instead computes expected quantile losses by matrix multiplication and subtracts the best decision available at the label locations. For the sum it can optimize over those locations, for the maximum it solves an epigraph linear program, and for intermediate powers it uses bounded scalar optimization and the original knots.

* Among [4,096 price changes](../results/regret_checks/order.csv) there were 2 to 8 laws and 3 to 13 labels per example. The norm powers were 1, 2, 3 and infinity. The five quantiles ranged from .1 to .9. The exponent used its predicted lower limit, zero, .65 or one. There were atoms and intentional ties, steps, flat prices and unequal multipliers. The largest absolute objective discrepancy was $3.33\times 10^{-14}$, individual risk discrepancy $2.67\times 10^{-15}$, and violation of any tested slope or directional inequality at most $3.56\times 10^{-15}$. The maximum backwards movement at either endpoint of the optimizer interval was below $7\times10^{-16}$ on the unit interval.
* For [two scenarios](../results/regret_checks/two.csv), 4,096 comparisons using the maximum plus a positive multiple of the sum gave no reversal. The independent program checked every label and every interior crossing between the two affine regret segments.
* [All 33 designed reversals](../results/regret_checks/reversals.csv) separated the entire second optimizer interval below the first one. There were three using the sum of the two largest of three and 30 using the maximum under exponents outside the proposed range. Random favorable cases alone would have been a weak test of the boundaries.
* The [proxy calculation](../results/regret_checks/proxy.csv) took 4,096 arbitrary ordered menus, optionally with ties or flat likelihood ratios, and constructed a probability vector on the distinct reports. At each price we directly computed loss under that reweighted law at all the reports. The largest excess over the best was $4.45\times10^{-16}$ or less. This checks weak optimality. It says nothing about uniqueness, calibration or membership in the original scenario set.

## Continuous bins

The [two-law solver](../experiments/regret_median.py) minimizes the larger of two excess weighted absolute losses. It brackets the root between the two weighted medians, isolates one side of the high threshold and one histogram interval, then uses the quadratic structure there. The [independent check](../results/regret_checks/histogram.csv) integrates absolute distance directly on pieces split by the threshold and proposed report. It minimizes each law's loss and then the maximum excess with independent scalar searches. There were 1,024 sets of inputs, each evaluated with and without division by total price weight. The maximum discrepancy of the reported value was below $2.94\times10^{-13}$. In all cases the objective at the proposed report was no larger than that at the bounded search result, within floating-point error and search tolerance.

~~~sh
python -m experiments.regret_checks --trials 4096 --hist 1024
~~~

The [next checks](reversal-results.md) remove the two-law restriction and include separate neural model outputs.
