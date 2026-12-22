# Checks of decisions from weighted means

[Proposed bounds](threshold-means.md) · [Plan](protocol-267.md) · [Generator](../experiments/threshold_examples.py) · [Checks](../results/threshold_means/checks.csv) · [Two-law example](../results/threshold_means/ambiguous.csv) · [Transport example](../results/threshold_means/shells.csv)

The 14,523 cases, including the same random distributions at several training weights and perturbation sizes, gave **87,138 cost-sensitive decisions**. We compared every decision to its minimum over the entire grid by direct multiplication of the outcome probabilities and loss matrix. No bound was exceeded by more than $6.44\times10^{-15}$ in these finite examples. This is a numerical check on the derivation. It tells us nothing about prediction accuracy at a seismic station.

## Perturbing all the forecasts independently

The table shows the maximum in each column, which can come from different cases. Risk includes the high contribution multiplied by a premium of up to 64. There is no normalization by the total cost weight. The survival error is scaled by the expected absolute distance to the cutoff. The last column divides each case's regret by its own proposed upper bound before taking the maximum.

| Noise half width | Stop-loss error | Scaled survival error | Regret | Fraction of upper bound |
|---|---:|---:|---:|---:|
| 0 | $6.44\times10^{-15}$ | $5.83\times10^{-15}$ | $4.45\times10^{-16}$ | — |
| $10^{-8}$ | $7.75\times10^{-8}$ | $9.91\times10^{-7}$ | 0 | 0 |
| .0001 | .000780 | .00940 | .03755 | .1344 |
| .03 | .2230 | .4550 | 59.91 | .2811 |
| .3 | 1.350 | 1.466 | 82.85 | .2742 |

The displays round nonzero error maxima upward. The last column is rounded to nearest. With exact reports, the largest difference between the two ways of computing the inputs was under $2.67\times10^{-15}$. Exact input is an idealization. Large measured regret at high prices is a reason to check the learned models directly.

## Two stress cases

* At separation parameter $2^{-40}$, the entire forward mean curves differed by just $8.27\times10^{-13}$ or less. Their optimal actions were $-1$ and $+2^{-40}$, and the lower bound for a common decision was .04 to displayed precision. The reverse query still differed by about .170. The [plan](protocol-267.md) and the executable check include a conservative lower bound $.04(1-d)$. Direct evaluation of the two-law mixture yields the sharper $.04(1+d)$ as shown in the derivation.
* The mean-preserving spreads on 10, 20 and 40 disjoint interiors gave ratios of Wasserstein distance to maximum report error of 1.57, 3.15 and 6.29, respectively. The additional reverse report was exactly equal in these cases. A decision can be much easier to approximate than an entire distribution in that distance.

~~~sh
python -m experiments.threshold_examples
python -m unittest discover -s tests -p 'test_threshold_means.py'
~~~
