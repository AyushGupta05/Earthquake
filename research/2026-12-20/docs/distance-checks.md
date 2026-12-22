# Numerical checks of the cutoff score

[Proof](distance-score.md) · [Plan](protocol-273.md) · [Code](../experiments/distance_checks.py) · [Simplex](../results/distance_score/simplex.csv) · [Examples](../results/distance_score/witnesses.csv)

We compared all 245,025 ordered pairs of five-point laws in eighths for each of seven scores. Each pair used the same cost-weighted absolute loss with high weight two. The largest discrepancy between direct expected excess and the closed form was below $2.67\times10^{-15}$. No proposed bound failed. The worst regret over such a coarse grid reached the trivial diameter bound of four, so these checks say little about useful constants near zero. For absolute distance, the largest ratios of the scaled cost expression to score excess and in the opposite direction were 2.220 and 16.935 after upward rounding.

The 121 examples with varying resolution check a different failure mode. Here are selected cases at $h=2^{-24}$. Each uses its own pair as in the proof. The last column divides regret by the square root of score excess. Small excess can arise in several ways, so the absolute sizes across rows are not a ranking of training methods.

| Response | Score excess | Decision regret | Ratio |
|---|---:|---:|---:|
| Signed magnitude | $7.45\,10^{-9}$ | .05000006 | 579.26 |
| Quarter power, positive side | $5.96\,10^{-12}$ | $5.25\,10^{-5}$ | 21.50 |
| Square root, positive side | $1.43\,10^{-10}$ | $4.31\,10^{-5}$ | 3.61 |
| Power .75, positive side | $2.98\,10^{-12}$ | $1.69\,10^{-6}$ | .98 |
| Absolute distance, positive side | $2.98\,10^{-12}$ | $2.10\,10^{-6}$ | 1.22 |
| Squared distance | $2.98\,10^{-30}$ | $1.70\,10^{-8}$ | $9.86\,10^6$ |

In the critical case we set the survival on $[2^j h,2^{j+1}h)$ to $2^{-j/2}$ up to one. Relative to a point mass at $h$, each interval contributes exactly $h$ to squared CDF distance and $(\sqrt2-1)\sqrt{h}$ to the square-root moment. The number of intervals is proportional to the logarithm in the proof.

The first run chose the minimum of floating-point expected costs. Some action pairs a distance $2^{-127}$ apart looked tied. The [correction record](../results/audit/corrections.json) preserves the original version. The reported examples choose the weighted median by cumulative probability, check its location and verify the cost from direct sums.

~~~sh
python -m experiments.distance_checks
python -m unittest discover -s tests -p 'test_distance*.py'
~~~
