# How well does the limiting decision describe a finite shuffle?

**The limit can be a poor numerical approximation even with 65,536 pairs.** With a single shared cyclic shift and the nominal center of the transition, sign error averaged 19.09% (Monte Carlo standard error 0.26 percentage points). The limiting prediction is 25%. Under a completely uniform permutation of exactly the same variables, the sign error is at least 49.08% by the second moment bound. Each possible individual link has probability $1/65536$ under either shuffle.

[Plan](wave-cycle-plan.md) · [Theorem 3](wave-boundary.md) · [All estimates and standard errors](../results/wave/cycle.csv) · [Code](../experiments/wave_cycle.py) · [Tests](../tests/test_wave_cycle.py)

These are generated data. The sample size is the number of independent **high training events** with two views per event in one block. Every learner makes its decision from a single test station. The association strength is deliberately varied with size in accordance with the [prespecified formula](wave-cycle-plan.md). These comparisons hold the number of training events and the individual record laws fixed within each row.

## 1. Numerical experiment

Use the [two-list model](wave-blocks.md). Set $H=\log n$ and $n\beta^2=H+t\sqrt{2H}$. The second list is uniformly shifted by one of the $n$ possible cyclic offsets. For a trial shift $j$, compute

$$
S_j=\beta\sum_i\{Z_i u'_{i+j}+u_i Z'_{i+j}\}
$$

with indices modulo $n$. The posterior mean of the sign under equal priors is

$$
W=\tanh\left[\tfrac12\left(\log\sum_j e^{S_j}-\log\sum_j e^{-S_j}\right)\right].
$$

This follows by expanding the conditional Gaussian densities. All other terms in the log likelihood are common to both signs and every shift. The code uses two real circular correlations and stabilized sums. The [tests](../tests/test_wave_cycle.py) compare to every explicit shift on small lists and to products of the individual density ratios.

Cyclic reindexing only permutes the trial scores. Reversing the signs of both residual lists reverses the scores and $W$. Thus the distribution of $|W|$ is the same at every true shift and sign. Fix the true shift at zero and the sign at plus. Each size uses 4,096 independent draws, with common noise and contexts across its four strength choices. The reported optimal sign error is the average of $(1-|W|)/2$. By symmetry under the two signs, this equals worst-sign error for the optimal rule with fair tie breaking. A diagnostic of the empirical posterior is $E_+ W=E_+ W^2$, by posterior averaging and reflection. The largest absolute discrepancy across the grid is below 2.0 Monte Carlo standard errors of the paired difference.

## 2. The implicit reveal channel

The critical theorem gives a limiting experiment where the sign is revealed or no information is received. There the means of $|W|$ and $W^2$ both equal the reveal probability. At finite sizes partial information can separate the two means. The column $q_n$ uses $\Phi((d-H)/\sqrt v)$ with the single-pair moments in [Theorem 3](wave-boundary.md) evaluated by Gaussian quadrature. The column $q_\infty$ is $\Phi(t)$. Neither column is a finite guarantee.

| Events | $t$ | $q_\infty$ | $q_n$ | Mean absolute posterior | Mean squared posterior | Sign error | SE |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | -1.25 | 0.1056 | 0.0059 | 0.1197 | 0.0245 | 0.4401 | 0.0008 |
| 256 | -0.825 | 0.2047 | 0.1195 | 0.2749 | 0.1222 | 0.3626 | 0.0017 |
| 256 | 0 | 0.5000 | 0.4928 | 0.6006 | 0.4611 | 0.1997 | 0.0025 |
| 256 | 0.825 | 0.7953 | 0.7447 | 0.8241 | 0.7499 | 0.0879 | 0.0021 |
| 4,096 | -1.25 | 0.1056 | 0.0222 | 0.1277 | 0.0317 | 0.4361 | 0.0010 |
| 4,096 | -0.825 | 0.2047 | 0.1421 | 0.2771 | 0.1332 | 0.3615 | 0.0019 |
| 4,096 | 0 | 0.5000 | 0.4992 | 0.6140 | 0.4845 | 0.1930 | 0.0026 |
| 4,096 | 0.825 | 0.7953 | 0.7562 | 0.8380 | 0.7732 | 0.0810 | 0.0021 |
| 65,536 | -1.25 | 0.1056 | 0.0340 | 0.1386 | 0.0435 | 0.4307 | 0.0012 |
| 65,536 | -0.825 | 0.2047 | 0.1530 | 0.2876 | 0.1529 | 0.3562 | 0.0021 |
| 65,536 | 0 | 0.5000 | 0.4999 | 0.6181 | 0.4969 | 0.1909 | 0.0026 |
| 65,536 | 0.825 | 0.7953 | 0.7611 | 0.8461 | 0.7853 | 0.0769 | 0.0021 |

A fully linked sample yields error $\Phi(-\beta\sqrt{2n})$. For one uniformly mixed block, the [cycle calculation](wave-match.md) gives a TV bound between signs of $\sqrt{2}\beta/(1-\beta^4)^{3/2}$, using the difference of the two cycle generating functions and $E\tanh^2(\beta u)\le\beta^2$. Subtract that bound from one and halve, flooring at zero, to obtain the lower bound on error in the CSV. At 65,536 events and $t=0$ the linked error is about $1.24\cdot10^{-6}$.

## 3. What happens to the actual MAEs?

Use one fixed tilt 0.248658 with the posterior median specified in the [decision calculation](wave-boundary.md). Integrate the two conditional risks over a fresh one-station measurement given each training posterior. The reported values are Monte Carlo averages over training. They have the same expectation in either population. Reference overall MAE is about 0.03405022 and 95% of reference high MAE is about 0.78940271. Lower values are preferable on both.

The weighted excess equals $R-R_0+\lambda(T-0.95T_0)$ where $\lambda=0.01(e^{0.248658}-1)$. The rule minimizes this weighted criterion under the fair prior. A strictly positive **population** value would exclude every rule from the joint target. A negative value alone does not establish a feasible rule. The table reports estimates, with the excess and its standard error in millionths of one magnitude unit.

| Events | $t$ | Overall MAE | High MAE | Weighted excess | SE |
|---:|---:|---:|---:|---:|---:|
| 256 | -1.25 | 0.03409410 | 0.795194 | 60.22 | 0.17 |
| 256 | -0.825 | 0.03407540 | 0.792443 | 33.76 | 0.78 |
| 256 | 0 | 0.03399957 | 0.782036 | -71.45 | 1.80 |
| 256 | 0.825 | 0.03392854 | 0.772703 | -168.83 | 1.74 |
| 4,096 | -1.25 | 0.03409265 | 0.794985 | 58.19 | 0.32 |
| 4,096 | -0.825 | 0.03407249 | 0.792069 | 29.80 | 0.97 |
| 4,096 | 0 | 0.03399318 | 0.781234 | -80.10 | 1.90 |
| 4,096 | 0.825 | 0.03392203 | 0.771898 | -177.61 | 1.74 |
| 65,536 | -1.25 | 0.03409018 | 0.794636 | 54.74 | 0.51 |
| 65,536 | -0.825 | 0.03406750 | 0.791419 | 22.97 | 1.20 |
| 65,536 | 0 | 0.03398946 | 0.780787 | -85.08 | 1.98 |
| 65,536 | 0.825 | 0.03391879 | 0.771489 | -182.01 | 1.73 |

At $t=-0.825$, close to the limiting decision boundary, every size has a positive estimated weighted excess. At $t=0$, both estimated MAEs meet their targets throughout the grid. Thus in this experiment a count of individual match probabilities misses a large difference in performance, and even a theoretically sharp threshold leaves considerable uncertainty about the finite transition.

Gaussian likelihood moments use 128 nodes checked against 64. The policy integrates up to the median jump with 144 Gauss-Legendre nodes checked against 96, treating the remaining part by the Gaussian CDF. The lower cutoff is $-11$ in the amplitude coordinate. The largest discrepancies are below $2\cdot10^{-9}$ for the summed log-likelihood moments and $5\cdot10^{-11}$ for the individual policy integrals. These are numerical cross-checks. Only the separate [limiting policy certificate](../results/wave/boundary.csv) uses rigorous outward rounding. The error bars here describe simulation uncertainty, conditional on this constructed statistical model.

~~~sh
python -B -W error -m unittest discover -s tests -p test_wave_cycle.py
python -B -W error -m experiments.wave_cycle --verify
~~~

Exact CSV replay is specific to the numerical environment, including the random number generator. These results concern a known cyclic prior over indexed training lists. They cannot predict the gains from the earthquake experiment's constrained group exchanges.
