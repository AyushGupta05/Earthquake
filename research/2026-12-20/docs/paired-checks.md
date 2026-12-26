# Can discrepant station forecasts be useful together?

[Method](paired-oracle.md) · [Experiment](protocol-156.md) · [Source](../experiments/edge_checks.py) · [Tables](../results/edge_checks)

**Two lessons.** In the example below, learning a separate weight for each comparison improves on the best scalar blend. A simpler single-reference procedure beats it. The protection against a bad model can be extremely slow to engage. These calculations concern measurement error under specified probability laws. No earthquake results enter.

## One label, two noisy measurements

Let the common label Y be a sign with mean $\mu$. A station j sees only $Z_j=YE_j$. The independent signs $E_j$ have means .8 and .4 and are independent of Y. Thus under the right prior its forecast of Y is

$$
m_j=\frac{\mu+r_jZ_j}{1+\mu r_jZ_j},\qquad r_1=.8,\quad r_2=.4.
$$

Each station contributes one half. The reference forecasts zero at both stations. Four alternatives give the fixed pairs $(1,1),(1,-1),(-1,1),(-1,-1)$. Against zero, the realized gain of an action d on absolute error is $dY$. Its conditional expectation is $dm_j$. Forecasts use different information even when the observed labels agree. For the decision $(1,-1)$, the observed gain at the group level vanishes identically. The model gain still varies. For $(1,1)$, the two model gains average useful information. This produces genuinely different optimal coefficients.

Each independent group has eight possible states. For four groups we counted all 4,096 paths with their probabilities. At larger n we used 2,048 Monte Carlo paths, each in a single order. The [table](../results/edge_checks/stations.csv) gives risk for ordered differences across the five actions including self-comparisons. Below, the entries are n times this risk with the right prior $\mu=0$.

| Groups | Observed | Integrated | Learned scalar | Single reference | All pairs | MC standard error of all pairs |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | .8000 | .3200 | .3229 | .2501 | .2728 | exact |
| 32 | .8123 | .3227 | .3237 | .2122 | .2397 | .0066 |
| 128 | .8291 | .3260 | .3262 | .2123 | .2350 | .0070 |
| 512 | .8330 | .3223 | .3225 | .2007 | .2225 | .0065 |
| 2,048 | .7828 | .3220 | .3221 | .1976 | .2184 | .0067 |

The population optima under this scaling are .3200 for one common scalar and .248576 for separate coefficients **before** projection. Applying projection to those same optimal coefficients gives .2200064. This last calculation does not reoptimize after projection. The single-reference procedure has an advantage when the chosen origin reveals exactly zero coordinates. It can be sensitive to a different origin. No gate activated in the correctly specified rows in this table.

The four-group null examples include a nonzero prior, perfect and uninformative sensors. The largest absolute bias component for the predictable fits was under $10^{-14}$. A full-sample plug-in reached .05783. The finite oracle allowance is loose. At four groups in the example above it is 24.56 on a scale where the observed risk is .80.

**Wrong prior.** Set $\mu=.4$ while the model assumes zero. At 128 groups all pairs gave scaled risk 6.08 and rejected only .011% of corrections. At 2,048 groups it rejected 60.6% and reduced maximum absolute bias from .236 to .094. Scaled risk was still 15.62. For this setting, direct observation has population scaled risk $.8(1-.4^2)=.672$. A rule can converge to the right answer slowly enough to be unhelpful at realistic sample sizes.

## Sparse signs and the size of the penalty

Take the scalar lower-bound family in [Theorem 2](paired-oracle.md#4-what-if-the-mean-agreement-assumption-fails), with $a=1$ and $H=0$. Every fitted coefficient equals one. At k nonzero signs, $Q=k$ and $U=5k/8$. Zeros have no effect. Conditional on the number of hits, we can track the probability of each accepted sum s, the first two unnormalized moments of the sum V of rejected signs in each state, and the expected count of rejected hits. This avoids estimating tiny probabilities by Monte Carlo.

An accepted sign moves s one place and leaves V unchanged. On rejection s stays fixed. With mean sign $\rho$, each state of mass p and moments e and z updates to $e+\rho p$ and $z+2\rho e+p$. The final estimate is $V/n$. Integrating over the binomial count law omits at most $10^{-14}$ upper-tail probability. The [tests](../tests/test_edge_checks.py) check the recurrence against enumeration of both totals, deterministic paths through the compiled implementation, and sign reversal.

[Maximum MSE on the grid](../results/edge_checks/grid_max.csv), divided by $\pi/n$, uses departures near $\sqrt{2\log(n\pi)/(n\pi)}$ and fixed alternatives. This is a finite grid. The two endpoints and fixed quarter in this table have **no** oracle requirement. The fixed quarter uses 25% observed and 75% supplied. It differs from the adaptive variance budget in [P153](predictable-results.md).

| Groups | Prevalence | Observed | Integrated | Fixed quarter | P156 |
|---:|---:|---:|---:|---:|---:|
| 32 | 5% | 1 | 1.60 | .96 | 1.60 |
| 512 | 5% | 1 | 25.60 | 14.46 | 24.78 |
| 2,048 | 5% | 1 | 102.40 | 57.66 | 29.97 |
| 32,768 | 5% | 1 | 1,638.40 | 921.66 | 31.52 |
| 32,768 | 100% | 1 | 32,768 | 18,432 | 36.00 |

Even 29 consecutive positive hits must arrive before a correction can be withheld in this signed example at $n=256$. At $n=32768,\pi=1,\rho=1$, the direct mean has zero error. The [new estimate](../results/edge_checks/signs.csv) is .967285, incurring scaled squared error 35.07. The gate resumes corrections whenever its radius grows, including in the presence of persistent drift. A stronger version should check sustained bias even on groups it skipped.

## Reproduction and diagnostic correction

~~~sh
python -m experiments.edge_oracle
OMP_NUM_THREADS=1 PYTHONWARNINGS=error::RuntimeWarning python -m experiments.edge_checks
~~~

The initial long vector products triggered arithmetic warnings under the local NumPy backend. The implementation now uses explicit contractions for those sums and checks finiteness. With runtime warnings promoted to errors the full run passed. The largest absolute difference in all saved numeric columns between versions was $5.69\times10^{-14}$ or smaller. The two signed-law files were identical in parsed values.
