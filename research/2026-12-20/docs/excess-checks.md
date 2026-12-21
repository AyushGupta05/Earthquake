# What the simulation correction costs

[Theorems](excess.md) · [P164](protocol-164.md) · [Implementation](../experiments/excess_checks.py) · [All numbers](../results/excess_checks)

The conservative estimator almost equals the analytic model prediction when the model is correct. A plausible price in a worst-case theorem can still be prohibitive in use. A practical rule with substantially weaker guarantees did much better under serious misspecification.

## Variance in every direction

For each of $p=1/2,1/10,1/100,1/10000$ use probabilities p and $1-p$ on vectors $(1,0)$ and $(-p/(1-p),0)$. For k equal to 1, 2 and 64, let $\gamma=k/(k+1)$. The [60 comparisons](../results/excess_checks/directions.csv) use the exact covariances of the two independent contributions. Subtract the proposed covariance from that of direct observation and check the minimum eigenvalue. A negative value indicates an increase in some direction.

* Multiplying the discrepancy by $2\gamma$, by $\gamma$, or by $\gamma$ only on a positive first coordinate kept the minimum above $-3\times10^{-16}$.
* Multiplication by $2.01\gamma$ and rotating the correction out of the data axis both failed on all 12 distributions and simulation counts. The largest violations were .01979 and 1.59314.
* The lower covariance in Theorem 1 held to rounding throughout. These examples exercise its boundary and its rank deficiency. The universal necessity comes from the proof.

## A rare signed gain

A single gain is zero except with probability $m/n$. Conditional on being nonzero it is +1 with probability $(1+\rho)/2$ and −1 otherwise. Its mean is $m\rho/n$. These signs can arise from differences in absolute error on the high labels in [the lower bound](origin.md#4-a-sharp-cost-tied-to-the-required-precision). Both m and the sign law can differ between the observations and the supplied model.

We sum the binomial masses for the total high count and the number of positive signs given that count. At large n two Bernstein windows omit at most $4\exp(-48)$ probability before floating point error. All retained masses summed to one within $10^{-11}$. Integrating one panel's first and second moments suffices for any number of independent simulations. The [3,780 rows](../results/excess_checks/signed.csv) contain bias, variance and squared error separately, including changes in frequency. They are deterministic calculations.

Here $n=65{,}536$, $m=8{,}192$, the supplied m is correct and the supplied association is zero. The unit is $n^2\,\mathrm{MSE}/m$. The middle column uses $\rho=\sqrt{2\log(m)/m}$. Each row is one prespecified estimator. A lower entry is better.

| Estimator | Correct | Near boundary | Twice boundary | $\rho=.8$ |
|---|---:|---:|---:|---:|
| Observation | 1.000 | 1.000 | .999 | .920 |
| Analytic model | 0 | 18.022 | 72.087 | 5242.880 |
| Fixed half, no recentering | .250 | 4.755 | 18.272 | 1310.950 |
| Radial clipping at model SD, first formula, k=64 | .159 | 2.006 | 2.007 | 1.928 |
| Ratio, first formula, k=1 | .699 | 1.570 | 1.408 | 1.286 |
| Ratio, first formula, k=64 | .339 | 1.210 | 1.048 | .926 |
| Ratio, second formula, k=64 | .338 | 1.209 | 1.048 | .926 |
| Raw moment radius, second formula, k=1 | <.001 | 16.044 | 21.595 | 21.484 |
| Theorem 2, second formula, k=1 | <.001 | 17.899 | 36.987 | **36.903** |

The last row had normalized error $1.88\times10^{-10}$ at this null. Across the correct cases its maximum value of $n^2\,\mathrm{MSE}$ was $1.54\times10^{-6}$, far below the bound .085. But it lost by a factor of 40.1 to the measured value alone in the last column. [P165](protocol-165.md) and [P166](protocol-166.md) chose the ratio before seeing these tables. The result at a correct model gives no permission to assume correct station distributions.

Recentring changes the bias even at a correct asymmetric model. At n=4, m=2 and $\rho=.5$, simply omitting the mean correction from the ratio gave bias −.005548 on the original scale. The two recentered formulas had zero null bias up to numerical error. They need not have zero bias under a different data law.

Reproduce with `python -m experiments.excess_checks`. The output column names distinguish the first formula (`control`) and the second (`excess`).
