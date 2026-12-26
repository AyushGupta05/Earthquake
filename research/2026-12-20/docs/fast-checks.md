# How early switching breaks down and what a little slack buys

[Study](protocol-190.md) · [Main argument](fast-recovery.md) · [Numerical reference](../experiments/fast_switch.py) · [Checks](../experiments/fast_checks.py)

The proposed result has three parts. Switching as early as possible under a covariance constraint can be unsafe for a wrong model. Reserving a small part of the budget for testing the actual disagreement can help. Extreme values of an intermediate product can also make the weights themselves unstable. These checks use constructed laws with known means.

## All the observations contradict the model

With n independent binary trials under the model, success probability p and test factor $Y/p$, consider the wrong model with every trial a failure. On this input a procedure attaining the exact full-switch level must give almost all its weight to the model. We compare it with one that reserves 1% of the budget for the discrepancy test. The total covariance fraction allowed under a correct model is .25.

| n | Increase in required product | Squared error forced by exact optimality | Squared error with reserve |
|---:|---:|---:|---:|
| 8 | 1.41% | .49268 | .49104 |
| 32 | 1.47% | .84774 | .84708 |
| 128 | 1.49% | .96018 | 0 |
| 512 | 1.49% | .98993 | 0 |
| 8192 | 1.49% | .99937 | 0 |

The exact-risk column is the squared bias forced on the all-failure input, attained without randomization. Each experiment uses p corresponding to its own threshold. These are different, closely spaced null laws, so view the [54 cases](../results/fast_checks/dropout.csv) as a check of the lower construction. The direct sample mean is exact here. The reserve cannot be relied on to overcome model bias at 32 observations.

## What if the total residual is zero?

The second [counterexample](fast-recovery.md#5-why-modifying-intermediate-products-matters) uses two types of input. Both measured and supplied means average to exactly zero. The nonzero error comes from treating positive and negative residuals differently. The guard never fires. Divide squared error by the leading worst-case scale $2\log(1/\eta)/n$ at $b=1,M=n$.

| Number of groups in the formula | Without modification | With logarithmic continuation |
|---:|---:|---:|
| $10^4$ | .458 | .220 |
| $10^8$ | .663 | .000207 |
| $10^{16}$ | .920 | $1.23\times10^{-11}$ |
| $10^{32}$ | 1.259 | below $10^{-20}$ |
| $10^{64}$ | 1.722 | below $10^{-50}$ |
| $10^{256}$ | 3.262 | below $10^{-240}$ |

These are evaluations of a [two-count formula](../results/fast_checks/opposing.csv), **not observed data**. No array on that scale was allocated. The independent calculation centers integration at the mode and truncates the Gaussian coordinate at 48 in absolute value. It uses high precision to subtract nearly equal weights. Doubling the nodes per interval from 12 to 24 changed the raw ratios by less than $10^{-14}$ in relative terms and the modified ones by less than $10^{-10}$. This is a numerical comparison. The analytic argument gives the divergence.

## Finite counts of rare events

For 4,096 independent Bernoulli outcomes the supplied expected count is eight. Here the rules see exactly the same data. Give the new rule a quarter covariance budget and use the default reserve. Apply a factor whose odds multiplier is 16, or 1/16 and 16 with the two responses equally weighted after clipping. Each is normalized to mean one at the supplied probability. The guard comparator uses only the reserved part. The table gives squared errors for estimating the **total**.

| True expected count | Measured | Model | Guard | Odds 16 | Both odds |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 64 | 64 | 63.84 | 15.96 |
| 1 | 1.00 | 49 | 49 | 48.86 | 13.82 |
| 8 | 7.98 | 0 | below .001 | .083 | .195 |
| 16 | 15.94 | 64 | 64 | 52.09 | 45.98 |
| 64 | 63 | 3136 | 2642.51 | 63.00 | 782.48 |
| 128 | 124 | 14400 | 124.02 | 124.00 | 124.02 |

Selection of a useful test still matters. Missing in one direction is expensive. Averaging the responses can weaken the useful one substantially. At a true count of 16, measuring directly is substantially better than every model-assisted entry. We evaluated [1,750 cases](../results/fast_checks/sparse.csv) by summing the known binomial probabilities. At a correct supplied value the maximum absolute bias was below $1.83\times10^{-13}$.

## Verification and scope

The [720 deletion panels](../results/fast_checks/stability.csv) include all zeros, all ones, repeated factors, and factors spanning hundreds of log units. The largest measured ratio to the deterministic deletion allowance was .582 rounded upward. In [48 vector experiments](../results/fast_checks/vector.csv) we enumerated all binary outcomes for three to six independent groups with twelve coordinates, some exactly redundant. The largest norm of the bias was below $3.2\times10^{-18}$. The minimum eigenvalue of the covariance allowance minus actual covariance was greater than $-5.5\times10^{-18}$.

The reference implementation finds the interval above the specified product, integrates the remaining polynomial using [P187](resolvent-computation.md) and uses log antiderivatives inside that interval. A test with 30 successes of 31 located a crossing closer to one than double precision can resolve. It now assigns the uncertain boundary to the analytic integral. The implementation is intended for checking formulas and small panels, with repeated factors compressed. It does not certify roundoff or the exact mathematical switch under arbitrary floating-point inputs. The earthquake comparisons in [P189](protocol-189.md) use the earlier, unmodified rule.

~~~sh
python -m experiments.fast_checks
python -m unittest discover -s tests -p 'test_fast_switch.py'
~~~
