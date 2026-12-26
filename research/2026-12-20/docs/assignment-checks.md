# Exact tests of assignment averaging

[Derivation](assignment.md) · [Code](../experiments/assignment_checks.py) · [Tables](../results/assignment_checks)

The calculations operate on artificial finite probability spaces. No network was fitted. The numbers below describe error in estimating the benefit of changing forecasts, not error in estimating earthquake magnitude.

We formed the full probability law of the sample and the transition matrix over all ordered rows, including self transitions, all possible matchings and unmatched rows. This gives the exact lag covariances up to floating-point rounding. In each direction we compared the variance of the path average times n to the two-record calculation in Theorem 2. We separately formed the exact expectation conditional on both margins. The code checks intermediate lengths as well as those saved in the table.

| Six observations, 64 states | Interaction gap | Exact normalized variance | Two-record estimate | Infinite-length limit |
|---|---:|---:|---:|---:|
| Independent signs | 0.5000 | 0.1966 | 0.0459 | 0.1667 |
| Correlation 0.4 | 0.3621 | 0.2638 | 0.0683 | 0.2225 |
| Correlation 0.8 | 0.1098 | 0.6187 | 0.2330 | 0.5721 |
| Correlation 0.98 | 0.0101 | 0.9569 | 0.8145 | 0.9505 |

Each row uses one interaction standardized to variance one before averaging. The limit still has sampling error because the margins vary. A small panel can sit far above the two-record estimate. The gap-dependent bound is conservative and can exceed one.

The [spectral table](../results/assignment_checks/spectra.csv) has 234 entries for 26 experiments. They include two different label frequencies for the same 2-by-3 compatibility, panels of up to 7,776 ordered states and budgets up to 256. The largest ratio of the operator discrepancy to its bound in the saved entries was 0.407 or less. Maximum entrywise detailed-balance discrepancy was below $10^{-17}$. The [one-label insertion](../results/assignment_checks/insertion.csv) identity agreed to within $4.6\times10^{-15}$ over 40 comparisons to explicit enumeration, including duplicate labels.

## A wrong compatibility

In the [four-observation example](../results/assignment_checks/signs.csv) with signs X,Y and $E[XY]=0.8$, estimate that correlation. Use a 64-state path starting at the observation. The ordinary empirical mean has MSE 0.090.

| Correlation assumed | Mean estimate | MSE | Actual improvement | Mean within-path variance |
|---|---:|---:|---:|---:|
| 0.8 | 0.800 | 0.0656 | 0.0244 | 0.0244 |
| 0 | 0.214 | 0.4295 | −0.3395 | 0.2087 |
| −0.5 | −0.124 | 1.0888 | −0.9988 | 0.1131 |

The diagnostic can be positive even when the estimator is seriously biased. This is the motivation for [P162](protocol-162.md). For the empirical comparisons we keep the observed-label baseline in the tables.

Run from the research directory.

```sh
python -m experiments.assignment
python -m experiments.assignment_checks
```
