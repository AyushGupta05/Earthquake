# What happens when the supplied means are wrong?

[Design](protocol-182.md) · [Guarantees and proof](power-recovery.md) · [Implementation](../experiments/power_rule.py)

**A finite sample can favor either component.** The protective switch helps when the supplied means are badly wrong and the other weight ignores a growing discrepancy. It can wait far too long for evidence. At a small expected count, even the combined estimator can have more than twice the error of simply reporting the sample.

## Counts of rare observations

In 4,096 independent trials each measurement is one or zero. The model supplies the same probability on every trial. We use a bound of one on the absolute residual, power $a=1/2$ and budget $\eta=1/4$. Entries are expected squared errors for estimating the **total**. The smooth and guard columns each use the whole budget. The combined rule takes the larger of two weights computed with half that budget.

| True expected count | Model count | Measure | Use model | Smooth | Guard | Combined |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 64 | 0 | 4096 | 0 | 0 | 0 |
| 1 | 1 | 1.000 | 0 | .074 | <.001 | .037 |
| 8 | 1 | 7.984 | 49 | 15.004 | 49.000 | 17.319 |
| 8 | 8 | 7.984 | 0 | 1.787 | <.001 | .927 |
| 8 | 128 | 7.984 | 14400 | 7.984 | 7.984 | 7.984 |
| 64 | 8 | 63 | 3136 | 63 | 2178.236 | 63.000 |
| 64 | 64 | 63 | 0 | 15.471 | <.001 | 7.833 |
| 512 | 8 | 448 | 254016 | 448 | 448 | 448 |

For the indicated budget and power, the guard changed the smooth half-budget answer with probability below .00001 in every design in the [count table](../results/power_trials/sparse.csv). With the correct count of 64, letting the current label affect its own combined weight produced a bias of −.1225. Across all count designs with correct means and all parameters, the corresponding maximum absolute bias was .1470. Leaving it out reduced this to under $10^{-13}$ at numerical precision. Measuring nothing always has zero error under the exact model. The objective is to preserve much of that advantage while recovering from mistakes.

## When does the second component matter?

Take n active independent signs with mean $\rho$ and supply zero. Adding any number of deterministic zero observations changes neither the estimate of the sum nor its error. For $a=1$, $\eta=1/4$ write $L=\log(4(1+n))$ and $\rho_*=\sqrt{2L/n}$. The table divides expected squared error by $2nL$, the leading worst-case scale as n grows. A ratio above one at finite n is possible. The bound is asymptotic.

| Mean | n | Measured | Smooth | Guard | Combined |
|---|---:|---:|---:|---:|---:|
| .25 | 512 | .0615 | 1.7485 | 2.0301 | 1.8185 |
| .25 | 4,096 | .0483 | 10.9654 | .0483 | .0483 |
| .25 | 1,048,576 | .0307 | 1785.7560 | .0307 | .0307 |
| $\rho_*$ | 512 | .0636 | .8837 | .9998 | .9168 |
| $\rho_*$ | 1,048,576 | .0328 | .9962 | .9583 | .9638 |
| $2\rho_*$ | 512 | .0577 | 3.0945 | 1.5646 | 1.6814 |
| $2\rho_*$ | 1,048,576 | .0328 | 3.9696 | .0334 | .0337 |

At the largest n, the switch took effect with probability .0822 around the boundary and .99998 at twice that departure. Reducing a to .5 eliminates the growing log factor at this fixed budget. At .5 the formal limit for diverging L no longer applies. Across [the signs table](../results/power_trials/signs.csv), at correct means the largest ratio to the permitted covariance was .99961 for the smooth component alone and .49983 for the combined one. These are checks of formulas, not evidence that this allocation is optimal.

## Cancellation under another way to measure scale

In [P176](leave-guard.md) the radius depends on measured energy. The method also checks the total squared norm of the model means. With all observations zero and predicted values ±1, an excess of 42 positive predictions puts the first ramp near its midpoint for budget .25. Omitting one positive or one negative prediction changes this ramp by a fixed amount regardless of sample size. Removing the model check therefore gives a sum estimate of 198.0 at n=1,024 and 46,351.5 at n=262,144, exceeding the supposed limit of 140.5 in both cases. Including it gives zero in both. [All cancellation cases](../results/power_trials/cancellation.csv).

Across 192 [seeded vector checks](../results/power_trials/vectors.csv), the largest ratio of actual movement to the deterministic limit was .0534 for P176 and .5946 for the new estimator. The latter works in units of the residual, so it already counts model disagreement in its scale. In the two count experiments the new movement ratios never exceeded .777 over the enumerated support. This movement limit is a deterministic statement about distance from the sample. It does not require the supplied distributions to be correct.

## Reproduction

Run the [count calculations](../experiments/power_trials.py) with

~~~sh
python -m experiments.power_trials
~~~

Through n=4,096 all binomial counts are included. Above that we include integer counts out to 200 plus 16 standard deviations around the expected count, clipped to the support, verify that the mass sums to one within $2\times10^{-9}$ and renormalize. Probabilities are floating point. The vector check uses seed 182. In the CSV files, the case label **null** is literal text and some readers treat it as missing. Use a reader that retains the text. The field **guard_changes** always describes an override within the combined rule. The movement guarantee in the count tables applies to **combined** rows only. Power and budget ranges, behavior at equal means and monotonicity of the radius should be examined independently from real-data performance.
