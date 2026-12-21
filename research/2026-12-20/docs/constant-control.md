# When does a fitted shape earn its complexity?

[P99](protocol-99.md) · [P104](protocol-104.md) · [Code](../experiments/fraction_audit.py) · [Paired tables](../results/fractions/) · [Matched mixtures](../results/matched/)

A correction can improve on a three-network reference yet still lose to a much simpler use of the available models. To test that possibility we compare with an ordinary mixture with the same number of neural evaluations. For the upward rules we also let a constant fraction adapt to the **test labels**. This last control estimates headroom. It is unavailable for actual prediction.

## Best constant with the same high-label error or better

Let $d_i=u_i-r_i\ge0$ be the permitted displacement. It is zero when $r_i$ is already at or above $T$, and otherwise stops at or below $T$. A constant $\alpha$ saves $\alpha\sum_{Y_i\ge T} d_i$ in total high-label absolute error. For a candidate $x_i$ in each interval, the smallest competitive fraction is

$$
\alpha_0=\frac{\sum_{Y_i\ge T} (x_i-r_i)}{\sum_{Y_i\ge T} d_i},
$$

taken as zero when the denominator vanishes. A minimizer of all-record MAE over $[\alpha_0,1]$ is the larger of $\alpha_0$ and the $d_i$ weighted median of $(Y_i-r_i)/d_i$ clipped to $[0,1]$, omitting zero displacements. Absolute loss along this line is a weighted absolute-deviation objective plus a constant. Thus no grid search is necessary. Fit one number per catalogue and deadline shared across all five test folds. For a locked decision use the same restricted interval for the adversary. A negative signed gap means the candidate improved overall MAE over **every** such constant that matched or improved its high-label error.

## First four historical datasets at five networks

GEOFON, Chile, INSTANCE and STEAD were complete when this section was written. Taiwan and the five-member pilots are pending in this snapshot. The three ordinary mixture members A, B, C share the task with D (distance-supervised mixture) and E (equivariant distance-supervised mixture). The earlier designated three-member proposal uses A, D and E. Each corrected combination applies the compact decision fitted to those members. Budget here counts networks, with no equality assumed for elapsed time or auxiliary station information.

| Corrected combination | Pass vs ABC | Pass vs its own pool | All vs ABC | High vs ABC | Family vs ABC |
|---|---:|---:|---:|---:|---:|
| ADC | 12/12 | 12/12 | −1.20% | −11.87% | 12 |
| ABE | 12/12 | 11/12 | −1.87% | −25.53% | 9 |
| ABCDE | 12/12 | 12/12 | −2.47% | −22.77% | 11 |

The simple ABCDE pool passed 10/12 against ABC. Its correction passed all twelve against that same pool and against the corresponding mean of medians. It passed eight against the [corrected midpoint](five-results.md) and **zero** against the compact decision from the designated three. That last result counts joint improvements. Opposite signs on overall and high-label errors mean that neither competitor wins.

## Headroom of the protected corrections

| Networks | Panel | P95 wins | P98 wins | P101 wins | P103 wins |
|---|---|---:|---:|---:|---:|
| 5 | Historical first four | 0/12 | 2/12 | 0/12 | 0/12 |
| 15 | Historical five | 5/15 | 3/15 | 0/15 | 0/15 |
| 15 | Pilots GEOFON, Chile, INSTANCE | 5/9 | 2/9 | 0/9 | 0/9 |

The wins use $10^{-12}$ to distinguish ties in the oracle diagnostic only. None of the listed cells tied. The primary comparison with the incumbent still uses exact signs. At fifteen networks P95 beat the fixed half step on both errors in 12/15 historical cells and 8/9 pilot cells, yet its mean ordinary gap to the oracle was +.000269 historically and −.000128 on the pilots. None of these four protected rules beat the unrestricted P58 on both metrics in any of those 24 comparisons. Every one of the four passed the nine pilot comparisons against the budget-matched free15. Against the five-network corrected ABCDE, none passed in any of the first 12 historical comparisons. Their case rests on individual protection, calibration constraints and alert behavior.

The [28-task transfer test](allowance-results.md) is more favorable to fitted shapes. A [different approach](rank-curve.md) seeks to improve the whole curve of fractions by changing who receives the correction while holding total movement fixed.

For the smaller budget run the matched posterior assembly before this audit. At fifteen networks use P95, P98, P101 and P103 predictions from their respective runs. An example after preparation follows.

~~~sh
python -m experiments.fraction_audit --scale archive --models 15 geofon chile instance stead cwa
~~~
