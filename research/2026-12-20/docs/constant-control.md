# When does a fitted shape earn its complexity?

[P99](protocol-99.md) · [P104](protocol-104.md) · [Code](../experiments/fraction_audit.py) · [Paired tables](../results/fractions/) · [Matched mixtures](../results/matched/)

A correction can improve on a three-network reference yet still lose to a much simpler use of the available models. To test that possibility we compare with an ordinary mixture with the same number of neural evaluations. For the upward rules we also let a constant fraction adapt to the **test labels**. This last control estimates headroom. It is unavailable for actual prediction.

## Best constant with the same high-label error or better

Let $d_i=u_i-r_i\ge0$ be the permitted displacement. It is zero when $r_i$ is already at or above $T$, and otherwise stops at or below $T$. A constant $\alpha$ saves $\alpha\sum_{Y_i\ge T} d_i$ in total high-label absolute error. For a candidate $x_i$ in each interval, the smallest competitive fraction is

$$
\alpha_0=\frac{\sum_{Y_i\ge T} (x_i-r_i)}{\sum_{Y_i\ge T} d_i},
$$

taken as zero when the denominator vanishes. A minimizer of all-record MAE over $[\alpha_0,1]$ is the larger of $\alpha_0$ and the $d_i$ weighted median of $(Y_i-r_i)/d_i$ clipped to $[0,1]$, omitting zero displacements. Absolute loss along this line is a weighted absolute-deviation objective plus a constant. Thus no grid search is necessary. Fit one number per catalogue and deadline shared across all five test folds. For a locked decision use the same restricted interval for the adversary. A negative signed gap means the candidate improved overall MAE over **every** such constant that matched or improved its high-label error.

## All five historical datasets at five networks

The three ordinary mixture members A, B, C share the task with D (distance-supervised mixture) and E (equivariant distance-supervised mixture). The earlier designated three-member proposal uses A, D and E. Each corrected combination applies the compact decision fitted to those members. Budget here counts networks, with no equality assumed for elapsed time or auxiliary station information.

| Corrected combination | Pass vs ABC | Pass vs its own pool | All vs ABC | High vs ABC | Family vs ABC |
|---|---:|---:|---:|---:|---:|
| ADC | 15/15 | 14/15 | −1.07% | −9.79% | 15 |
| ABE | 15/15 | 13/15 | −1.61% | −20.71% | 12 |
| ABCDE | 15/15 | 15/15 | −2.21% | −18.41% | 14 |

The simple ABCDE pool passed 10/15 against ABC. Its correction passed all fifteen against that same pool and against the corresponding mean of medians. It passed eight against the [corrected midpoint](five-results.md) and **zero** against the compact decision from the designated three. That last result counts joint improvements. Opposite signs on overall and high-label errors mean that neither competitor wins.

The high-label errors decreased after averaging records by event in every historical comparison with ABC. ABCDE passed the residual CVaR comparison from 95% through 99% in all 15 cells. Its family-wise upper limit missed in INSTANCE at 5 s. Its averages conceal 115,460 high-label recording–deadline pairs with increased error and 6,005 new false crossings at the catalogue threshold. Much of the record count comes from Taiwan. ABE missed against its own pool at 1 s on both STEAD and Taiwan. Increases in overall MAE were .000032 and .000162 respectively.

## With separate retraining

The smaller [P67 pilots](fresh.md) replace the old training, inference and calibration process. The historical figures above and pilot figures below have different references and different effective training budgets. Changes are unweighted means of the cell-wise percentages. F and G are additional free mixtures. Here the three pilots are GEOFON, Chile and INSTANCE.

| Corrected combination | Joint vs ABC | Joint vs its pool | Joint vs free15 | All vs ABC | High vs ABC | Family vs ABC |
|---|---:|---:|---:|---:|---:|---:|
| ADC | 7/9 | 8/9 | 6/9 | −1.64% | −6.24% | 3 |
| ABE | 9/9 | 9/9 | 9/9 | −3.69% | −42.58% | 8 |
| ABCDE | 9/9 | 9/9 | 9/9 | −3.88% | −35.21% | 6 |
| ABCFG | 9/9 | 9/9 | 9/9 | −2.63% | −21.46% | 3 |

ABE and ABCDE also passed nine times against the equal five-free pool and eight and seven times respectively against its **corrected** version. At Chile 1 s the changes vs ABC were −.001104 and −1.04519 for ABE, −.000930 and −.84375 for ABCDE. Only eight Chilean sequences contribute to the large-label mean. Neither result there passed the family-wise check. ABE had three failures in the residual CVaR band and 335 individual high-label harms across the nine cells. The [six assignments](protocol-111.md) challenge seed dependence. The other compact three-network combination ADE still matters because it can win on different objectives.

## Headroom of the protected corrections

| Networks | Panel | P95 wins | P98 wins | P101 wins | P103 wins |
|---|---|---:|---:|---:|---:|
| 5 | Historical five | 0/15 | 2/15 | 0/15 | 0/15 |
| 5 | Pilots GEOFON, Chile, INSTANCE | 5/9 | 4/9 | 0/9 | 1/9 |
| 15 | Historical five | 5/15 | 3/15 | 0/15 | 0/15 |
| 15 | Pilots GEOFON, Chile, INSTANCE | 5/9 | 2/9 | 0/9 | 0/9 |

The wins use $10^{-12}$ to distinguish ties in the oracle diagnostic only. None of the listed cells tied. The primary comparison with the incumbent still uses exact signs. At fifteen networks P95 beat the fixed half step on both errors in 12/15 historical cells and 8/9 pilot cells, yet its mean ordinary gap to the oracle was +.000269 historically and −.000128 on the pilots. None of these four protected rules beat the unrestricted P58 on both metrics in any of those 24 comparisons. Every one of the four passed the nine pilot comparisons against the budget-matched free15. Against the five-network corrected ABCDE, none passed in any of the 15 historical or nine pilot comparisons at that budget. Their case rests on individual protection, calibration constraints and alert behavior.

The [28-task transfer test](allowance-results.md) is more favorable to fitted shapes. A [different approach](rank-curve.md) seeks to improve the whole curve of fractions by changing who receives the correction while holding total movement fixed.

For the smaller budget run the matched posterior assembly before this audit. At fifteen networks use P95, P98, P101 and P103 predictions from their respective runs. An example after preparation follows.

~~~sh
python -m experiments.fraction_audit --scale archive --models 15 geofon chile instance stead cwa
~~~
