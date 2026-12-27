# Do the highest suggestions identify the cheapest corrections?

26 December 2026 · [Diagnostic plan](direction-order-plan.md) · [Information limits](direction-measurements.md) · [Decision](direction-plan.md) · [Code](../experiments/direction_order.py) · [232 results](../results/direction/order.csv)

**Reject the two- or four-band constant correction as the proposed method.** With complete knowledge of the outcomes in each separate cell, four bands allow a 5% relative high MAE reduction against all three references in 3/15 cases. A single fraction of the continuous upward suggestion reaches 6/15. The four-band action set loses information within a band even though it has more parameters. Neither comparison is a prediction of out-of-sample gains.

## What was measured

Use the previously fixed CatBoost forecast $b$, high cutoff $T$, maximum movement $d=(T-b)_+$ and original B predictions. Only rows with positive movement have a score $V=\mathrm{clip}((B-b)/d,0,1)$. One action $u_g$ for each equal-width score band issues $b+d u_g$, with $0\le u_g\le1$. Thus $u_g$ multiplies the whole distance to the cutoff, independently of where the original score fell *inside* the band. The top-only calculation sets every action outside the last band to zero. The two continuous comparisons use $b+s d V$ or $b+s(B-b)$, separately choosing a fraction $s$ by hindsight. These three action families are different. The best fraction on the original two-sided line does not bound an arbitrary postprocessor.

For each band define normalized cost $C_g(u)=E_d[|u-Z|-Z\mid g]$, with $Z$ the clipped residual from the [general model](direction-floor.md). A sufficient order condition from the [measurement result](direction-measurements.md) is that the top band has no greater normalized cost than any competitor at any common action. The **reversal** is the largest positive part of $C_{\rm top}(u)-C_g(u)$ over bands and actions. It is dimensionless. It is neither a percentage gain nor a significance test.

* In two bands the condition held on 12/15 empirical populations. The three exceptions were INSTANCE at 1 and 3 seconds and STEAD at 1 second. In four bands it failed in **all 15**. The median reversal was 0.01135 and the smallest was 0.00001394. Nine exceeded 0.01. These are complete comparisons of the empirical curves. They give no population confidence bound.
* Among eligible records the fraction with score zero ranged from 38.8% to 63.8% across the 15 cells. A constant first-band action pools these zeros with small positive scores. Discretization also loses variation among positive scores. This is a possible explanation for the result, with no isolated causal attribution.
* In Northern Chile the four-band top groups contain high records from just four, five and seven sequences. STEAD has 292, 345 and 349. The archived optima do not charge for estimating a separate action on those groups.

## Maximum relative high MAE reductions with overall MAE protected

All percentages use the lowest high MAE among CatBoost, the three-network mixture and the 15-network pool. The ordinary cap is the lowest overall MAE among the same three. A dash indicates an infeasible overall constraint. “Top of four” can move only the highest quarter of the **score range**. “Two” and “Four” can move all their bands. “Up” retains the exact continuous projected suggestion. “Both ways” permits the original positive and negative changes on the line to B. Each column and row gets its own oracle choice with the true observations. “Blocks” counts distinct sequences with movable high records in the top of four. The reversal column uses four bands.

| Catalogue | s | Two (%) | Top of four (%) | Four (%) | Up (%) | Both ways (%) | Blocks | Reversal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GEOFON | 1 | 1.094 | 0.780 | 2.236 | 2.135 | 0.881 | 13 | 0.003307 |
| GEOFON | 3 | 0.810 | 0.683 | 1.740 | 2.001 | 0.617 | 18 | 0.001269 |
| GEOFON | 5 | 0.650 | 0.541 | 2.186 | 2.703 | 1.119 | 20 | 0.011350 |
| N. Chile | 1 | 3.728 | 3.220 | 4.633 | 9.173 | 4.212 | 4 | 0.011690 |
| N. Chile | 3 | 2.537 | 1.586 | 3.698 | 9.248 | 9.378 | 5 | 0.011517 |
| N. Chile | 5 | 6.316 | 6.084 | 6.831 | 18.263 | 35.836 | 7 | 0.000014 |
| INSTANCE | 1 | — | — | — | — | 32.328 | 11 | 0.024269 |
| INSTANCE | 3 | — | — | — | — | 41.377 | 11 | 0.071028 |
| INSTANCE | 5 | — | — | — | — | 46.566 | 11 | 0.030637 |
| STEAD | 1 | 0.000 | 0.000 | 0.840 | 12.646 | 23.363 | 292 | 0.002521 |
| STEAD | 3 | 0.745 | 0.000 | 6.249 | 25.766 | 47.668 | 345 | 0.024410 |
| STEAD | 5 | 2.594 | 1.384 | 9.689 | 25.696 | 49.450 | 349 | 0.035607 |
| Taiwan CWA | 1 | 0.529 | 0.229 | 1.205 | 2.168 | 0.010 | 95 | 0.002140 |
| Taiwan CWA | 3 | 0.000 | 0.000 | 0.743 | 2.049 | 0.243 | 95 | 0.006249 |
| Taiwan CWA | 5 | 0.000 | 0.000 | 0.845 | 1.934 | 0.353 | 95 | 0.010201 |

* The four-band rule with hindsight clears the original any-size criterion in 15/15 against CatBoost, 12/15 against all three references. At the added 5% goal those counts fall to 5/15 and 3/15. The three joint successes are Chile at 5 seconds and STEAD at 3 and 5 seconds. The top-only four-band rule reaches just 1/15 jointly at 5%. The two-band unrestricted result is 9/15 joint wins of any size and only 1/15 at 5%.
* Four constant actions beat the continuous projected fraction on high gain in just one of the 12 jointly feasible pairs, GEOFON at 1 second. In STEAD at 3 seconds the respective ceilings are 6.25% and 25.77%. INSTANCE needs ordinary savings that neither of those upward action families can supply, while the original two-sided line can. This rules out these restricted classes for the universal goal on these inputs. It does not rule out every upward predictor.
* The four-band action reaches the joint 5% goal in **0/6** larger earthquake fits, **2/4** old chronological tasks (Metro and Turbine) and **0/4** shuffled diagnostics. In the chronological News task some bands are unoccupied. Missing groups cannot support an ordering conclusion. All panels reuse previously analyzed observations.

## Verification and decision

Within a band the change in total absolute error is its total movement times $C_g$. Saving on highs is the group's total high movement times the action. For a fixed price per unit of high gain, subtract price times gain from cost and minimize independently by band. At price zero take the largest cost minimizer. At sufficiently high price every group with high movement runs to one. Between these endpoints, search the sorted costs per unit gain for the price whose minimizing interval brackets the available budget. A common interpolation between its extremal minimizers fills the cap. This is optimal since any greater gain at no greater cost contradicts minimization at that positive price.

The optimizer uses exact rational arithmetic on the original binary operands **after** the stated binary64 bin assignment. For ordering, $C_{\rm top}-C_g$ is convex between consecutive knots of $C_g$, so the maximum occurs at a knot or endpoint of the latter. The implementation checks all of those knots. It checks action nesting, computes actual paired absolute error again and compares exact decisions with a separate generic linear program on 100 small random cases. The largest discrepancy for direct loss divided by total movement across feasible archive solutions was below $8\times10^{-19}$. This is an arithmetic check on the recorded values, not an accuracy statement about true magnitudes.

Use [order.csv](../results/direction/order.csv) for the band calculations, [signal.csv](../results/direction/signal.csv) for the projected fraction and [segments.csv](../results/direction/segments.csv) for the two-sided path. For the latter two use proposal or method P274 and the joint comparisons. Convert an attainable projected movement $v$ to percent high reduction by $5(v-\mathrm{any\_target})/(\mathrm{five\_target}-\mathrm{any\_target})$.

**Implication** · Keep the continuous, signed disagreement between the two predictors. Study the cost of learning which corrections help, with honest checks of any assumed order. A method that depends on the top bin always being cheapest, or uses only two or four constant movements, already lacks the needed empirical support. Stop this retrospective search here.
