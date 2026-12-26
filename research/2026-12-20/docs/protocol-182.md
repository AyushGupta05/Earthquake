# P182. Combining a useful smooth rule with sharp recovery from a biased model

21 December 2026, 21:46 UTC. I know the P178 28-task outcomes, the uncapped USGS P153, P156, P172 and P177 results, the GEOFON and Chile P179 outcomes and P181's first algebra checks. P180 is running. This test concerns estimation before optimizing a forecast. None of these controls may replace the primary earthquake test.

## Rule and claim

Take fixed supplied means $H_i$ and independent measured vectors $Y_i$ with a common positive **residual** bound $b\ge\|Y_i-H_i\|$. Use $X_i=(Y_i-H_i)/b$, $D=\sum X_i$, $R=\sum\|X_i\|^2$ and $v=ER$ under the observations' true distributions. Assume no variance estimate. The correct-mean hypothesis is $EY_i=H_i$ for every group. Use $a\ge1/2$, $\beta=2a-1$ and $0<\eta\le1$.

* Use [P181](power-bounds.md) at u=2 with half the variance budget.
* On the same normalized X, use [P176](protocol-176.md) with supplied means zero, no model-moment ramp and the other half of the budget. Use $h_0=\log(2048/(\eta/2))$ and replace the coefficients 1 and 2 of $\log(1+v)$ in h and g by β and β+1. Derive any necessary changes for $\beta>1$. Always exclude group i itself from the sums for both components of its weight.
* Use the greater measured share of the two at each i. Estimate the average by $\sum_i[H_i+w_i(Y_i-H_i)]/n$. Analyze unbiasedness and simultaneous covariance contraction by $\eta/(1+v)^\beta$ under correct means. Study whether the leading squared-error price $2b^2v\log((1+v)^\beta/\eta)/n^2$ is necessary and sufficient uniformly over wrong-model alternatives when the logarithm diverges sublinearly in v. Explore the case when β decreases with v. The letter a controls shrinkage, and b fixes the units of X.
* Determine when the smooth component, the bound alone, or their combination loses. A sharp large-sample bound can be practically useless at small sizes. Address dependence of the envelope b on the data, degenerate designs, and the difference between error on estimated contrasts and on chosen predictions.

## Numerical experiment

Study the exponents 1/2, 3/4 and 1 and the matched-budget single components. Include 3/2 to show what a faster target can cost. Primary budget one quarter. Also check a budget of one and a small budget. Compare to the supplied and measured estimates. Track bias, squared error, residual movement and frequency of changes. Include a procedure that uses the current observation in its own weight. Study exact skewed finite systems, sparse sign observations with constant or mistaken supplied means and large deterministic disagreements, including cancellation. Use independent Bernoulli or trinomial calculations where available. Use numerical integration with disclosed truncation or seeded simulation for larger cases. Check absence of high observations, near-threshold alternatives, strong alternatives and large systems where the cap activates.

Check [P176](leave-guard.md) in its original units separately on wrong-model cases including opposing model means and no measured high outcomes. Compare with omission of its model-moment term. Verify a raw deterministic bound rather than testing it only at a matching distribution. Additional simulations or a finite counterexample are checks on implementation and hypotheses. They do not prove the results or validate an earthquake model.
