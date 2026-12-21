# P181. How should the normalization change with information?

21 December 2026, 21:37 UTC. The P178 28-dataset run and the P179 pilots are in progress. I know the P179 GEOFON result, P172 GEOFON and Chile, P153, P145 and P146 on uncapped USGS and the P168 results. The P180 engines are prepared, unrun. This is a theoretical extension of [P177](protocol-177.md), after a first positive rational check at exponent one.

## Proposed inequality

Let independent, not necessarily identical Euclidean vectors $X_i$ have mean zero and norm bounded by one. Write $q_i=\|X_i\|^2$, $R=\sum q_i$, $v=ER$, $D=\sum X_i$. With $\mathcal E$ the sum of the second moment and expected conditional variances as in [P177](leave-out.md), ask whether
$$
 \mathcal E\left(\frac{D}{(c+R)^a}\right)
 \le \frac{2}{(u+v)^{2a-1}},\qquad
 c=c_*(a,u)=\frac{13a}{4}+\frac12+\left(1-\frac1{2a}\right)u ,
$$
holds throughout $1/2\le a\le1$ and $u=1,2$, with the same assertion for the norm. Explore a larger range of parameters. Identify the smallest possible c by Poisson limits with fixed integer means, and treat the second moment without the sensitivity as a separate assertion.

* At $a=1/2$ the conjecture is the [previous sharp regularizer](leave-out.md). At $a=1$ and u equal to 1 or 2 the proposed constants are 17/4 and 19/4. Compare to omitting the price for conditional covariances, including in a finite population of independent binary variables.
* At all intermediate a, the proposed formula predicts an exact continuum of budgets from a fixed variance reduction through a reduction inversely proportional to the unknown noise energy. Test fractional powers independently. A proof for finitely many powers is not a proof of the entire curve.
* Seek a conversion to a covariance guarantee for a prediction-assisted estimate. For u=2 use $v-v_i+2\ge v+1$ on omission of i. Identify any loss from that last inequality. A fast null rate on its own can ruin adaptation to wrong supplied means. Study a combination with an observed discrepancy rule to avoid that failure. Distinguish an asymptotic price under a wrong model from finite-sample behavior.
* Keep this study separate from claims about which forecast to issue. The earlier tests remain unchanged.
