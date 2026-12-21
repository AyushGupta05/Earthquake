# P177. How much regularization does a leave-one-out correction need?

21 December 2026, 21:07 UTC. The P159 pilots just finished with two misses including Taiwan at three seconds. The 25 new regression tasks, P173, P174 and the last USGS model are in progress. I have not read their scores. This theory question follows [P175](protocol-175.md) and [P176](protocol-176.md).

For independent centered vectors $X_j$ in a Euclidean space with $\|X_j\|\le1$, put $D=\sum X_j$, $R=\sum\|X_j\|^2$ and $F=D/\sqrt{R+c}$. Consider the sum
$$
 \mathcal E(F)=E\|F\|^2+\sum_j E\|F-E[F\mid X_{-j}]\|^2 .
$$
It includes the sensitivity to each observation. No assumption about signs, common distribution, covariance or dimension is made.

1. Prove or refute that the **smallest universal positive c** giving $\mathcal E(F)\le2$ is $17/8$. Is 2 also best possible for every finite admissible regularizer? What if only the first term is wanted? Give the explicit argument for necessity even for centered bounded scalars. The candidate constants follow from estimates using mixed finite differences and a rare asymmetric binary limit. Check the rational inequalities exactly. Give independent verification on finite laws, checking both conditional variances and a proxy from deletion.
2. For gains $Y_i$, supplied $H_i$ and envelope b for every $\|Y_i-H_i\|$, use $X_i=(Y_i-H_i)/b$. For the average gain use
$$
 T=n^{-1}\sum_i(H_i+w_i(Y_i-H_i)),\qquad
 w_i=\min(1,\sqrt{\eta/2}\,\|D_{-i}\|/\sqrt{R_{-i}+17/8}).
$$
At b zero the observed and supplied averages coincide. Under conditional independence and correct supplied means seek covariance at most $\eta$ times that of the observation in each direction. Determine whether the same constants are needed for actual covariance, including the absolute value, the clipping and the leave-one-out estimates. The class includes all $0<\eta\le1$.
3. Under a wrong model seek a deterministic movement bound in terms of R and b, and a version controlled by observed magnitudes using P176. Test the effect of replacing the true residual scale by the one-observation bound, using the current group instead of leaving it out, and ignoring the extra cost of using the data twice. Avoid assuming that groups with no observed high labels carry no information.
