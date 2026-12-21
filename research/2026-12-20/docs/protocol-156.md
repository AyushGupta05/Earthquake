# P156. Learn how much to correct each comparison under a weaker model

21 December 2026, 18:30 UTC. P153's exact and simulated checks are known. Its GEOFON pilot passed but seldom relied on the actual high labels. Chile, the other pilots, the regression comparison and the larger USGS fit are in progress. This proposal is motivated by a [limitation of the conditional hypothesis](predictable.md). Station forecasts can differ even when the catalogue outcome is identical. Conditioning on all stations and then assuming the correct law at every station cannot explain such data. This is a new development study.

## Target

For independent groups let Y be a vector of actual gains and H a supplied vector of auxiliary estimates. It is sufficient under the proposed null that $E(Y_i-H_i)=0$ **in each group**, allowing random forecasts correlated with the outcomes. Group covariances are arbitrary. Learn a convex combination that competes in mean squared error with the best constant mixture **separately for every coordinate**, in hindsight at the population level. Also seek a sharp leading constant under arbitrary mean errors, without being told the frequency of nonzero gains. Test the theory on a shared-outcome example with conflicting forecasts.

## Rule

Let $X_i=Y_i-H_i$. Work in vector units where every coordinate k of Y and H is bounded in absolute value by a fixed $a_k$, $a^2=\sum a_k^2$ and $b=2a$. At step i fit a coefficient for each coordinate from the preceding groups. In one coordinate let $q=\sum_{j<i}X_j^2,\ c=\sum_{j<i}Y_jX_j,\ m=\max_{j<i}\max(Y_j^2,H_j^2)$ with the empty maximum zero. Use $t_i=[(c+m)/(q+m)]_0^1$, or one at zero denominator. This minimizes past squared values plus $m(1-t)^2$. Propose the correction $D_i=\mathrm{diag}(t_i)X_i$. Let S be the cumulative sum of accepted proposed corrections, initially zero.

Accept the next proposed correction if the norm of S is at most a radius computed from earlier data. Rejecting a proposal leaves S unchanged. Allow accepting again when the radius grows. For comparison vectors defined by differences of all pairs, use the orthogonal projection onto consistent differences in D itself and measure the norm after projection. Write $Q=\sum_{j<i}\|X_j\|^2$ and $U=\frac12\sum_{j<i}(\|Y_j\|^2/a^2+\|X_j\|^2/b^2)$, including previous rejections. Use the smallest of the radii

$$
b(1+r_k)\log(2(1+U)/p_k)+Q/(2br_k),
\quad r_k=\exp(\sqrt{k})/4,\quad p_k=\frac1{(k+1)(k+2)}
$$

for integers k from zero through $\lceil \log^2(4+4\sqrt n)\rceil$. Return $(\sum_i Y_i-S)/n$. Average estimates over outcome-independent orders. Use zero if a is zero.

## Proposed theoretical and empirical checks

Derive an online regret bound at the null, then bound the added cost of rejecting a correction. Use a self-normalized exponential supermartingale based on the sum of **accepted** corrections. Test whether a log penalty in the effective second moment $n\pi$ is necessary and sufficient under misspecification when $E\|Y_i\|^2$ and $E\|X_i\|^2$ are bounded by $a^2\pi$. Compare the leading constant to two as $n\pi$ grows. Derive the scope for arbitrary dimensions and for projected comparisons. Check the projection, including inconsistent edges, by an independent least-squares solution, ordered updates by a reference loop, the null by enumeration, early false signals, alternatives around the predicted boundary, nonconstant oracle choices, rare events and deterministic and singular cases. Do not presume a guarantee for the decisions, the fitted neural network or the cross-fitted blocks.
