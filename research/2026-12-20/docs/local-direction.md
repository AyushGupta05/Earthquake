# How the small single-station adjustment is learned

[Decision plan](protocol-37.md) · [Code](../experiments/local_direction.py) · [Finite-window measurements](protocol-33.md) · [Within-event agreement](site-contraction.md) · [Fractional steps](protocol-45.md)

A single-record forecast includes a median p and spread \(\sigma\) from the ordinary probability pool. The proposed correction is \(\sigma X^\top \theta\). The design vector X has an intercept, summaries of the distribution, station descriptors, spectra and finite-window motion. The version used later, P37_sensor, requires the original free prediction and the pooled distribution. It does not need all five individual distributions as separate predictors.

## Two local objectives

Suppose first that the continuous CDF F is the conditional law of Y. At the median, the negative derivative of the **unnormalized** high MAE in the direction of increasing p is
\[
 E[\mathbf 1_{Y\ge T}\operatorname{sign}(Y-p)\mid X]
       =\min\{F(T),1-F(T)\}.
\]
For \(p<T\) the event mass is entirely above p. For \(p\ge T\) subtract the mass from T to p from the half above p. Dividing by a population high probability would merely rescale the linear objective. Atoms at a median need a subgradient. The rules use a uniform density in each bin. This calculation describes the forecast distribution. It makes **no** assumption that its median is a correct population median. If it were correct, the overall correction would be unpromising.

Define a regularized quadratic surrogate \(A(\theta)=a^\top\theta-\theta^\top G\theta/2\) for mean improvement and \(B(\theta)=b^\top\theta\) for tail improvement. With expectations over design-weighted training records,
\[
\begin{aligned}
 a &= E[\sigma X\,\mathrm{clip}((Y-p)/(.25\sigma),-1,1)],\\
 b &= E[\sigma X\,\min(F(T),1-F(T))],\\
 G &= \sqrt{2/\pi}\,(E[\sigma XX^\top]+.30 E[\sigma]D).
\end{aligned}
\]
D is identity except for .1 on its intercept. The curvature factor is twice the density at zero under a standard Gaussian. The clipped response and curvature are modeling choices. Both can be inaccurate for rounded or multimodal labels.

## Closed form

Write \(G=LL^\top\), \(x=L^\top\theta\), \(u=L^{-1}a\), \(v=L^{-1}b\), \(m=\|u\|\), \(n=\|v\|\), and \(c=u^\top v/(mn)\). Return no correction for negligible norms or exactly opposed directions. Then \(A=(m^2-\|x-u\|^2)/2\), \(B=v^\top x\). On the intersection where both gains are nonnegative the two separate maxima are
\[
 A_*=\tfrac12m^2(1-\min(0,c)^2),\qquad B_*=mn(1+c).
\]
The first uses the projection of u onto the half-space B≥0. The second uses the far edge of the ball centred at u with radius m. For any fixed value of B its minimum-distance representative from u maximizes A. Hence the efficient path is \(x=u+tmv/n\), with \(t\in[\max(0,-c),1]\). On this path the first normalized gain decreases and the second increases. Equating them maximizes the lesser,
\[
 \frac{1-t^2}{1-\min(0,c)^2}=\frac{c+t}{1+c}.
\]
The implementation solves the quadratic without subtracting nearly equal terms. It halves the resulting direction and clamps the standardized change at ±.5. The optimum is only for the **unshrunk surrogate**. It does not certify either error on fresh data.

Relative improvement has clear precedents in [Han, Banerjee and Sun at ICML 2026](https://proceedings.mlr.press/v306/han26a.html) and [multiobjective long-tailed learning](https://ojs.aaai.org/index.php/AAAI/article/view/28103). A bargaining interpretation alone is insufficient as a novelty claim.

## Evidence

| Rule against the three-initialization mixture | Joint wins out of 15 | Joint wins over ordinary 15-network pooling | Change in overall MAE | Change in high MAE |
|---|---:|---:|---:|---:|
| Full P37 | 15 | 4 | −2.08% | −21.36% |
| Direct observed high gradient | 15 | 4 | −2.11% | −21.28% |
| Full tail probability as response | 15 | 4 | −2.09% | −21.19% |
| Optimize mean surrogate only | 14 | 6 | −2.31% | −11.45% |
| P37_sensor | 15 | 8 | −2.18% | −20.44% |
| Three networks only | 4 | 3 | −0.02% | −12.24% |

Each percentage is an equal average of 15 per-cell percentages against the original reference. The signal comes mainly from the additional distributions. The specific median gradient does not convincingly separate from the alternatives. The sensor-only version wins in more cells against the stronger comparator. It is used as a small adjustment in subsequent methods.

P42 infers a grid from the training labels only. It uses the coarsest spacing among 0.1, 0.01 and 0.001 on which every panel label falls within 0.000002. GEOFON had no such grid. The values in the other folds were 0.001 in northern Chile, 0.1 in INSTANCE and 0.01 in STEAD and CWA. The adjustment then rounds to the inferred grid. Pure rounding improved both means against the original model in 10 cells. P42, which also uses a data-dependent fraction of P37_sensor, passed against both comparators in 15 historical cells but only 12 strictly truncated cells.

P45_peer forms the rounded sum of the pooled median, one quarter of the change from the already damped P37_sensor and one quarter of the [station adjustment](site-contraction.md) learned from agreement. P45 uses observed historical labels for the station term. Both pass against the original and the pool at every historical and strict deadline. Neither alone consistently beats the previous structured head on large earthquakes. See the [voting design](protocol-49.md). These refinements came after seeing earlier outcomes on the same catalogues.
