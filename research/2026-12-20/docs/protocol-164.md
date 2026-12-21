# P164. Correct only the excess over a model-based comparison

21 December 2026, 19:43 UTC. Informed by P159's misspecification failure on the 28 tasks, the first P161 pilots, P162–163 simulations and previous earthquake results. The P155 Taiwan and uncapped USGS results are still pending. The question is whether an analytically computable forecast distribution gives a stronger estimator than an entire path of simulated calibration sets.

For the fixed inputs, let C be the exact model expectation of a vector A of average gains. Put $D=A-C$. Given the same inputs, generate k independent panels of labels from the supplied distribution and compute $D_j=A_j-C$ for each. Let $c(d)$ be a correction aimed at the center and $e(d)=d-c(d)$ be the remaining excess. Consider both

$$
 A-c(D)+k^{-1}\sum_j c(D_j),
 \qquad C+e(D)-k^{-1}\sum_j e(D_j).
$$

They differ only by a mean-zero simulation term. A correction may also depend on the panel in which it is evaluated, the fixed inputs and an independent pilot common to all evaluations. For example clip each measured discrepancy to a ball or correct a fraction determined by the ratio of model variance to the squared discrepancy. Neither the actual labels nor any simulated labels are used at forecast time.

1. Characterize **all** correction functions of a vector d for which the first formula preserves unbiasedness and never increases covariance in any contrast, uniformly over correct finite conditional laws. Seek an exact risk decomposition. Check the boundary by enumeration, including a nonradial rule, a discontinuous rule and asymmetric discrete laws. Test failure of naive clipping without simulation correction.
2. For a bounded vector average with independent observations seek conditional unbiasedness, simultaneous variance reduction and squared risk within $O(a^2/n^2)$ of the analytic conditional expectation at correct laws with **one** simulated panel using the second formula. Use a self-normalized clipping limit with a constant allowance for fixing up to two observed values. Analyze the effect of an arbitrarily wrong model, including a wrong predicted high frequency. Seek a sharp leading constant two in worst-case squared risk relative to $a^2m\log m/n^2$ with $m=\sum_i E\|G_i/a\|^2$ unknown, where $\|G_i\|\le a$. Distinguish any probabilistic movement bound from the deterministic one in P162–163.
3. Include exact checks and rare signed examples with varying effective sizes, frequency and association errors. Compare direct data, model only, fixed blends, the proposed conservative rule, empirical shrinkage, clipping toward the model without recentering, and different simulation counts. Keep the linkage to actual high-case gains. This is an estimation theorem. It does not imply that the decision selected after refitting and comparing many forecasts will improve.
4. The application studies will test practical choices separately from the worst-case radius. Use the [P162](protocol-162.md) adjustment as an additional check where the path can be constructed under the same forecast law.
