# P183. How much evidence pays for abandoning the model?

21 December 2026, 22:04 UTC. I know [P180](ctr-transfer.md), [P182](power-trials.md), the P164 pilot outcome, P177 GEOFON and Chile and earlier results through [P182](protocol-182.md). This question arose because the evidence product performed well with large calibration panels but lost to simpler choices at small sizes.

Let independent groups each provide a nonnegative test factor with mean at most one under a proposed model. A different factor may be used in each group. On k groups, let Z be the product. To choose how much to rely on group i, take all other groups as those k observations. Use
$$
 W=\min(1,(e^{-t} Z)^\alpha),\qquad t\ge0,\quad 0<\alpha\le1/2.
$$
We want the **lowest universal evidence threshold for a complete switch to observed labels**, given a fixed upper bound on the covariance of an estimate under the model. Use the criterion of [P175](evidence-products.md).

1. Show that any such response with zero weight at zero evidence and full weight at $e^t$ pays at least $e^{-t}(1+k(1-e^{-t/k}))$. Distinguish necessity for an actual estimator from necessity for a proof technique. Study rates without the zero requirement.
2. Find powers achieving this bound, even for finite k. In particular test the square root for $t\ge1$. Clipping must be used explicitly. A divergence of the unclipped sensitivity at one half was already proved in P175. Address smaller t separately. Establish when the upper bound fails at smaller powers and whether a proof covers the entire range. Study non-power alternatives.
3. Examine the price of averaging arbitrarily dependent collections of tests within each group. Can one use the combined product evidence as if it came from just one test? Derive an upper bound in terms of the prior and lower examples using parity. Explore how the answer depends on the representation and how tests are combined.
4. Compare direct moments, conditional variances, covariance of actual estimators, finite and limiting cases, skewed systems, ties, absent evidence, contradictory tests and arbitrary clipping levels. Test the difference between rectangular factors and sequentially chosen ones. Evaluate numerical stability over all group counts and exponents used here. Use exact expressions or enumeration when feasible.

These are statistical tests of a proposed rule for weights. No prior earthquake criterion is changed.
