# P175. Every group can use the evidence of every other group

21 December 2026, 21:02 UTC. The P170–174 rules and proofs are fixed. The P173 numerical runs, the 25-dataset P168 tests and the uncapped USGS models are in progress. No outcomes from those three experiments have been read. We know the earlier P165 results. The point of this study is whether we can get rid of random order and use *all other groups*, with a dimension-free bound even when their contributions become correlated.

## Question

Use independent groups with measured vector $Y_i$, deterministic supplied mean $H_i$ and $X_i=Y_i-H_i$. At the null assume $E X_i=0$ with finite second moments. Group i also supplies a list of nonnegative test factors $L_{ik}$ with $E L_{ik}\le1$. They can depend on that whole group, including $Y_i$, with no independence inside it. Condition on fixed design and outside training. For $0<\alpha<1/2$ form
$$
 U_{-i,k}=\prod_{j\ne i}L_{jk}^\alpha,\qquad
 T=\frac1n\sum_i(H_i+F_i(U_{-i})X_i).
$$
For one prior $\pi$ on k shared by all groups let each real function $F_i$ vanish at the zero vector and be c-Lipschitz in the weighted Euclidean norm with weights $\pi$. The proposed constant is
$$
 C_\alpha=\frac{\exp(-2\alpha)}{1-2\alpha}.
$$

1. Show that T is unbiased under the null with covariance dominated by $c^2 C_\alpha$ times the observed covariance in positive semidefinite order. Determine whether the constant is best possible. Treat zeros, heavy-tailed test factors, arbitrary finite lists, correlated tests within one record, singular covariance and clipping the share to one. Study failure if one simply uses the unadjusted square root of the desired budget. Give a counterexample to general transfer to the boundary exponent.
2. Extend this to input-specific bounds on the means of test factors. Examine a discount by the observed squared norm and whether it gives a bound in terms of the unknown sum of their expectations. Compare to [P170](protocol-170.md). Do not infer robustness to incorrect supplied gains from the guarantee under valid moments. Derive a separate estimate or an extension for that question if possible.
3. Check the expressions by direct enumeration, including the off-diagonal terms and examples approaching equality, a current-observation bias control and an example where the supplied gains are wrong. Verify the efficient procedure against leaving each group out in turn.

This is an estimation question. The gold-label comparisons involve a fitted optimization and deployment step that can lose despite small gain error. [P171](menu-geometry.md) gives a possible source of test factors.
