# P186. What information does multiplying the factors destroy?

21 December 2026, 22:26 UTC. I know the numerical and theoretical results of [P183](switch.md), as well as the information in [P184](protocol-184.md) and [P185](protocol-185.md). P184 and P185 are in progress. I have no final scores for either study. I know the first three P179 pilot catalogues and the first four P174 pilots. This is a separate theory question.

## Challenge

For k other independent groups consider **all functions of their individual factors**. They need not be functions of the product or symmetric. In the experiment with $n=k+1$ independent measurements, require the weight on every measurement to be one if the product of the k other factors is at least $e^t$. At a correct model the factors are local, nonnegative, and have means at most one. As in P183, insist on simultaneous covariance contraction relative to the direct estimate. Allow multiple product tests and fixed mixtures as a separate question.

Proposed construction, with $\eta$ the covariance fraction, is
$$
 G(L)=\int_0^1\prod_{j=1}^k(1-u+u L_j)\,du,\qquad
 W(L)=\min(1,\eta G(L)).
$$

1. Test whether the exact minimum covariance fraction for the full-switch requirement is
$$
 C_k(t)=\frac{(k+1)(1-e^{-t/k})}{e^t-e^{-t/k}}.
$$
Compare with both P183 thresholds, including strictness and equality. Seek a lower bound among all group-specific rules by optimizing over the **number** of failures on a binary law. Address randomization and whether extra information about the null can help. For an upper bound investigate the inverse of identity plus the sum of conditional centering operators in the [product-space bound](leave-out.md). Check unbounded factors, arbitrary zero factors, singleton and degenerate inputs, and lack of symmetry.
2. Analyze a mixture of products with the **same** resampling integral. Can this remove the need to allocate separate budgets as in P183? Distinguish controlling the null covariance from the level required for a full switch. Check the two parity examples of P183. Explore general nonnegative evidence, random tests, sample reuse, and the assumptions under which conditional averaging can be evaluated without knowing the true distribution.
3. Investigate why the uniform distribution over u appears, which other choices are valid, and whether an exactly calibrated analogue is possible for mixtures over directions. Separate the known ideas of averaging bets, the independent-coordinate semigroup and the Dirichlet principle from the proposed statistical statement.
4. Check binary laws at and near equality by direct summation of the **actual estimator's** squared error. Compare the proposed responses with an independent finite-dimensional optimizer. Include exact small moment and covariance checks on a second implementation and stress cases with many groups. Address numerical cost and integration separately. No real-data claim follows from these checks.
