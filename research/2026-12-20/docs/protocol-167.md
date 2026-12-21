# P167. Stratify the conditional labels around an observed panel

21 December 2026, 19:45 UTC. Same prior results as [P164](protocol-164.md). This theoretical extension addresses the number of simulated labels required and protects the original contribution. Applications are specified in [P165](protocol-165.md) and [P166](protocol-166.md).

Assume a supplied conditional law and independent observations. Put the real outcomes in one common uniformly chosen position among L. For each recipient, find the stratum of its probability integral transform among L equal intervals. For an atom, randomize independently inside the jump of the CDF. Generate one independent conditional quantile in each other stratum. Permute the strata other than the actual one uniformly and independently for each recipient. For a continuous predictive histogram use its CDF directly and retain the true value even when the model has no support there.

Show when the unmarked position is uniform. Compare the variance above the analytic oracle against ordinary simulation for high absolute-error gains, including their whole vector. Investigate a rate depending on both rarity and bounded variation. Apply P162–163 to the resulting columns, using b equal to one and
$$
 h(u)=\log\min(1+u,\max(L,uL^2/n))
$$
in the raw-scale limit of P163. When L is one use the original observation. Derive the accuracy possible at correct laws, the cost for arbitrary incorrect laws with unknown rarity, and a matching lower bound under that accuracy requirement. The variance calculation may use an envelope a on the unmasked vector of centered gains over all y or on its individual coordinate bounds in Euclidean norm. Include the difference between absolute error of a fixed action and the bounded difference of absolute errors. Show finite counterexamples to stronger claims. Compare with conditional measurement, Monte Carlo, randomized quadrature and standard Latin hypercube sampling.
