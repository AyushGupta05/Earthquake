# P188. Does retaining the individual evidence improve gain estimates?

21 December 2026, 22:41 UTC. I know [P186](resolvent.md) and [P187](resolvent-computation.md), the information at [P184](protocol-184.md), the P174 pilot results and an initial GEOFON comparison of P185 against the original mixtures. P184 and P185 are still running. This study uses previously explored data. A new mathematical optimum need not improve a downstream empirical criterion.

## Primary rule

Use the same local factors, groups, group masses, menu, gains, endpoints and regression studies as in [P184](protocol-184.md). For each test, omit the group under consideration. Compute the **uniform integral** in P186 over bet fraction on the remaining test factors. Average these integrals across tests with equal prior masses. Multiply by one quarter and clip at one to weight this group's measured gains. Use the P187 numerical adjustment and the same mixing fraction across all gains for one endpoint in one group. With no other groups fix the measured weight to a quarter. Require agreement with the original test products on the common local inputs.

## Comparisons

* **P184** is the direct product-only combination. Compare P184 with zero floor, P175 at a quarter, P177, P172 and both P153 settings as well. Keep P145, observed, integrated, fixed quarter, fixed half and fixed inverse root of group count. The quarter also measures the impact of responding to evidence relative to neutral factors of one.
* Apply the quarter to each integrated test separately, clip each and then average. Also divide the budget among tests, clip the separate responses and combine by Euclidean norm as in P184. Repeat the primary rule with total budgets 1/16 and 1.
* Repeat with the P153 auxiliary factors. Test a half prior mass on the six cutoff-frequency tests conditional on using the high endpoint, distributing the other half uniformly across the other tests. Use only cutoff-frequency tests on the high endpoint as an additional control. Both variants use the same rule as the primary for the ordinary endpoint. Finally, use the gain factors alone with no frequency tests. These controls distinguish information about prevalence from evidence about the relative performance of actions.
* Use the full-panel integral in each group's own weight as an invalid comparator. A raw uniform mixture of the unintegrated products times a quarter, clipped at one, is a second comparator with no general covariance guarantee. A fixed midpoint fraction of one half replaces uniform integration for a third diagnostic.

## Evaluation

Use the two panels, data roles, sampling, budgets, tails, metrics, family and deletion analyses in P184. Check every shared score. The primary metric is the average MSE of all ordered high-label comparisons at 32 calibration groups and the training 95th percentile, in both directions. For improvement over the product-only combination require lower error against P184 **on each panel**, also retaining that direction after dropping any one dataset. Apply that comparison separately to the fixed quarter and to the observed and integrated gains. Require ordinary MAE no higher and high MAE lower on each panel for a separate claim about decisions. Report gains against the original forest, along with failures, ties, changes in decisions, the 99th percentile and larger calibration samples. Separate the evidence of switching, gain estimation and forecast quality.
