# Checking the three forecast benchmarks

[Derivation](three-benchmarks.md) · [Test plan](protocol-192.md) · [Solver](../experiments/strata_solver.py) · [Second implementation](../experiments/strata_checks.py)

The toy case is possible. With two rows and a reference of zero, the program returns .35 ordinary and .10 high gain as guaranteed lower values, with .55 and .10 actually realized. The best common lottery has zero product. The theorem's second construction was checked for up to **40 distinct actions required in the low distribution**. The solver recovered the exact uniform target within numerical tolerance. For sizes two through eight in steps of two, even a supporting-line upper estimate for combinations of separately charged pure choices was strictly below the three-distribution optimum. See [support and objective values](../results/strata_checks/supports.csv).

## Are the charges and upper estimates correct?

The first 96 small problems were too easy. The best option could be verified within two iterations on every one. We added 64 harder problems with conflicting candidate errors, forecasts limited to one side of the cutoff, rounded predictions and smaller weights on high labels. These are stress tests, not 160 independent trials. We use 40 designs with four restrictions per design.

* The [explicit LP](../results/strata_checks/panels.csv) represents a prediction and two excess losses for **each record** with inequalities imposed at the original label knots. The compact solver instead introduces two scalar gains and a utility variable. It separates the constraints by averaging supporting planes. One calculation uses linear support queries and a one-dimensional search, the other uses weighted sums of the generated planes as upper estimates.
* Across all 160 problems, the independent numerical intervals intersected up to floating-point error below 2 × 10⁻¹⁵. Reconstructing the worst cases from loss differences directly gave maximum absolute discrepancy below 2 × 10⁻¹⁶. We found no counterexample to the lower bounds. The largest gap for the compact solver was 3.47 × 10⁻⁷ in scaled utility. It took at most 24 iterations. In 28 problems no high gain was positive.
* The [conditional-moment check](../results/strata_checks/moments.csv) tests a modification with **signed** coefficients, for fixed forecasts only. Minimizing over probability masses at the knots and computing the signed dual agreed to 1.2 × 10⁻¹⁵. In 8 of 80 cases this tightened the simple certificate by more than 10⁻⁸. The largest increase was .02868 in absolute-error units. The tests use exactly feasible aggregate moments. Measured and modeled moments need not be feasible together.

The independent LPs share the same underlying floating-point optimization library. Neither numerical check proves optimality. The direct derivation is essential.

## Next test

The [earthquake comparison](protocol-193.md) and [other regressions](protocol-194.md) use a relative tolerance of .0002, an absolute tolerance of 10⁻⁷ in normalized utility and a cap of 96 iterations. They report costs, convergence and retained incumbents. A near-zero calibration distance can leave the interpolation fraction essentially unconstrained. The solver uses the limiting active side at zero distance, the interior limit 2/3 at equal marginal utilities, and the original action when the ordinary lottery already suffices. The diagnostics expose differences on deployment.

These calculations determine what can be guaranteed on the design used for fitting if its aggregate gains are known exactly. They provide no statistical guarantee for a new catalogue.
## Degenerate linear programs in transfer

The first run of P194 on the solar flare task exposed a false infeasibility from HiGHS in a two-distribution problem with seven inequalities and 49 variables. The exact vector putting all mass on the reference with zero utility satisfied every inequality with zero maximum violation. Both simplex and interior-point algorithms reported infeasibility after presolve at tolerances from 10⁻⁹ to 10⁻⁷. Both solved the original equations when presolve was disabled. At 10⁻⁹ the objective was zero and the independently reconstructed upper estimates were below 2 × 10⁻¹⁶.

The [correction record](../results/audit/corrections.json) preserves the original code. We retry **the same program** with presolve disabled only if both original calls fail. The comparison family, incumbent, objective, constraints, algorithms for successful cases, tolerance and number of iterations remain fixed. No failed solve is counted as a forecast.
