# Numerical checks after the ceiling gate

26 December 2026 · [Plan](14-hour-research-plan.md)

The first exact solve finished at 09:59:19 UTC. It gave 15 original and nine material passes for the two-fraction family, missing the ten-case gate. The conditional fitting and transfer experiments are closed. The three-hour fallback expires at 12:59:19 UTC (18:29:19 IST) or earlier. This note was written **after** seeing the exact ceilings and the fact that direct binary64 rounding crossed some caps, before running the following independent verification. It does not reopen the gate.

1. Parse each raw prediction as an integer ratio. Verify each exact witness against a direct sum of per-record residuals, the binding cap and the one-sided derivatives of the Lagrangian. For an infeasible 5% target, minimize high loss alone by a weighted median of the crossing ratios. Verify every reference on the same observations.
2. Describe the stability of the exact solution with the issued coefficients held fixed. Delete each original sequence once. Count any failing deletion, include denominator failures, and retain the threshold confusion counts. No refitting or selection follows these checks.
3. Report direct rounding separately. Construct a single numerical witness for the same attainable-count question by moving $2^{-24}$ of the distance from each exact solution toward the least-ordinary-loss coefficients in the same family. Use the smallest constrained weighted median on each axis, including zero when the axis has no effect. Use this same arithmetic check on all 30 rows, even if naive rounding works. Compute absolute losses on the issued binary64 predictions exactly and report any failure. The fixed perturbation is roughly six parts in a hundred million and provides room for representational error. Keep any violations as failures. Do not search for another step.

This checks an upper bound and its numerical attainability with labels visible. Even a successful witness would need the correct answers to construct it. No additional fitted approach, split or held-out selection is authorized.
