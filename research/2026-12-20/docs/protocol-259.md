# P259 · Relative error with one uncertain target shared by several forecasts

This is a mathematical and numerical study for a proposed training objective. [P257](event-interval.md) found that overall error against equal pooling was much more sensitive to alternate catalogue labels than high error. A station cannot observe the reports from other stations at deployment. During calibration we know which reports belong to the same earthquake.

## Fixed questions

For an interval-valued target and nonnegative row masses, compare a proposed vector of forecasts with a baseline. Compute the largest shared-label excess absolute loss independently in four ways. Use exact maximization over baseline breakpoints and endpoints, a weighted projection under convex order, a fractional coupling linear program, and the independent-label bound minus a matching correction. Evaluate an asymmetric pinball loss by the same constructions. Does allowing different targets for different stations change whether an update is safe? Show the effect on a constructed example. Also check the best unconstrained common decision against multiple baselines, where the comparator can change by event.

## Numerical checks

With a fixed seed 259, generate 4,096 weighted small problems including ties, zeros, repeated forecasts, narrow and point intervals and nonuniform weights. Use the coupling program on at least 512. Check arbitrary crossing of the interval by the baseline, the proposed forecast, or both. Independently test ordered matching by a finite bipartite flow on integer inputs with integer weights. Verify convex-order feasibility using means and all stop losses at both sets of knots. Test the best common decision against an independent linear program on at least 512 multi-baseline problems. Compare floating-point solutions and report maximum discrepancies, with tolerance at most $10^{-7}$ on these bounded cases. Report the difference between the two uncertainty models on synthetic examples separately from earthquake comparisons.

There is no model selection or new earthquake performance claim in this experiment. Related projection theory, the identity used here and the limits on any novelty claim are discussed [separately](event-transport.md).
