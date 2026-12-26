# P248. Can a better initial report protect two comparisons?

22 December 2026 at 09:31 UTC. P246 and P247 are complete except full Chile. I have seen that the quarter-step control toward P246_plain won 15 of 15 smaller and 13 of 15 historical comparisons against both the original mixture and the 15-network pool. Its historical misses are at one and three seconds on INSTANCE. I know that INSTANCE magnitudes lie on a .1 lattice and have seen results of the earlier P42 experiment. The following choices are exploratory.

## Rule

Fit the P246 proposal h, using the pooled median p as the price reference. Compute the ordinary corrected median m. On the calibration labels find the coarsest resolution in .1, .01, .001 containing every label to within .000002 magnitude. If none fits leave decisions continuous. Let Q round to the nearest element of this grid with half to even. Use the same calibration sample and same test-time grid throughout the fit. The new starting point is

\[
       b=Q(p+(h-p)/4).
\]

Use the P245 projection from b toward Q(h) with ordinary point Q(m). Compute the size, basis and both class and residual constraints relative to b. Keep the resulting forecast continuous between b and Q(h). Thus the constraints refer to the actual report on the calibration fold. **There is no calibration guarantee against the original pool or mixture.** The quarter step deliberately trades away that requirement. No test label is used to infer the resolution. The procedure cannot learn an additional decimal position from an unexpected test magnitude. The 15 network inputs and forecasting costs remain the same.

## Controls and interpretation

* Reproduce P246 and its unguarded proposal. Include the rounded equal pool alone, rounded P246, raw and rounded quarter steps, plus rounded eighth and half steps. Give the quarter step priority over any interpretation that requires the projection. Include projections with a continuous quarter anchor and no rounding, rounded pool at zero displacement, rounded eighth, rounded half, the quarter anchor with no residual band, and the quarter anchor with no class comparisons.
* Require both MAEs to pass against both baselines separately in all 15 comparisons on each panel. Also record the joint wins vs free15 where available, residual shortfall against the mixtures throughout the existing interval, MAE below cutoff, equal event and sequence, deleting one sequence, exclusions and simultaneous descriptive limits. Count alert changes, gains retained and numerical fallbacks. Compare the actual improvements against the simpler starting report and a continuous projection. Test the additional panels from P246. Treat a favorable change due solely to rounding as an improvement in predicting the recorded catalogue value. Do not interpret it as additional information about an unrounded physical magnitude.
* Reject a claim of across-the-board benefit from the projection if the rounded quarter step already attains the same win count. Evaluate size separately. The original reference and raw equal-pool comparisons remain the criteria. Any rounded pool comparison is additional.
