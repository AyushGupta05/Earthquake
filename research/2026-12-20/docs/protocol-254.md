# P254. Could a single blend have explained both improvements?

22 December 2026 at 10:44 UTC. I know all the smaller P248 results and the [earlier USGS](earlier.md) scores. I have explored the [P253](shortfall-library.md) calculations on synthetic data only. This is a retrospective attribution test. No oracle coefficients may be used for deployment or reported as trained forecast results.

## Two libraries

Use the complete prepared [P251](grid-run.md) pilot forecasts and [P252](earlier.md) earlier USGS forecasts. At each of the three deadlines for each dataset, separately, allow *any convex combination of the reported points*, with one common vector of coefficients for all records. The baseline library consists of the three original mixtures, the heterogeneous equal pool, the 15 ordinary mixtures and the distance-supervised equivariant point forecast. The expanded set also includes the P248 corrected ordinary median, unprotected proposal and rounded quarter step. Exclude P248 from both sets. Include coefficients zero or one.

## One blend for both primary errors

Let a and h denote P248 all-record and high-magnitude MAE. Compute
\[
 \rho=\min_{b}\max\{ \operatorname{MAE}(b)/a -1,\
                          \operatorname{highMAE}(b)/h -1\}.
\]
Use the original high cutoffs. A strictly positive optimum implies that every blend has a relative performance loss on at least one metric. A negative attainable value exhibits one blend improving both metrics over P248. Resolve the sign with upper and lower bounds. Report intervals enclosing zero as unresolved. Show the best individual reference control and the weights of the best returned combination. Calculate on all records, with no changes in exclusions or weighting. This study uses true test labels in the optimization. It asks about an explanation of the estimates, not trainability.

## An optimized comparator for severe residual errors

Use two empirical distributions, the original recording weights and equal mass per sequence with uniform weight within sequence. Consider all their mixtures and every upper tail fraction from .01 to .05. Compare P248 with the best convex blend *allowed to change by scenario*. Use the P253 candidate grid at .001 magnitude interpolation tolerance. Add this grid uncertainty to the numerical optimizer uncertainty. Report the signed interval for worst excess over the library, the best lower-bound witness, the number of exact and retained scenarios and the gain from optimizing over blends compared with the strongest individual reference at its own worst scenario. Include a check using the [P240](paired-shortfall.md) algorithm for the individual actions. As a control, restrict to the original recording population. Inspect missed deterioration if measuring only at the two pure populations and the tail interval endpoints.

Target inner optimization gaps below $10^{-5}$ for the relative comparison and .00001 magnitude for the residual comparison. Save attained weights and actual optimization gaps even if a tolerance is missed. Check the implementation against full linear programs on small test problems, including ties and no-movement actions. No use of this comparison for filter settings, thresholds, or data selection is allowed within P254.
