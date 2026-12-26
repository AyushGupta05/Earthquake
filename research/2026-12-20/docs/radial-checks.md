# Checking the conditional loss calculation

[Derivation](radial.md) · [Independent implementation](../experiments/radial_checks.py) · [Complete table](../results/radial/checks.csv) · [Grid comparison](../results/radial/grid.csv) · [Runtime](../results/radial/timing.csv)

We generated 1,024 small problems, each with a comparison on all rows, one above or at the threshold and one below it. The two implementations agreed on which comparisons had positive minimum included mass. Of the 3,072 problems, 55 high and 84 low comparisons had no such bound. Among the other 2,933, the largest disagreement in the score or either unscaled mass fraction was below $4.0\times10^{-15}$. The largest violation of the supporting inequality in 17,598 random perturbations was below $9\times10^{-16}$. A separate test includes the [sign reversal](radial.md) caused by averaging conditional scores.

## Independent calculation

1. Use small dyadic data to make class boundary tests unambiguous. Use up to five events, unequal integer weights, distinct sequence groups, shared labels and separate labels. Vary the half width from 0 through 1.25, with sequence weight ratios 1, 1.25 or 3. Include fixed intervals as well as the central probability constraint.
2. At each radius include the endpoints and **every** reference report clipped to the allowed interval. On either side of a reference report each individual candidate loss is convex in the label after subtraction of an affine function. Thus at least one of these points attains the supremum in the closure.
3. Between the distances to the cutoff and every report, a clipped point's loss is affine in the radius. Evaluate the full sum directly at two interior radii to determine each such line. Intersect the half spaces in which a line beats **all** other lines. Integrate each winning line on its interval. This avoids the running maximum and the three-line reduction used by the solver.
4. Explicitly enumerate all corners for the sequence multipliers. Use a bracketed scalar zero search for the largest conditional change. Compare to the numerical root from the production solver. We also check that evaluating the chosen distributions from their masses and truncated first moments reproduces the attained loss.

## What if we sample radii instead?

The class-specific differences at fixed radii can change quickly as class membership changes. We discretized the **unnormalized** numerator minus q times mass and solved for the ratio. This avoids the biased estimand discussed in the derivation. Rounding all radii up enlarges the feasible class of assignments pointwise. Rounding down restricts it. Wherever both discretizations had positive forced mass they bracketed the result.

| Midpoints | Scores available out of 2,158 | Mean absolute error | Largest absolute error |
|---:|---:|---:|---:|
| 4 | 2,151 | .006659 | 1.101852 |
| 16 | 2,158 | .000835 | .048308 |
| 64 | 2,158 | .000207 | .013004 |
| 256 | 2,158 | .000051 | .003190 |

All comparisons in this table have positive width and the central probability constraint. Several have linear segments that happen to line up with the grid. Many midpoint estimates are exact to working precision. The very large error at four points occurs in the low class of problem 298. Grid resolution matters especially on such rare classes.

## Computational cost

For a generated problem with 2,000 events and four stations each, the median of three timed calls for high labels was about .62 ms for the compiled algorithm, 41 ms with 16 midpoints, 64 ms with 128 and 243 ms with 1,024. The corresponding grid errors were .00000867, .00000059 and .000000039. For all rows the compiled algorithm took about 1.03 ms. The direct comparison uses NumPy with a Python event loop and returns just the value. The compiled version returns both a value and gradient. It reuses the population grouping. These implementation and setup differences prevent attributing the timings to the algorithm alone. Measurements came from one Mac under concurrent work. The [complexity argument](radial.md) is independent of these measurements.

~~~sh
python -m experiments.radial
OMP_NUM_THREADS=1 python -m experiments.radial_checks
python -m unittest discover -s tests -p 'test_radial*.py'
~~~
