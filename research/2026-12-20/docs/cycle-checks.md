# Verifying two decompositions of one forecast

[Decision and proofs](pair-averages.md) · [Sparse-risk theory](sparse-risk.md) · [Numerical design](protocol-198.md) · [Integration checks](protocol-198b.md) · [Results](../results/cycle_checks)

## Conclusions from generated data

The proposed decision can strictly improve the two reported lower gains. The example in the derivation gives **ordinary gain 0.05 and high gain 0.025** with one final average. Every common distribution over blends of two of those forecasts has best nonnegative product zero. These numbers are on the constructed example. The empirical question is whether the same advantage is present on data collected for other purposes.

### Optimization

The [alternating-cycle algorithm](../experiments/pair_cycles.py) and an [LP over edge probabilities](../experiments/cycle_checks.py) agreed to within 2.3 × 10⁻¹⁶ over [90 problems](../results/cycle_checks/lp.csv) and five specified prices on each. There were 30 arbitrary score tables and 30 labeled panels with two different specifications of the endpoints. The [compiled routine](../experiments/cycle_mean.cpp) keeps the predecessor separately at each path length and checks the mean using a vector of vertex potentials. The largest gap between an attained price value and its potential bound was below 5.4 × 10⁻¹⁵. The largest gap in the optimal product was below 4.3 × 10⁻¹⁵ in the reported units. At most six price queries were needed in the adaptive product search on these cases. Repeated LP solves with bisected prices gave consistent bounds. No measured absolute gain fell below its Jensen lower value by more than numerical roundoff.

[Long-cycle examples](../results/cycle_checks/witness.csv) required every model, up to 64 in the largest check. The [price bound](../results/cycle_checks/range.csv) passed all 96 random tests with either the best forecast weights or fixed weights, including zeros. Fourteen further tests attained the proposed sharp bound within numerical error. This verifies particular cases of the constant 1/6. The proof, including the dependence on the overlap between the two losses, is in [section 3](pair-averages.md#3-a-sharp-price-gap-for-absolute-error).

### Sparse risk

We [calculated the binomial constants](../results/cycle_checks/binomial.csv) with exact fractions at 24 support sizes and compared the formula for the even Fourier coefficients with a sum over every sign count. The first three constants are 1/2, 8/27 and 1/4. For uniform dense weights we computed [141 finite-population cases](../results/cycle_checks/finite.csv). For 27 small cases a full LP over all equal-weight multisets of the given size agreed with the hypergeometric answer within 1.2 × 10⁻¹⁶.

For the sign class two separate optimizations compute how much risk is still unknown even with a complete table of sparse risks. One takes two distributions with matching equal-subset risks. The other approximates absolute value with a polynomial on the sign-count grid. In [113 comparisons](../results/cycle_checks/widths.csv) the maximum discrepancy was below 2.3 × 10⁻¹³. For 64 models the width was 1.0000 at support one, .2500 at two, .1352 at four, .0691 at eight and .0463 at twelve. Adding the following odd degree gave no improvement where checked. These are differences between compatible risks on the sign example, not error rates on earthquake data.

### Integrating gains and optimizing the point forecast directly

We [integrated the absolute loss separately in each histogram bin](../experiments/midpoint_checks.py), checking every midpoint against the compiled calculation and the continuous decision objective on [96 cases](../results/cycle_checks/integration.csv). Maximum discrepancy was below 2.6 × 10⁻¹⁵. The tangent planes were valid to within roundoff in the checks. On the 24 observed-only problems the direct point method agreed with the full absolute-loss LP to within 10⁻⁸. The other 72 have a continuous component, and the LP comparison for finitely many labels does not apply.

Twelve model-only runs reached 160 iterations with a remaining normalized utility gap up to .000468. In those problems the high cutoff was at or above the histogram's upper endpoint, making all high gains zero. The true optimum is zero, while the outer product tangents can take many steps to certify this near the axis. The forecast code directly handles zero high mass for the point optimizer. Observed labels can still supply high mass outside the histogram when their weights are positive. The actual reports retain both upper and feasible estimates even when the solver stops.

## What else is established?

There is clear prior art on two-predictor aggregation. [Gaïffas and Lecué](https://www.jmlr.org/papers/v12/gaiffas11a.html) show how to achieve optimal model selection aggregation rates with two functions. [Chan and Pauwels](https://ideas.repec.org/p/een/camaaa/2023-59.html) study forecast combination under absolute loss. [Berk et al.](https://arxiv.org/abs/1706.02409) give convex formulations for several group and individual criteria in regression. Alternating circuits are established in work on [degree-sequence realizations](https://arxiv.org/abs/1205.2842) and [alternating trails](https://arxiv.org/abs/math/0511675). [Diakonikolas et al.](https://arxiv.org/abs/0902.3757) study how limited independence controls expectations of halfspaces. Our question in the sign example concerns the worst discrepancy of a different function between **any two** moment-matched laws. As with the references in the two derivations, these related results narrow the possible contribution. They cannot prove that the proposal is new.

## Reproduction

Run these commands inside the study using its pinned dependencies and a C++17 compiler. The native modules write only under the current working directory's local cache. Build them once per working directory before launching parallel jobs.

~~~sh
python -m experiments.pair_cycles
python -m experiments.midpoint
python -m experiments.cycle_checks
python -m experiments.sparse_risk
python -m experiments.midpoint_checks
~~~
