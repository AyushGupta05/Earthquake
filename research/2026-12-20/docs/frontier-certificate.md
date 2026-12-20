# A finite comparison with every convex combination

[Prespecified P24 experiment](protocol-24.md) · [Envelope algorithm](../experiments/price_frontier.py) · [Risk kernel](../experiments/price_core.cpp) · [Scalar decision](../experiments/ordered_pool.py) · [Finite correction](finite-order.md)

## What is being compared

On one training panel let \(x_i\) be a vector of 26 predictions at station record i. There is a reference forecast, 19 medians of a corrected distribution at different event weights and six independently fitted cost regressions. A competitor can predict \(x_i^T\alpha\), with a single nonnegative vector of weights summing to one, shared across the panel. The competitor can use different weights at each price. It cannot use a different \(\alpha\) for each waveform at that price. This is a substantial restriction. The ordered rule can leave this class via nonlinear, input-dependent changes.

For each row the design distribution is half a point mass at the catalogue label, one quarter of the original five-head distribution and one quarter of the P15 correction of that distribution. Predictions by the correction and six regressions on a training row exclude that row's sequence in an inner rotation. The underlying neural networks have seen the panel. The calibration criterion is intentionally a blend, so it measures neither pure out-of-fold performance nor independent calibration. The generic regression experiments have a separate calibration fold. The panel weights account for high-label sampling.

Let \(M,H\) denote overall and high-label conditional MAE under this design. Write \(L_s=(1-s)M+sH\), \(s\in[0,1]\). At fixed s, minimizing \(L_s\) over the simplex is a convex optimization problem. A finite numerical search need not reach its solution. The following construction measures how far the whole menu could be from it.

## Lower bound at a queried price

Subtract the loss of the constant T from each coordinate throughout. This common shift has no effect on regret. For a continuous histogram distribution F and its integrated CDF J, the resulting mean coordinate for a prediction z is
\[
 m(z)=2[J(z)-J(T)]-(z-T).
\]
The unnormalized high coordinate is \(-(1-F(T))(z-T)\) below T and \(m(z)-F(T)(z-T)\) at and above T. For the point mass use the literal difference of absolute errors, testing the actual label with a weak inequality at T. Aggregate then normalize H by the panel high mass.

For a search point \(\alpha_0\) form a supporting plane for each coordinate. The density term uses exact CDF slopes. At an observed residual \(e=x^T\alpha_0-y\) use \(b=\operatorname{clip}(e/\delta,-1,1)\). The plane for \(|e|\) with this slope may be too high. Subtract **the exact slack** \(|e|-be\) from its intercept. Then \(|e'|\ge be'\) for every other residual \(e'\). This remains true when a preliminary optimizer stops early. For either coordinate a weighted sum gives a valid lower plane on all of the simplex. Store its values at the pure vertices.

Take any convex mixture of the saved pairs of planes. At a new price s combine the two coordinates linearly. The smallest of its values at the simplex vertices lower bounds the optimum over all competitors at that price. Maximizing that bound over the plane weights is a finite matrix game. The program evaluates the bound directly at its returned feasible probabilities. It does not use a successful optimizer flag as evidence of accuracy. A mixture learned at one price gives a valid lower bound at every other price.

## From endpoints to a continuum

Start with the 26 original predictions. Add feasible optimized predictions where a gap at the current lower-envelope knots is material. The numerical search can stop at 40 distinct queries, with up to 48 SLSQP iterations at each. The **actual** endpoint lower bound remains usable even if the numerical target has been missed. Retain the active prediction on every positive-length support interval. Let \(D_s=\min_\alpha L_s(x^T\alpha)\). It is concave in s because it is the infimum of affine functions. For a single decision z held fixed throughout one interval, \(L_s(z)-D_s\) is convex. Thus an affine interpolation of valid excess upper bounds at the two endpoints covers the entire interval.

At each endpoint add the signed change incurred by ordering the active predictions to the old gap bound. This gives the reported bound for the new rule. A negative value is possible since the ordered prediction can be outside the original convex class. The working target is \(0.0002(1-s)+0.01s\). A maximum bound-to-target ratio at most 1 certifies this target at *all* prices under the specified design, within numerical accuracy. The bound is evaluated for each fold and deadline separately. These floating-point checks are not interval arithmetic or a machine-checked proof.

The interpretations of **ordered** and **same forecast** are important. At higher costs the output cannot decrease on any waveform. One can choose the appropriate prediction from the list after fitting. There is no requirement that 1, 3 and 5 second estimates themselves be ordered. The information changes with time, and a downward revision can be correct.

## Two order algorithms

[P24](price-projection.md) uses an endpoint adversary. Pair each interval with the prices at its two endpoints. Allocate an adversary probability to each constraint, adding a small positive amount for stability. For interval j give the low-label loss weight \(\ell_j=\sum_{b\in\{L,R\}}p_{jb}(1-s_{jb})\), and the high-label loss weight \(h_j=\ell_j+\sum_b p_{jb}s_{jb}/\pi\), where \(\pi\) is the design high mass. Their ratio is ordered. Two weighted isotonic projections followed by clipping T give a single response to the adversary. The game over the responses gives a mixture and a new request. The final forecast takes a weighted average of responses, so its actual cost is at most the randomized cost. The fit targets endpoint excess at most \(10^{-7}\) and stores the realized bound.

[P36](finite-order.md) uses decreasing-gap comparisons. Every pair sees just two scalars or two bits. There is no endpoint game or iterative convergence assumption in the binary version. The continuous version uses bisection on a convex function on \([0,1]\). On a bounded numerical range, 44 subdivisions leave a negligible share uncertainty. Both transformations give certificates relative to the **same** active frontier. The raw action replay is checked explicitly.

## Returning one number

Include the original reference among the decision options. On the lower hull of their calibration costs, find the randomized pair and probability maximizing the product of the two nonnegative gains. Along an edge those gains are affine, so check the endpoints and at most one interior stationary point. Use the deterministic mean of the two predictions. Convexity of absolute error protects both gains relative to that randomized plan under the design. This does not optimize the exact product after deterministic averaging. P26 tackles the latter problem directly. The variant with extra emphasis on overall error uses the square of its gain in the product. If both improvements cannot be obtained, inspect the actual retained solution and any zero-gain cases.

## What did the ordering contribute?

The primary earthquake experiment covers 75 fold-by-deadline panels. Both versions of P36 met all fitted bounds, with maximum ratio about 0.966. Of 3,890 assigned endpoint comparisons, 3,832 improved by more than \(10^{-9}\) using interpolation and none rose materially. The 33,571 gates with a crossing in calibration used only 1,334 interior coefficients. This motivated checking the binary version. Both versions had already been specified in the protocol.

On the original held-out data, the largest endpoint increase relative to the raw active menu was within \(10^{-7}\) on 8 of 75 panels for P36, 12 for its binary version, 6 for the P24 game and zero each for sorting, ordinary isotonic regression or a single uniform importance scheme. The worst individual endpoint increase was 0.01259 for P36, 0.01249 for its binary version, 0.02670 for P24, 0.1042 for ordinary isotonic regression and 0.1816 for sorting. These are fixed **training-prevalence** costs. Very small and very large tail fractions in a test fold change their interpretation. Report the prevalence ratios. An unweighted average across these 75 panels is descriptive.

The selected P36 scalar reduced high-label error 30.91% versus the original on the 15-cell macro average. Its raw counterpart already achieved 30.66%. The raw counterpart improved all-record MAE by slightly more, 2.470% versus 2.467%. The main evidence for the order step is its predictability as cost changes and its calibration and transfer behavior across prices. Attributing the full scalar gain to ordering would be misleading.
