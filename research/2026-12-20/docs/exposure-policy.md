# Trading correction size for robustness to station coverage

[Protocol](protocol-14.md) · [Estimator](../experiments/exposure_policy.py) · [Fit and audit](../experiments/exposure_guard.py) · [Independent LP](../tests/test_exposure_policy.py)

When many receivers measure the same earthquake, prediction quality can look different depending on whether we choose a record or an earthquake uniformly. It is entirely possible for the same method to improve the average across records and make the average across events worse. This matters when a network adds stations, retention rules change, or a new application counts one event once.

The [first exposure check](exposure.md) found this in the global and Italian catalogues. The new aim is to preserve as much of P11’s improvement as possible while guarding **a range of ways to count each event**. This question concerns a change to the evaluation measure within the observed support. It does not model every aspect of a real change of sensor network.

## Admissible exposure profiles

A row \(i\) has multiplicity \(n_i\), the number of retained records with its event identifier. This includes repeated channels and counts across all retained stations. The original estimator uses weight one. Giving every earthquake total weight one uses \(1/n_i\). Consider all positive weights \(w(n)\) such that \(w(n)\) is nonincreasing and \(nw(n)\) is nondecreasing. On sorted distinct sizes \(n_1<\dots<n_D\) this amounts to

\[
 w_1=1,\qquad n_jw_j/n_{j+1}\le w_{j+1}\le w_j.
\]

Only relative weights matter. Gaps in the observed support cause no additional constraints, since a feasible pair can be interpolated in log space with slope between −1 and 0. The family includes \(n^{-\beta}\) for \(0\le\beta\le1\), and an upper cap on total weight per event. It covers many other profiles too. The condition does not require concavity of the event’s total weight.

### Both endpoints can agree and be wrong

Take sizes 1, 2, 4 with totals of paired error change −2, 5, −3. With row weights the sum is 0. With event weights it is −0.25. At the admissible profile \((1,1,1/2)\) it is +1.5. Dividing by the positive total weight to get a mean preserves each sign. Many more than three records can contribute to each total. This is a mathematical example.

## An exact adversary in one backward pass

For any signed totals \(b_j\) at the distinct sizes, let \(V_j\) be the maximum possible tail sum starting at size \(j\) with its weight fixed to one. Because all subsequent weights scale by that same factor,

\[
 V_D=b_D,\qquad V_j=b_j+\max\{V_{j+1},(n_j/n_{j+1})V_{j+1}\}.
\]

Thus \(V_1\) is the support function of the whole weight family. A maximizing profile is recovered by multiplying the selected factors forward. The recurrence follows by backward induction because the next weight multiplies the optimal continuation and can be set to either endpoint according to its sign. This handles \(2^{D-1}\) extreme paths in \(O(D)\) work. The largest normalized excess \(\max_w w^\top b/(w^\top m)\) can be found by finding a zero of the same support at \(b-\rho m\) with nonnegative, nonzero masses \(m\). The implementation uses the maximizing profile to update the ratio and checks convergence. This is [fractional programming](https://doi.org/10.1287/mnsc.13.7.492). The same computation checks the minimum fraction retained in any selected population by reversing the sign.

## Learning a multiplier without using event size at prediction time

Let \(d_i\) be a proposed upward movement from reference \(r_i\), restricted to the interval with endpoint no higher than \(T\) on moving records. The actual prediction is \(r_i+d_i x_{g(i)}\) for \(0\le x_g\le1\). The group depends only on two outputs available at the station. The proposed correction is the [rank-to-quantile rule](quantile-budget.md). There are 49 multipliers.

For any case with \(d_i>0\) put \(z_i=\operatorname{clip}[(y_i-r_i)/d_i,0,1]\). The exact change in absolute error is
\[
 \delta_i(x)=d_i[x_{g(i)}-2\min\{z_i,x_{g(i)}\}].
\]
This identity includes ties at the original forecast. For every \(y_i\ge T\) it becomes \(-d_i x_{g(i)}\). Let \(p_i>0\) denote the original calibration weights, incorporating the sampling design, and let \(\mathcal A\) contain every upper set of the binned risk score and every upper severity set starting at or above \(T\). P14 solves the following problem.
\[
\begin{aligned}
\max_{0\le \alpha,x\le1}\quad&
 .95\alpha+.05\ \frac{\sum_i p_i d_i x_{g(i)}}{\sum_i p_i d_i}\\
\mathrm{s.t.}\quad&
 \sum_i p_i w(n_i)[\delta_i(x)+.02d_i x_{g(i)}]\le0 && \forall w\\
&\sum_{i\in A}p_i w(n_i)d_i (\alpha-x_{g(i)})\le0
 &&\forall w,\ A\in\mathcal A .
\end{aligned}
\]

If the total proposed movement is zero, use the reference and mark retention as vacuously one. Zero-denominator subsets impose no restriction. If the solver selects zero movement where positive movement was possible, retained saving is zero. The objective and margin are specified research choices.

The second family enforces retention of the proposed **observed** high-label saving simultaneously at every severity threshold above \(T\). By positive sums it covers all nonnegative nondecreasing severity weights supported there, including a step at \(T\). The risk-score constraints similarly protect proposed **movement** under every nonnegative nondecreasing utility of the score bin. The latter becomes expected tail gain if the conditional high rate has the assumed form. It does not bound risk for every arbitrary intersection of a risk bin with a new label group. The count profile can differ for each inequality.

## Solving and checking the optimization

Every constraint is linear or convex piecewise linear. The all-zero multipliers and zero worst retention are feasible. Solve a small LP with only a subset of cuts and find the adversarial weights at the solution. A violated retention constraint gives a linear cut. For the cost take a supporting plane of the weighted convex function. Each row chooses slope \(d_i(1.02)\) when \(x_{g(i)}\ge z_i\) and \(d_i(-.98)\) otherwise. The right-hand side is the sum of \(2d_i z_i\) over the first set with the same weights. Such a cut removes the infeasible solution without excluding any feasible one. There are only finitely many combinations of signs, profiles and subsets in exact arithmetic.

The relaxed objective is an upper bound. At termination the code recomputes the largest error excess with margin per unit of proposed movement, and the minimum retention, allowing a tolerance of \(2\cdot10^{-8}\). An omitted score cell applies zero change on future rows. A common multiplier control uses the same zero default and bisection on the convex feasible interval containing zero. The test suite compares 72 small problems to independent LPs with explicit absolute-value variables and enumeration of every admissible extreme profile. Another 45 batches exercise the weighted support and normalized ratio directly.

## Interpretation and prior work

[Informative cluster size](https://pmc.ncbi.nlm.nih.gov/articles/PMC4394393/) and the [difference between unit and cluster estimands](https://pmc.ncbi.nlm.nih.gov/articles/PMC9908044/) are established statistical problems. [Risk prediction with informative cluster size](https://link.springer.com/article/10.1186/s12874-021-01321-x), [distributionally robust optimization with order cones](https://link.springer.com/article/10.1007/s10288-021-00484-z), [Pareto robustness](https://proceedings.mlr.press/v139/martinez21a.html), [minimax group fairness](https://arxiv.org/abs/2011.03108) and [fairness without harm](https://papers.neurips.cc/paper_files/paper/2024/file/7103cd82de95a7b30983fcf74ba499ac-Paper-Conference.pdf) all bear on this approach. Neither weighting, optimization with linear cuts, nor programming over nested inequalities is inherently novel. The narrower candidate is an exact robust **relative forecast improvement** objective for an unknown multiplicity profile, severity utility and score utility, with a very small deployment rule that never sees the multiplicity.

P14 enforces the constraints on the weighted calibration panel. The original inner panels are in-sample relative to the networks. A disjoint calibration analysis is therefore important. The auxiliary split uses half of the held-out sequences to recalibrate for the other half and then reverses those roles. It requires extra labelled data, and it cannot be done in two single-sequence Italian folds. A held-out pass is empirical, even with a disjoint panel. Changing the grouping or the weights in the test after seeing outcomes cannot retroactively change the prespecified criterion.
## Numerical sensitivity

The [first and second fits](../results/exposure_precision.csv) use a BLAS inner product and explicit NumPy sums respectively. On this Mac, Accelerate emitted floating-status warnings in the first version. The second uses explicit sums, batches the independent ratio problems and passed the same tests with runtime warnings promoted to errors. The published CSV files use that second version. All primary P14 forecasts on the four available historical datasets agreed within \(10^{-9}\). For the auxiliary disjoint calibration on the separately retrained GEOFON models, two 1 s forecasts changed by more than \(10^{-6}\), with a maximum of 0.134. The aggregate MAE difference changed by 0.0000051 and its sign stayed positive. Both variants therefore fail this test. The linear objective need not identify a unique multiplier vector. Retain the fitted coefficients when reproducing a prediction. A strict deterministic tie-break is worth testing before deploying an implementation across machines.
