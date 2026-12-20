# When simultaneous improvement is impossible

A tail guarantee is easy to misinterpret. An unchanged forecast always avoids increasing average error. It does not deliver a strictly lower tail error. A changed forecast can protect every high label, but if the original forecast is already the unique conditional median, it cannot also preserve population MAE. This remains true for randomization independent of the label given the prediction inputs. The conditional risk is strictly larger than its minimum at every other action. Integrating gives strict excess whenever a positive probability of actions changes.

This concerns the information available to the corrected predictor, including all model outputs, station features and the prefix. Being a median given just one model's output need not imply being a median given all of them. Gains can come from extra information, estimation error, calibration or a poor original decision.

## A quantitative restriction

Suppose the corrected action is \(a(X)=r(X)+d(X)\) with \(d\ge0\). Use \(F_X\) for the actual conditional CDF, \(\eta(X)=(1-2F_X(r))_+\), and \(\pi(X)=\Pr(Y\ge T\mid X)\) with \(\mathbb E\pi>0\). Assume the CDF increases by at least \(ct\) between \(r\) and \(r+t\) for \(0\le t\le d\) with a common \(c>0\), and all second moments below exist. Then
\[
 E[|a-Y|-|r-Y|\mid X]
   =\int_0^d (2F_X(r+t)-1)\,dt
   \ \ge\ cd^2-\eta d .
\]
Consequently overall MAE nonincrease forces
\[
 \big\|d-\eta/(2c)\big\|_2\le \|\eta\|_2/(2c).
\]
A high-label saving can never exceed \(d\), by the triangle inequality. Apply Cauchy–Schwarz to \(\mathbb E[\pi(d-\eta/(2c))]\). The conditional improvement cannot exceed
\[
 \frac{\mathbb E[\pi\eta]+\|\pi\|_2\|\eta\|_2}{2c\,\mathbb E\pi}.
\]

Thus a useful correction needs either appreciable underprediction probability, a weak penalty for moving away from the median, or additional information. The bound can be loose. The lower growth assumption is substantive and can fail for rounded magnitudes, flat quantile intervals or very uncertain signals. It is not estimated from these catalogues.

## A second restriction without a density assumption

Let \(d\) be any frozen upward direction and consider a scalar adjustment \(s\in[0,1]\). Convexity gives
\[
 E[|r+sd-Y|-|r-Y|]\ge s\,E[d(2\mathbf 1\{Y\le r\}-1)] .
\]
The right side uses the right derivative at a tie. A positive empirical derivative rules out **every** positive scalar shrinkage as a fix for that empirical cell. A negative derivative allows a small mean-improving step, although a tail improvement still needs a positive move on a high-label case below the threshold. The same argument holds conditionally on a fixed cohort. This is why a failed direction can require changing which records move. See the [finite-cohort audit](active.md).

## No universal improvement under arbitrary selection

Take any input where the action changes. A population concentrated at that input with \(Y=r(X)\) makes the reference exact and the corrected forecast worse. If a nonempty high tail is required, add a sufficiently small mass of high labels. The positive contribution remains. This counterexample is compatible with the pointwise high-label protection. A statistical guarantee on mean cost therefore needs sampling assumptions or assumptions about the conditional law. A good empirical comparison on the original datasets is a narrower claim.
