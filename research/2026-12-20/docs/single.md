# Reusing the original three networks

[P16 protocol](protocol-16.md) · [posterior recovery](../experiments/mix_only.py) · [inference](../experiments/single_probe.py) · [evaluation](../experiments/single_audit.py) · [exact shrinkage curves](../experiments/direction_path.py)

For a fairer accounting of compute, train a small predictor of the [probe discrepancy](probe.md) directly on the original free model's distribution. The same three original networks define the reference and produce all the neural inputs. A prefix transform and an 80-iteration tree ensemble are additional work. The extra predictors needed to evaluate controls are never required for issuing a P16 prediction.

At each deadline average the three probability vectors, compute the old median \(r\), and obtain a scalar \(\theta\) from the waveform summaries, the distribution and the same admissible station variables. Change each histogram probability \(p_j\) to \(p_j[1+\theta(F_{j-1}+F_j-1)]\). The new point estimate is the median of this histogram, clipped to \([r,h]\). The ceiling is 90% of the distance to the nearer upper protected boundary, either 3.95 or \(T-0.05\), with no movement above the higher boundary. The high label is defined by \(Y\ge T\). Therefore the high-label error reduction for each record is exactly the change in the point estimate. This is a statement about labels, not about the largest prediction errors.

A continuous version illustrates why the estimator can still move an estimated median. With a continuous fitted CDF, the corrected median falls at original probability
\[
 u_\theta=\frac{1}{1-\theta+\sqrt{1+\theta^2}}.
\]
This is the stable root of \(u-\theta u(1-u)=1/2\), including \(\theta=0\). A positive coefficient moves upward. For the clipped maximum \(\theta=0.5\), the original quantile is about 0.618. For a nonpositive estimate, the correction is clipped back to the reference, up to grid and rounding effects. Code always transforms the **edges** and takes the piecewise-uniform median, so treating the last formula as a replacement for the deployed rule can give a different number.

## What the paired comparison measures

Each training panel reuses the indices of the older, fold-specific price estimation. The recovery program checks exact agreement with every stored median. The same check is performed on the held-out rows. The single-network-family experiment still has an in-sample calibration caveat. The controls fit exactly the same tree budget with a different feature set or target. The ordinary squared and absolute residual controls see all the features. For them the unprotected forecast can move either way. The half-step variant clips a half residual, which need not coincide with halving a clipped residual.

## Can a simpler rule catch up by shrinking its predictions?

For any of the protected decisions, write \(d_i=a_i-r_i\ge0\). Compare the entire direction \(r_i+s d_i\) for \(0\le s\le1\) with the full P16 rule. The mean-error change along the path is convex and piecewise linear. Its starting right derivative is the record average of \(d_i(2\mathbf1\{y_i\le r_i\}-1)\). Each interior ratio \((y_i-r_i)/d_i\) adds a slope jump \(2d_i/N\). Sort the kinks once and integrate the slopes. The high-label change is linear with slope minus the average of \(d_i\) on high labels. Hence the best allowable high-label error at a given overall error is attained at the largest feasible step. The code searches the full polyline and linearly interpolates within the last segment. Tests compare arbitrary interior points and the endpoint against direct record errors.

These curves use hindsight labels and give deliberately strong post-hoc comparisons. A method wins by infeasibility when no scaling of its rival achieves a sufficiently low mean error. Report those separately from wins where the competing class reaches the operating point. These curves alone cannot exclude a different correction direction, a model with extra features, or a larger ensemble.
