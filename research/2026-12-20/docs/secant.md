# Training on the difference between two decisions

[Protocol](protocol-228.md) · [Implementation](../experiments/secant.py) · [Tests](../tests/test_secant.py) · [Price weighting](class-design.md)

Take two probability forecasts for the same signal. Turn each into its own best decision under the same loss. Observe how much better the second decision did on the label. We propose a way to use this number as a regression target for learning a whole distribution. It needs neither the derivative of the decision nor a density at its optimum.

## A loss built from endpoint actions

Fix a signal. Consider a family of conditional laws on the segment
$$
 Q_\theta=\tfrac12(1-\theta)Q_-+\tfrac12(1+\theta)Q_+,\qquad -1\le\theta\le1.
$$
Let L be any bounded cost. An action can be a vector of decisions with an average of user costs. At each $\theta$ choose a measurable optimizer $a_\theta$ under $Q_\theta$, including the two endpoint optimizers $a_-,a_+$. Assume optima are attained. Define
$$
 Z(Y)=L(a_-,Y)-L(a_+,Y),\quad
 m=(E_+ Z+E_- Z)/2,\qquad B=(E_+ Z-E_- Z)/2 .
$$
The subscripts denote the two supplied laws. Optimality gives $E_-Z\le0\le E_+Z$, so $B\ge0$. Use the convex training loss
$$
 \mathcal L(u,Y)=\tfrac12 B u^2-(Z(Y)-m)u,\qquad u\in[-1,1].
$$
For positive B it is weighted squared error with target $(Z-m)/B$ up to a constant. For an actual law $P=Q_\theta$ its conditional excess over the optimum is exactly $B(u-\theta)^2/2$. Thus it targets the interpolation parameter with strength determined by the relevance of the two endpoint decisions.

The scalar observation can be large relative to B on a single training row. No claim of low estimation variance follows. In particular the [score of the bin](#application-to-an-early-waveform) need not lose to this proposal even when the interpolation model is correct.

## A calibration inequality, including misspecification

Write $h(a)=(E_+L(a,Y)-E_-L(a,Y))/2$. This is the slope of the expected cost as a function of $\theta$. Adding the optimality inequalities for any pair of parameter values shows $h(a_\theta)$ is nonincreasing in $\theta$. Its full range is B, the difference of its values at the endpoints. Therefore, even at nondifferentiable changes of optimizer,
$$
 0\le E_{Q_\theta}[L(a_u,Y)-L(a_\theta,Y)]
 \le B|u-\theta|.
 \tag{1}
$$
Indeed first subtract the same difference at $Q_u$, where it is nonpositive. The bound is sharp. For two labels zero and one, take point masses at opposite endpoints, absolute error, $u=0$ with the action zero at the tie, and $\theta>0$. The difference equals $\theta$ and $B=1$.

At any true law P put
$$
 \delta(\theta)=\sup_{a,b}|(E_P-E_{Q_\theta})[L(a,Y)-L(b,Y)]|.
$$
The supremum includes a Bayes action for P. Let $u_*$ minimize the conditional training loss over $[-1,1]$ and let e be the conditional training excess of u. For $B>0$, $u_*$ is the clipped value of $(E_P Z-m)/B$. Since $(E_{Q_\theta}Z-m)/B=\theta$ we have $B|u_*-\theta|\le\delta(\theta)$. The constrained quadratic gives $e\ge B(u-u_*)^2/2$. Applying (1) and transferring the comparison back to P gives
$$
 \mathrm{Reg}_P(a_u)\le2\inf_\theta\delta(\theta)+\sqrt{2Be}.
 \tag{2}
$$
When B vanishes, every chosen optimizer on the segment is equally good under every member of the segment by (1), so the same assertion follows directly. Under misspecification a zero training loss difference does not imply a correct distribution. For example take both endpoint laws concentrated at zero with the truth always one. Even a perfect fit gives unit absolute error. The approximation term is indispensable.

For random X suppose the family, actions and training target are fixed independently of the evaluation outcome given X. Average (2) and use Cauchy–Schwarz for the last term. In a finite price menu with true prevalence p, the joint cost
$$
 L(a,y)=\sum_j w_j |a_j-y|\left[\frac{1-t_j}{1-p}1_{\{y<T\}}+\frac{t_j}{p}1_{\{y\ge T\}}\right]
$$
has expected regret $\sum_j w_j D(t_j)$ when the action set is the full product, since optimal decisions can be chosen separately. Each $a_u$ is ordered in price. With the optimal weights of [P227](class-design.md), normalized physical range one and multiplier C,
$$
 \max_j D(t_j)^2 \le C \left[ 2E\inf_\theta\delta_X(\theta) +\sqrt{2 E B_X\, E e_X} \right] .
$$
This is one possible link between the two results. A more direct inequality is useful under exact specification. Let $B_j$ be the single-price B, including the class cost, so $B=\sum_j w_j B_j$. Then
$$
 D(t_j)\le\sqrt{2 E(B_j^2/B)\, E e_X}
$$
with the zero-over-zero term set to zero. This follows by applying (1) at price j and Cauchy–Schwarz with weights B. The weight design for (1) of P227 need not minimize this last expression. The fourth-root dependence in the combined bound can be weak.

## Application to an early waveform

Each deadline uses only features available from that prefix, station metadata and the same fifteen calibrated-input neural models as the earlier experiment. The base histogram with probabilities $p_i$ has cumulative grid values $F_i$. Use two endpoint probabilities
$$
 p_i^\pm=p_i[1\pm(F_i+F_{i-1}-1)].
$$
This gives exactly the previous [P15 warp](../experiments/probe.py) on the whole interpolation segment. The cost uses ratios k from one through 32. At smoothed prevalence p the corresponding user has $t=kp/(1-p+kp)$. Both endpoint decisions are weighted medians. With uniform density inside each bin, integration uses the area under the CDF and splits exactly at T even when it lies inside a bin. The tests use an independent piecewise integration split at both decisions, T and all edges.

The score control uses $S_i=F_i+F_{i-1}-1$. Its nominal mean is zero and $E_{Q_\theta} S=\theta E_{Q_0} S^2$. This gives a second regression with the same nominal population target. The control removes dependence on the user costs in the update itself. Other controls isolate the role of averaging prices, using only a single price, shrinkage and the earlier upward probe.

Three calibration blocks supply out-of-sequence predictions. After fitting the price curve, the [P153 procedure](predictable-results.md) selects **one point** for the deployed signal by combining at most two candidate reports. It can also select the original reference or the equal pool. The estimated class frequencies, shrinkage, restricted function class, omission of tiny loads and eventual choice of one action are implementation choices. The displayed bounds apply to the mathematical score and price curve. They are not claims about the selected forecast on held-out earthquakes.

## Attribution

Earlier work includes [decision calibration](https://arxiv.org/abs/2107.05719), [calibration by distribution matching](https://arxiv.org/abs/2310.20211), [task-aware prediction loss](https://arxiv.org/abs/2211.05116) and [direct decision rules for forecasting](https://arxiv.org/abs/2612.22554). Conditional moment regression and the monotonicity of slopes of a Bayes envelope are classical. P15 already targets a correction from two prescribed actions. The proposed change is to choose both probes as endpoint **Bayes actions**, use their difference to normalize the training loss, and train against a common distribution of downstream prices. Whether this improves over the old probe or a plain score is an empirical question.
