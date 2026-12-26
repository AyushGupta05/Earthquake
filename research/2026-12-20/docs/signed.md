# Can lowering some forecasts buy more accuracy?

A second development branch tested whether permitting downward corrections could improve the overall trade-off. P4 and P5 retained their original definitions.

## Sign and size

Write \(r\) for the reference and \(d\ge0\) for an upward movement. Exactly
\[
 |r+d-y|-|r-y|=d-2\min\{(y-r)_+,d\}.
\]
Only the mass on the left of \(r\) matters from that side of the distribution. In P4, [signs.py](../experiments/signs.py) fits the probability \(c=\Pr(Y\le r)\) with a weighted ridge logistic regression using the pooled log odds as an offset. Inputs describe the location, spread, skew, mass near the forecast, high-label probability and phase in the 0.1 magnitude grid. Training uses the underlying network's own in-sample training predictions and labels. Holding both conditional shapes fixed while replacing the mass is a standard probability update. It is also the minimum KL change, by decomposing KL into a two-point mass term and two nonnegative conditional KL terms.

For \(y\ge r\), let \(s(y)=(F(y)-F(r))/(1-F(r))\). P4's upper envelope is
\[
 c+(1-c)\min\{\rho s(y),1-(1-s(y))/\rho\}.
\]
The sign is treated as exact and the conditional sizes are stressed. [anchored.py](../experiments/anchored.py) integrates this expression and inverts it at the weighted median level. A degenerate sign probability in the original forecast disables the move. The same training-panel expense method determines the price. This is a modeling choice. It cannot guarantee that an in-sample logistic fit generalizes.

## Bidirectional experiment

For \(r<T\), permit decreases up to 0.25 with a half-gap restriction to preserve the M3.95 flag. For upward moves retain the original interval. Give the sign event a density-ratio radius of its own, and allow independent density distortions on either side. For decreases, reflect \(Y,r\) and use the same upper envelope for the reflected loss change. Every high label is now hurt by the entire downward movement, so its worst expected cost is the movement times the **upper** bound on high probability. That bound is the upper sign-complement probability times the upper conditional high probability. The same distribution can attain this and the worst downward mean cost because the latter depends only on the conditional distribution below the reference and its mass.

Let \(B\ge0\) be the worst-case amount of high-label improvement from upward moves and \(H\ge0\) the worst-case damage from decreases, both unnormalized. For \(0<\epsilon\le1\) use the adverse signed value \(H/\epsilon-B\). Smaller values give a larger penalty to damaging a large earthquake. For a decrease of size \(u\), the optimizer solves
\[
 2U_{\rm reflected}(-r+u)-1+k\,p_{\rm high}^{\max}/\epsilon=0
\]
with projection to the allowed range. For an increase use the anchored formula. At zero the left derivative cannot exceed the right derivative. This follows from the sign interval and \(p_{\rm high}^{\max}/\epsilon\ge p_{\rm high}^{\min}\). The coordinate objective is convex. At most one direction has a strictly beneficial derivative.

The first screen used the ordinary 25% expense setting (also 10% and 60%). A penalty did not ensure a negative value of \(H/\epsilon-B\) on the fitted panel. The second screen explicitly matched the penalized high-label gain of the best **upward-only** MAE act. First increase the price until this target is attained. Then spend a fraction of the remaining improvement on high labels. The model-predicted cost rises and the penalized high-label cost falls as price increases, by adding the two optimality inequalities at different prices. The code reverts to the restricted one-sided problem if the finite price search cannot find a feasible match. The signed tests do not guarantee that every high-label loss is protected.

## Result and selection

These were exploratory GEOFON, smaller GEOFON and Chile screens using the same observations as the other development work. Some versions mixed the observed sign with the five-second posterior evaluated at an earlier reference during training only. This was an auxiliary teacher, with zero access to future observations during prediction. The strongest gains in one setting did not transfer reliably to the others. For example, using the narrower sign uncertainty radius 1.04 with a 5% harm factor and the constrained price gave an overall change near −0.000006 at 1 s on the strict retraining, but +0.000047 on the archived GEOFON comparison. On Chile the corresponding choice made the high-label MAE smaller at all times while increasing worst-error CVaR. The raw screens are the `signed_dev_*.csv` and `signed_match_*.csv` tables. These choices were not promoted to the original five-catalogue benchmark.
