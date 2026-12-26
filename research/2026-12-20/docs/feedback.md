# Can ordered forecasts compete with different mixtures for every price?

[Protocol](protocol-31.md) · [Forecast and update](../experiments/adaptive_menu.py) · [Tests](../tests/test_adaptive.py) · [Historical replay](../experiments/adaptive_audit.py) · [Batch result](price-projection.md)

The information assumption changes in this experiment. A whole block of outcomes can arrive after that block has been predicted. In the replay this is a UTC date or, separately, a Monday–Sunday week. There is no requirement for events, stations, individual errors or the contents of later blocks to be independent. A fixed forecaster may be different at each price. The regret result is deterministic. A regret bound may be positive and can be large precisely when a rare earthquake contributes many reports in a single update.

## The information and the comparator

For each waveform let \(X\in\mathbb R^K\) contain all candidate predictions, including the reference. At any price \(0\le\rho\le1\) set
\[
 c_\rho(y)=1+\rho(2\mathbf 1\{y\ge T\}-1),\qquad
 L_\rho(a,y)=c_\rho(y)|a-y|.
\]
At zero this is MAE. At one it is twice the **unnormalized** high-label loss. Each fixed positive observed high-label frequency gives a one-to-one reparameterization of the normalized risk trade-off. Very small frequencies can produce very wide conditional bounds. No high reports means no conditional risk can be inferred.

Ask for an increasing menu \(z_1,\ldots,z_J\) on a price grid from zero to one. Each position competes with any fixed convex combination \(X^\top v\) across the entire history. The vector \(v\) may be different for every price. Evaluating a price between the grid points uses an interpolation derived below. At each deadline the same procedure trains on its own feedback.

## Projection and linearized excess

Start with **any** strictly positive table \(p_{ik}\). Set \(p_i=\sum_k p_{ik}\), \(x_i=\sum_k p_{ik}X_k/p_i\). Let
\[
 q^-=P_{p(1-\rho)}x,\quad q^+=P_{p(1+\rho)}x,\qquad
 z=\max\{q^+,\min\{T,q^-\}\}.
\]
The two increasing least-squares fits are computed at the current input. The final low-price weight is zero. Fit all but that position, then append the greater of its own \(x_J\) and the preceding fitted value. This is the continuous limit with a positive final weight decreasing to zero. The [comparison lemma](price-projection.md) gives \(q^+\le q^-\). The order of the prices refers to users of one prediction, not to different deadlines.

Use \(d_i=\operatorname{sign}(z_i-y)\) and choose \(-1\) when \(z_i=y=T\). Define
\[
 g_{ik}=c_{\rho_i}(y)d_i(z_i-X_k).
\]
Then for all outcomes, all positions and all \(v\) in the simplex,
\[
 L_{\rho_i}(z_i,y)-L_{\rho_i}(X^\top v,y)\le\sum_k v_k g_{ik},
 \qquad \sum_{ik}p_{ik}g_{ik}\le0. \tag{1}
\]
The first inequality is the absolute-loss subgradient bound. For the second, take \(q=q^-\) on low outcomes and \(q=q^+\) on high ones. If \(y<T\) then the only movement from \(q\) is downward from values above T, stopping at or above T. If \(y\ge T\) the movement is upward from below T, stopping at or below T. Therefore \(d_i(z_i-q_i)\le0\), and \(d\) is constant on each tied level of \(q\). At \(y=T\) this last observation uses the stated tie rule. On each such level the sum of \(p_i c_{\rho_i}(y)(q_i-x_i)\) is zero by optimality. This proves (1). In particular the master may put different priorities on all combinations of expert and price. A generic operation that happens to produce ordered forecasts does not justify this step.

## A finite, variance-sensitive bound for blocks of arbitrary sizes

Maintain capital \(W_{ikm}\) at rates \(0<m\le1/2\). Initialize with a positive probability table \(\pi\). Set \(S_0=1\). At the start of each block \(b\) use \(p_{ik}=\sum_m m W_{ikm}\) in (1) for every input in this block. Sum \(g\) over the block to obtain \(G_{bik}\) after all its labels are revealed. Set
\[
 S_b=\max(S_{b-1},\|G_b\|_\infty),\quad \gamma_b=S_{b-1}/S_b,\quad
 W'=(1-\epsilon)\pi\left[\frac{W}{\pi}\left(1+m\frac{G_b}{S_b}\right)\right]^{\gamma_b}+\epsilon\pi.
\]
Arithmetic is coordinatewise. \(\epsilon\) is the small share used to keep capital positive in floating point. Formula (1) implies that the sum of the inner capitals before taking powers is at most one. Jensen's inequality for the power, followed by mixing, keeps the capital sum at most one.

For each \(i,k\) define
\[
 Q_{ik}=\sum_b S_{b-1}(G_{bik}/S_b)^2,\quad
 E_{ik}=\sum_b(1-\gamma_b)G_{bik},\quad D_B=-\sum_b S_b\log(1-\epsilon).
\]
The accumulated linearized regret \(A_{ik}=\sum_b G_{bik}\) satisfies
\[
 A_{ik}\le U_{ik}=E_{ik}+
 \min_m\left\{\frac{S_B\log(1/\pi_{ikm})+D_B}{m}+mQ_{ik}\right\}. \tag{2}
\]
Indeed, multiply the update inequality for the log capital ratio by \(S_b\), drop the additive prior share and telescope. Use \(\log(1+r)\ge r-r^2\) for \(|r|\le1/2\) and \(W_{B,ikm}\le1\) to get (2). The possibly signed correction satisfies \(|E_{ik}|\le S_B-S_0\). The directly observed \(\max_k A_{ik}\) is a second, often much tighter, certificate of regret against **every** convex mixture. The exact prior, rates and realized scale are in the [protocol](protocol-31.md) and result files.

For instance, with bounded daily sums, a horizon-dependent geometric rate grid reaching \(1/\sqrt B\) and share \(O(1/B)\), the upper bound grows at most on the order of \(S_B\sqrt{B\log(JK\log(B+2))}\), with the usual additional term linear in the log. This follows by comparing the best rate to the nearest smaller dyadic rate, using \(Q\le BS_B\) and priors of comparable size. The finite experiment uses fixed rates and share. This asymptotic statement would require varying them with the horizon.

## Every intermediate price, with a sharp remainder

Between neighboring grid values \(a<b\), write \(r=(1-u)a+ub\) and \(z=(1-u)z_a+uz_b\). For any fixed scalar rival \(x\), the excess at price \(r\) is at most
\[
 (1-u)[L_a(z_a,y)-L_a(x,y)]+u[L_b(z_b,y)-L_b(x,y)]
 +u(1-u)(b-a)(z_b-z_a). \tag{3}
\]
Use convexity for the interpolated action, affinity for the rival and the fact that the difference in unweighted absolute errors is at most the prediction gap. Equality is attained by a low outcome below both endpoints or a high outcome above both. Even a different interpolation cannot uniformly lower the last term for this chord comparison. Moving the action down increases the high-side extreme cost and moving it up increases the low-side extreme cost. At price one the remainder vanishes.

Summing (3) yields an explicit certificate, maximized over \(k\) and over the quadratic in \(u\) on each interval. Use either \(A\) or \(U\) for the endpoint regrets. The added **integrated** cost per observation is at most
\[
 \frac16\sum_i(\rho_{i+1}-\rho_i)^2(z_{i+1}-z_i)
 \ \le\ \frac16\max_i(\rho_{i+1}-\rho_i)^2(\max_k X_k-\min_k X_k).
\]
The last inequality telescopes precisely because the outputs are ordered. It concerns a uniform integral over the displayed \(\rho\) axis. The experiment's geometric price grid is relatively coarse near \(\rho=0\). There is no uniform \(1/J^2\) worst-price claim.

## What may be original

[ML-Prod](https://proceedings.mlr.press/v35/gaillard14.html), [Squint](https://proceedings.mlr.press/v40/Koolen15a.html), [gradient scale adaptation](https://proceedings.mlr.press/v99/mhammedi19a.html) and [CRPS learning](https://arxiv.org/abs/2102.00968) already supply the main online tools. [Online quantile omniprediction](https://arxiv.org/abs/2610.21342) is especially relevant. The candidate contribution is a reduction for an **outcome-dependent high-label cost** that preserves order without spending an extra term at grid points, competes with deterministic mixtures via a linearized inequality, and controls the whole continuum by observable gaps. Its usefulness depends on actual gaps, delay, calibration and extra resources. It is a different problem from the frozen-predictor comparisons.
