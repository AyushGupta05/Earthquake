# Which extra regression protects decisions at a cutoff?

[Background](threshold-means.md) · [Stress-test plan](protocol-273.md)

A probability forecast can be very close to the truth in continuous ranked probability score (CRPS) and give the wrong decision when observations just above a boundary have extra cost. This happens even with an exact weighted mean as an extra input. Here is a proposed characterization of which transformed means fix the problem. The transformation that works particularly simply is **distance to the boundary**.

The claim concerns a prescribed class of scores. A Brier score at the cutoff is a straightforward alternative, with a square-root guarantee. The purpose of the analysis is to understand the extent to which a *continuous regression response* can recover decision stability when it is trained with discontinuous weights. It gives a way to match attention to probability errors to the magnitude of their possible cost. It does not imply statistical or computational superiority.

## Setup

Rescale the outcome to $[-1,1]$ with cutoff at zero. Let $P$ be the true law and $Q$ the forecast. Work conditionally on the available measurements. For a continuous real function $f$, subtract $f(0)$ throughout. Write $s_P=P(Y\ge0)$, $w(y)=1+3\,1_{y\ge0}$, $d_P=1+3s_P$, and

$$
 B_P=E_P[w(Y)f(Y)],\qquad A_P=B_P/d_P,\qquad H_P=E_P|Y|.
$$

The function $wf$ is continuous even though $w$ jumps. Add one observation-weighted regression to CRPS,

$$
 S_f(Q,y)=\int_{-1}^1 [F_Q(t)-1_{y\le t}]^2\,dt
            +w(y)[A_Q-f(y)]^2 .
$$

Subtracting the expected truthful score gives exactly

$$
 D_f(P,Q)=D_0(P,Q)+d_P(A_P-A_Q)^2,\qquad
 D_0(P,Q)=\int_{-1}^1(F_P-F_Q)^2\,dt .
$$

The subscript 0 denotes the identically zero response. This identity follows by completing two squares. The score is strictly proper on these ordinary laws. Multiplying the auxiliary term by any fixed positive constant changes only constants below. We use one upper weight of four in training and a downstream high weight of two. The downstream quantity of interest is

$$
 L_P(a)=E_P[(1+1_{Y\ge0})|Y-a|],\quad
 \mathcal E(P,Q)=L_P(a_Q)-\min_a L_P(a)
$$

where $a_Q$ is any minimizing weighted median of $Q$. We want bounds valid for all laws, including atoms, and all such choices. This is a cost-weighted **sum**, without dividing the high contribution by prevalence. It is distinct from the empirical requirement to lower both MAEs against a baseline.

## Proposed characterization

For a continuous, centered $f$ on $[-1,1]$ we obtain the following.

1. There is a uniform vanishing bound on $\mathcal E$ as $D_f\to0$ **if and only if** $f$ is strictly positive off zero or strictly negative off zero.
2. There is a constant $C_f<\infty$ with $\mathcal E\le C_f\sqrt{D_f}$ **if and only if** after a possible sign flip the following two conditions hold. First, $f(y)\ge c|y|$ for some $c>0$ on the entire interval. Second, $f$ is absolutely continuous with square-integrable derivative.
3. For $f(y)=|y|^\gamma$, $\gamma>0$, the worst regret over $D_f\le\delta$ has the orders below as $\delta\downarrow0$. Constants can depend on $\gamma$.

| Power | Sharp order |
|---|---|
| $0<\gamma<1/2$ | $\delta^\gamma$ |
| $\gamma=1/2$ | $\sqrt{\delta\log(1/\delta)}$ |
| $1/2<\gamma\le1$ | $\sqrt\delta$ |
| $\gamma>1$ | $\delta^{1/(2\gamma)}$ |

In particular the signed magnitude, centered at the cutoff, can fail completely. Squared distance restores consistency but gives only fourth-root control. Absolute distance gives square-root control. At that choice the score divergence is comparable in both directions, up to fixed factors, to

$$
                    D_0 + H_P^2(s_P-s_Q)^2.
$$

The right side can be arbitrarily small with a fixed probability error if nearly all the mass is close to zero. An extra Brier score on its own charges the entire squared probability discrepancy. This distinction describes the information in the scores. It does not determine which one will perform better with finite data.

## Proof of the upper bounds

Let $b=\sqrt{D_0}$. On an interval of length two, $W_1=\int |F_P-F_Q|\le\sqrt2 b$. Put $C_P(t)=E_P[(Y-t)_+]$ and $\mu_P=E_PY$. We have

$$
 L_P(a)=a+2C_P(a)-\mu_P+
             2C_P(\max(a,0))-C_P(0)+|a|s_P .
$$

The first moments and each call value change by at most $W_1$. Comparing the risks at $a_P$ and $a_Q$ cancels the terms constant in the action. Any optimum has $|a_P|\le4H_P$, by comparing with zero and the triangle inequality. Likewise $|a_Q|\le4(H_P+W_1)$. Consequently

$$
 \mathcal E\le 12 W_1+4H_P|s_P-s_Q|.
$$

This argument also gives corresponding bounds for any fixed finite positive premium, with constants depending on the premium. The necessity constructions below use the stated high weight of two.

The main identity is
$$
  3 A_P(s_P-s_Q)=B_P-B_Q+d_Q(A_Q-A_P).
$$

If $f$ is positive away from zero, $B_P\to0$ forces $H_P\to0$ by compactness away from zero. Since $wf$ is uniformly continuous, $W_1\to0$ implies $B_P-B_Q\to0$ uniformly. Thus if the regret failed to tend to zero along a sequence with $D_f\to0$, the first bound would force $H_P$ and the survival difference to stay bounded away from zero on a subsequence. The identity then gives a contradiction. A sign change of the whole response has no effect on the divergence.

If $f(y)\ge c|y|$, then $A_P\ge c H_P/4$. If also $f$ has the stated regularity, then $wf$ is absolutely continuous, and integration by parts gives
$$
 |B_P-B_Q|\le\|(wf)'\|_2 b.
$$
This proves square-root control. For $f(y)=|y|$ we additionally have $A_P\le4H_P$. Solving the identity in the other direction therefore gives the claimed comparability of divergences.

For powers above one, Jensen gives $A_P\ge H_P^\gamma/4$. Use $|s_P-s_Q|\le1$ to take the $\gamma$th root in the identity bound. For powers up to one half integrate the derivative separately inside $[-h,h]$ and outside. The inner contribution is at most $5h^\gamma$ since CDFs differ by at most one. The outer contribution is at most $b\gamma(17\int_h^1 t^{2\gamma-2}\,dt)^{1/2}$. Set $h=\delta$ for $D_f\le\delta<1$. This yields the two remaining upper rates.

## Why a vanishing bound can fail

Suppose $f$ vanishes at another point, or takes both signs. There is a finite distribution $R$ away from zero with $B_R=0$ and nonzero imbalance $J=R(Y<0)-2R(Y>0)$. A zero gives a point mass. Otherwise balance positive and negative values of $wf$ with two points. If they are on different sides and the resulting imbalance is zero, choose a smaller nonzero absolute value on one side by continuity on the segment toward zero, then rebalance. If both points are on the same side the imbalance cannot vanish.

Use the common mass $tR$ and put the remaining $1-t$ at $-\eta$ under $P$ and $+\eta$ under $Q$, choosing $t$ so that $t|J|=1.5(1-t)$. Their CRPS discrepancy tends to zero. Both numerators tend to zero, so the auxiliary difference tends to zero as well. If $J>0$, the optimal decision moves from the negative support of $R$ to $+\eta$. If $J<0$, it moves from the positive support to $+\eta$. In the empty interval between the nearer edge of the dominant support and the central pair, the true risk has slope of absolute value $.5(1-t)$ in the harmful direction. Its length stays bounded below. This proves necessity for consistency.

## Why growth and smoothness are both necessary

Assume after a possible sign flip that $f$ is positive off zero.

**Growth.** Suppose $f(a)=o(|a|)$ along a sequence. Use the previous construction with $R$ a point mass at each such $a$, keeping the same rule for $t$. Pass to one side so $t$ is constant. Take $\eta=o(a^2)$ sufficiently small that $f(\pm\eta)=o(|a|)$. The regret is at least a fixed multiple of $|a|$, while $D_f=o(a^2)$.

**Smoothness.** We show that a square-root bound forces integration against $f$ to be bounded in the norm of the CDF difference on each half. Let $U,V$ be any two finitely supported probability laws on $(0,1]$. Use the following pair of laws with a small fixed $c>0$. Use .6 at $-1$, $c$ times $U$ or $V$, and put the remainder at $\pm\eta$. Choose the high probabilities $s_P=.2-u$ and $s_Q=.2+u$ by splitting that remainder. Denote the limiting numerators by
$$
 B_1=.6f(-1)+4cE_U f,\quad B_2=.6f(-1)+4cE_V f .
$$
Order the laws so $B_2\ge B_1$. Put
$$
 u=\frac{1.6(B_2-B_1)}{3(B_1+B_2)}.
$$
The denominators are $1.6\mp3u$. Thus the limiting auxiliary reports coincide. Choose $c$ so small depending only on $f$ that $c,u<.04$ for every $U,V$. For $u>0$, $P$ has weighted median $-1$ and $Q$ has weighted median $-\eta$. The regret equals $u(1-\eta)$. As $\eta\to0$, the CRPS discrepancy tends to $c^2\int(F_U-F_V)^2$. Also $u\ge c_f c |E_U f-E_V f|$ with $c_f>0$ independent of the pair.

On $[-1,0)$ instead use .4 at $+1$, the same $c$ times either law and the remainder at $\pm\eta$. Use $s_P=.6-u$, $s_Q=.6+u$. Replace the constant numerator term by $1.6f(1)$, the factor $4c$ by $c$ and 1.6 in the formula for $u$ by 2.8. The optima are now $+1$ and $+\eta$ with the same regret. The same argument applies.

On either side square-root calibration therefore implies
$$
 |E_U f-E_V f| \le C\|F_U-F_V\|_2 .
$$
By rescaling positive and negative masses the inequality holds for any finite signed atomic measure of total mass zero. Its cumulative function can be any step function supported in the open half interval. The linear functional that maps this cumulative function to the integral of $f$ against the signed measure extends by density to $L^2$. By the Riesz representation theorem it is integration against an $L^2$ function $g$. Applying it to $1_{[a,b)}$ gives $f(a)-f(b)=\int_a^b g$. This implies absolute continuity with derivative $-g$ on the half interval and up to its endpoints by continuity. The two halves join since $f$ is continuous at zero. This proves necessity of the smoothness condition.

## Sharp examples for each power

* For $\gamma>1$ apply the one-point construction in the growth argument with $a$ small and positive. Take $\eta$ sufficiently small so $D_f=O(a^{2\gamma})$ and the regret is at least a constant times $a$.
* For $0<\gamma<1/2$ use the positive-half pair from the smoothness proof with $U=\delta_h,V=\delta_{2h}$. Take $\eta$ sufficiently small for each $h$. The divergence is of order $h$ and regret of order $h^\gamma$.
* For $\gamma=1/2$ use $U=\delta_h$ and take $V$ with survival $\sqrt{h/t}$ for $h\le t<1$, supported on $[h,1]$ with the remaining mass at 1. The same two-law calculation holds for these laws. Squared CDF distance is $h\log(1/h)$ while $E_V\sqrt Y-E_U\sqrt Y=(\sqrt h/2)\log(1/h)$. Choose $\eta$ small enough that the extra discrepancy is negligible. The resulting regret has the claimed logarithm.
* A square-root lower bound for every fixed power follows already from the positive-half construction by shifting probability $\rho$ from $1/2$ to 1 in $V$ relative to $U$. Then the discrepancy is of order $\rho^2$ and the regret of order $\rho$.

The parameters can be varied continuously for all sufficiently small tolerances, choosing the constants so the discrepancy is below the prescribed tolerance. The constructions require no change in the high cost ratio as the tolerance shrinks.

## Relation to other scores

[Frongillo and Kash](https://proceedings.mlr.press/v40/Frongillo15.html) study ratios of linear properties. [Allen, Ginsbourger and Ziegel](https://arxiv.org/abs/2202.12732) study transformed kernel scores for high-impact forecasts. [Allen](https://arxiv.org/abs/2305.07312) describes threshold weighting, outcome weighting and related forecast evaluation tools. [Pic and coauthors](https://ascmo.copernicus.org/articles/11/23/2025/) discuss aggregation and transformation of proper scores. Combining scores and eliciting a weighted mean are established ideas. Our proposed contribution is the necessity and sufficiency result for a single continuous response in this specific composite score, together with the sharp decision rates. It concerns a fixed high threshold. [Brehmer and Strokorb](https://arxiv.org/abs/1905.04233) discuss a different difficulty with eliciting asymptotic tail properties. This is a preliminary priority assessment.

A direct binary penalty at zero gives a bound through $D_0+(s_P-s_Q)^2$ without any regression inversion. For an empirical comparison it should be included alongside the continuous responses, unmodified CRPS, a weighted score on the entire distribution and a logarithmic score. None of the population arguments imply simultaneous gains against an empirical baseline on held-out records.
