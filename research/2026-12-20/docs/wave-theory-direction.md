# How accurately must a weak feature's direction be learned?

[Overview](wave-theory.md) · [Population model](wave-theory-proof.md) · [Post-simulation checks](wave-theory-local-checks.md)

**Proposed result for independent review.** In a specified family the maximum first-order high-MAE gain under an exact overall cap equals a baseline slope times the size of a new signal. A model that must keep a fraction $\kappa$ of that gain needs approximately cosine $\kappa$ accuracy on the signal direction. This necessity holds even for nonlinear prediction rules. The analysis concerns a vanishing signal and a shrinking gain target. It cannot substitute for the study's fixed 5% criterion.

## 1. The local price of a gain

Use the base score and label distributions of the [experiment](wave-theory-proof.md), with the baseline calibrated at the actual test prevalence $p=p_0$. Define

$$
\phi(k)=\inf_{f(B)}\{C(f)+kT(f)\},\qquad
h(z)=T(f_{\exp z}),\qquad
k_0=\frac{p}{1-p},\quad L=-h'(\log k_0)>0,
$$

where $f_k$ is the minimizing weighted median using only $B$. The frozen baseline $b=f_{k_0}$ has high MAE $h_0$. Evaluating the same competitor at two nearby weights brackets the difference quotient of $\phi$ between their two high risks. Continuity yields $\phi'(k)=h(\log k)$ and $\phi''(k_0)=-L/k_0$.

The code uses $h(z)=J(-z-a^2/2,a)$ from Section 2 of the population note. Write $v=-\log k_0-a^2/2$. Differentiating the Gaussian convolution, including the jump of size one at zero, gives

$$
L=\frac{e^{-v^2/(2a^2)}}{a\sqrt{2\pi}}+
\frac{l}{2}\{M_2(v,a)+M_1(-v,a)\}.
$$

For the focal design $L=0.14446427$. The slope is a property of the baseline risk curve. It need not have this value, or even exist, for a fitted predictor.

Let the additional observation $X$ have laws $Q_0,Q_1$ in the two classes, conditionally independent of $(B,Y)$ given $H$. Set $Z=dQ_1/dQ_0>0$ and $s^2=E_0(Z-1)^2$. Conditioning on $X$ changes the weight to $kZ$, giving the exact weighted Bayes risk

$$
\phi_X(k)=\inf_{f(B,X)}\{C(f)+kT(f)\}=E_0\phi(kZ).
$$

**Claim.** Suppose $s\downarrow0$ and $E_0|Z-1|^3=o(s^2)$. The largest possible *absolute* reduction of high MAE while keeping overall MAE at most $R(b)$ is

$$
G_X=Ls+o(s).
$$

**Proof.** Take $k=k_0(1+rs)$ for fixed $r\ge0$. A second-order expansion gives

$$
\phi_X(k)=\phi(k_0)+k_0rs h_0-\tfrac12 L k_0(r^2+1)s^2+o(s^2).
$$

Here $E_0(kZ-k_0)=k_0rs$ and $E_0(kZ-k_0)^2=k_0^2(r^2+1)s^2+o(s^2)$. Near $k_0$ the third derivative is bounded by smooth Gaussian convolution. Outside any fixed neighborhood, the Taylor remainder is bounded by a constant times $|kZ-k_0|^3$ because the risks of clipped forecasts are bounded and $\phi$ grows at most linearly. The condition on the third moment controls both regions. Expanding $E_0[Z h(\log(kZ))]$ in exactly the same fashion to first order shows the new minimizing median has high risk $h_0-rLs+o(s)$.

For this median the overall risk difference is

$$
(1-p)[\phi_X(k)-\phi(k_0)-(k-k_0)T(f_k^X)]
=\tfrac12 pL(r^2-1)s^2+o(s^2).
$$

Thus every fixed $r<1$ is feasible eventually, giving the lower bound by taking $r$ up to one. For **any** predictor saving $g$ on the high class, its overall change is at least $(1-p)[\phi_X(k)-\phi(k_0)-(k-k_0)(h_0-g)]$. Set $r=1$ in this inequality. The cap implies $0\ge p s(g-Ls)+o(s^2)$. This proves the converse.

The same argument applies to bounded class losses with a smooth base Bayes frontier under the stated conditional independence, provided the weighted minimizer can be chosen measurably and $L>0$. If the gap is measured relative to baseline high MAE, divide the leading term by $h_0>0$.

### Finite information bound and the scalar sign cost

The derivative magnitude of $h$ is bounded everywhere by $M=(1+3l/4)/(a\sqrt{2\pi})$. Indeed the common loss as a function of log odds is increasing with total variation $1+3l/4$, and the density used in convolution is at most $1/(a\sqrt{2\pi})$. Consequently $\phi''(k)\ge-M/k$ for $k>0$. Integrating from $k$ to $kZ$ and averaging gives

$$
0\le \phi(k)-\phi_X(k)
\le M k\, E_0[Z\log Z-Z+1]
= M k\, D_{\rm KL}(Q_1\Vert Q_0)
\le M k s^2 .
$$

The first inequality follows from ignoring the cue. The last uses $\log Z\le Z-1$. Thus if the base-only lower bound $(1-p)\phi(k)-((1-p)k-p)t$ at some $k\ge k_0$ exceeds the overall cap by more than $(1-p)Mks^2$, the extra cue cannot make a high limit $t$ feasible.

For $Q_0=N(0,1)$ and known positive sign, $Z=\exp(\mu X-\mu^2/2)$ and $s^2=e^{\mu^2}-1$. For one rule serving both signs use the symmetric mixture, with $Z=e^{-\mu^2/2}\cosh(\mu X)$ and $s^2=\cosh(\mu^2)-1$. The third absolute moments of $Z-1$ are respectively $O(\mu^3)$ and $O(\mu^6)$ by Taylor expansion with Gaussian exponential moments. Hence the two optimal high-MAE savings for small $\mu>0$ have very different sizes,

$$
G_{\rm known}\sim L\mu,\qquad G_{\rm both}\sim L\mu^2/\sqrt 2.
$$

For the fixed 5% objective at $\mu=0.35$, the [base-only dual gap](../results/wave/theory_kl.csv) exceeds 0.00005876. The symmetric cue can close at most 0.00001684 of that gap at this weight. This independently rules out a single policy for both signs. The [direct frontier check](../results/wave/theory_local.csv) at $\mu=0.025$ finds gains of 0.003656 and 0.00006385. Their ratios to the leading terms are 1.0122 and 1.00005. The check reevaluates overall risk at two bracketing weights with 45-digit arithmetic and a different integration rule.

## 2. A converse for arbitrary decisions in higher dimension

Let $X\mid H\sim N(\mu H u,I_D)$ for an unknown unit vector $u$. All other test distributions are unchanged. Define success as a high saving of at least $\kappa L\mu$ with unchanged or better overall MAE, for fixed $0<\kappa<1$. For a given forecast $f$ let $S_f$ contain all directions on which it succeeds.

**Necessary geometry.** If $S_f$ is nonempty, it lies in some spherical cap

$$
\{u:v^\top u\ge\kappa-o(1)\},\qquad \|v\|=1,
$$

uniformly over all predictors and all finite dimensions as $\mu\downarrow0$.

**Proof.** Risks are continuous in $u$ for a clipped forecast by continuity in total variation of the Gaussian family. We may clip any predictor, enlarging its success set. Let $w$ be the closest point to the origin in the compact convex hull of the resulting success set. There is a finite distribution of successful directions with mean $w$. Success for that distribution's mixture follows by linearity in the evaluation law.

For independent draws $U,U'$ from this distribution, the mixture cue's squared likelihood fluctuation is

$$
s^2=E\exp(\mu^2 U^\top U')-1
=\mu^2\|w\|^2+O(\mu^4).
$$

This follows by integrating the product of two Gaussian likelihood ratios. The remainder is uniform since $|U^\top U'|\le1$. Jensen's inequality for the third absolute moment gives $E_0|Z-1|^3=O(\mu^3)$ uniformly, by the one-dimensional result along each unit direction. At $k=k_0(1+\kappa\mu)$ use the same Taylor argument directly in $\mu$, including when $s$ is much smaller. For a successful predictor the overall risk change on this mixture is bounded below by

$$
\frac{p L\mu^2}{2}(\kappa^2-\|w\|^2)+O(\mu^3).
$$

The cap implies $\|w\|\ge\kappa-O(\mu)$. Projection onto the convex hull gives $w^\top u\ge\|w\|^2$ throughout that hull. Use $v=w/\|w\|$. This proves necessity for all predictors and, by conditioning on any training randomization, for each fitted rule.

**Sufficiency up to the boundary.** Given any direction $v$ and fixed $\delta>0$ with $\kappa+\delta<1$, the entire cap $v^\top u\ge\kappa+\delta$ can be covered by one prediction rule for all sufficiently small $\mu$. Use only $v^\top X$ and $B$. Design the weighted median for separation $\mu(\kappa+\delta)$ with the Section 1 choice $\kappa/(\kappa+\delta)<r<1$. It satisfies both inequalities at the boundary by the expansion. Increasing $v^\top u$ shifts only the high projected distribution up. The predictor is increasing and bounded by the high-class median. The conditional high loss therefore decreases while common loss stays fixed.

## 3. From correspondence to a probability of success

Extend the [labeled training model](wave-theory-proof.md) to $D$ independent noise coordinates with the same unknown signal direction $u$ replacing the scalar sign. Conditional on known flags and matching, summing the generalized least-squares scores coordinate by coordinate gives the sufficient observation

$$
Z_{\rm train}=m\sqrt W\,u+G,\qquad G\sim N(0,I_D),\qquad W=\sum_e H_e w_e.
$$

When $W=0$ one can simulate pure independent noise. The desired direction is the center of a cap that covers the truth. For $W$ random assume its distribution is independent of $u$, as in the model. Write

$$
A_D(c)=P\left\{
\frac{m\sqrt W+G_1}{\sqrt{(m\sqrt W+G_1)^2+\sum_{i=2}^D G_i^2}}\ge c
\right\}.
$$

**Minimax success.** For every fixed $\delta\in(0,\min(\kappa,1-\kappa))$ and all sufficiently small $\mu$, the best worst-case probability of satisfying both requirements is between $A_D(\kappa+\delta)$ and $A_D(\kappa-\delta)$. For fixed $D,m$ and law of $W$ this converges to $A_D(\kappa)$.

* For an upper bound average the success probability over a uniform prior on $u$. Conditional on the training data, posterior density on the sphere is proportional to $\exp(m\sqrt W\,u^\top Z_{\rm train})$. It is largest along $Z_{\rm train}$. Among caps with a fixed threshold the cap aligned to that direction has the largest mass. To see this, integrate the intersections with the density's superlevel sets. Those sets are concentric caps, and the aligned cap attains the smaller area at each level. The necessity argument bounds the posterior success probability of **any** rule by that mass at $\kappa-\delta$. Averaging gives the stated upper bound by rotation invariance.
* For the lower bound choose the normalized $Z_{\rm train}$ and apply the sufficient construction. Its success probability at every true $u$ is at least $A_D(\kappa+\delta)$. The noise has a density and $0<\kappa<1$, so there is no boundary atom even in dimension one. This proves convergence. The law of $W$ may also vary for the two bounds, but convergence at a moving boundary needs care.

**Many features.** Let $D\to\infty$, $\mu\to0$ and $m^2W/D\to b$ in probability. The random cosine converges to $\sqrt{b/(1+b)}$ for finite $b$ by concentration of the Gaussian squared norm. The optimal success probability tends to one if $b>\kappa^2/(1-\kappa^2)$ and zero if it is smaller. No conclusion follows from this comparison alone at equality. The [direction check](../results/wave/theory_cap.csv) integrates the independent chi radius and checks a noncentral t probability.

The consequence for independent high-event count $K$ with $\tau^2>0$ follows from $W\le K/\tau^2$. Even unlimited views cannot overcome a limiting ratio $m^2 K/(D\tau^2)$ strictly below that threshold. In the other direction, a design must actually attain enough $W$ for the sufficiency result. Many nearly redundant views can leave $W$ far below its upper bound.

## Scope and priority

[Reid and Williamson](https://www.jmlr.org/papers/v12/reid11a.html) connect risk, information and divergences in binary experiments. [Li et al.](https://proceedings.mlr.press/v54/li17a.html) give minimax results for Gaussian classification and clustering. [Aghbalou et al.](https://proceedings.mlr.press/v238/aghbalou24a.html) bound imbalanced classification errors in terms of rare-class sample size. The identities for Gaussian likelihoods, loss duality, normal direction estimation and cap probabilities are established tools. The narrow claim worth challenging is the reduction **for every forecast** from a protected fraction of high-MAE improvement to a necessary and sufficient cap on successful directions.

The high indicator in this model accounts for all variation predictable from the cues. The baseline is exactly Bayes for its original features. The new measurement adds conditional information. In the actual study the learned columns are functions of the same single-view inputs. These are important differences. The local calculation is neither a lower bound on a particular fitted tree's error nor evidence of novelty on its own.
