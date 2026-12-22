# Estimating a cost-sensitive median from weighted means

[Finite test plan](protocol-267.md) · [Implementation](../experiments/threshold_means.py) · [Checks](threshold-checks.md)

A squared-error regressor can be retrained with greater weight on magnitudes above a cutoff. Suppose we have several such regressors at different cutoffs, all using the **same** weight ratio. Can we decide how much more to care about large earthquakes *after* training?

**Proposed result.** At the population level the full curve determines the conditional law. Estimating the curve uniformly well is sufficient to make accurate ordinary absolute-error decisions. It can nevertheless leave a fixed gap in the best decision for weighted absolute error. Just one more regression, with the weight reversed at the high-magnitude cutoff, restores a linear bound on decision regret. The decoder uses two passes over the grid, needs no optimization solver and accepts forecasts that do not correspond to any common distribution.

This is a proposed mathematical result open to review. It concerns a restricted information source, the outputs of weighted squared-error regressors. A classifier can simply be trained for the cutoff event if that is an option. No general lower bound on the number of outputs for unconstrained distributional regression is implied.

## Targets

Work conditionally on information available at one station by a fixed deadline. Suppress that conditioning. Let $Y$ have bounded support, $\mu=EY$, $s(t)=P(Y\ge t)$, $C(t)=E[(Y-t)_+]$, and $H(t)=E|Y-t|=2C(t)+t-\mu$. Fix the training multiplier $k>1$ and write $r=k-1$. Define

$$
 M(t)=\frac{E[Y(1+r\,1_{Y\ge t})]}{1+r s(t)},\qquad
 N(T)=\frac{E[Y(1+r\,1_{Y<T})]}{k-r s(T)} .
$$

The first is a curve indexed by the cutoff. The second is needed only at the chosen high cutoff $T$. Both use inclusive high membership even at an atom. For any positive training weight $w$, the excess expected weighted **squared** loss of scalar $f$ over its optimum is $E[w]\,(f-E[wY]/E[w])^2$, by completing the square. Each report therefore has a simple regression target.

For any downstream premium $\lambda\ge0$, the objective for a magnitude estimate $a$ is

$$
 R_\lambda(a)=E|a-Y|+\lambda E[1_{Y\ge T}|a-Y|].
$$

The second term uses the high contribution, without dividing by prevalence. The minimum is a weighted median. A choice of $\lambda$ emphasizes one possible tradeoff. Even exact minimization does not by itself establish lower MAE on both groups relative to another forecast. Nor does the bound below transfer to conditional high MAE without a prevalence factor.

## A first inversion and a stability gap

Put $Z(t)=\mu-t+rC(t)$. It is continuous and strictly decreasing, with left derivative $Z'_-(t)=-(1+rs(t))$. Its unique zero $e$ solves the upper expectile equation at level $k/(1+k)$. The key identity is

$$
 Z(t)=(1+r s(t))(M(t)-t).
$$

Thus $M(t)=t-Z(t)/Z'_-(t)$ is one Newton update, using the specified endpoint convention. We fix one expectile level and observe the update for many starting values. This differs from observing the roots for many levels.

**Proposition 1.** Consider two distributions $P,Q$ supported on $[l,u]$. If their means and upper curves differ by at most $\epsilon$ in sup norm then

$$
 \|Z_P-Z_Q\|_\infty\le k\epsilon,\qquad
 \|C_P-C_Q\|_\infty\le (k+1)\epsilon/r .
$$

In particular, one exact upper curve including the mean identifies the law. Any ordinary median of $Q$ has ordinary absolute-loss regret under $P$ at most $4(k+1)\epsilon/r$.

**Proof.** Set $d_P=1+rs_P$, $D=Z_P-Z_Q$. At all differentiability points,

$$
 D=-D'(M_P-t)+d_Q(M_P-M_Q).
$$

Where $D>k\epsilon$, we have $D'<0$ almost everywhere to the left of $e_P$ and $D'>0$ almost everywhere to its right. At $e_P$ the identity defining $Z$ gives $|D|\le k\epsilon$. At the left and right endpoints the differences are $k(\mu_P-\mu_Q)$ and $\mu_P-\mu_Q$. Since $D$ is absolutely continuous, no connected component of the open violation set can exist on either side. Apply the same argument to $-D$. The result extends outside the support by the endpoint formulas. The stop-loss bound follows by subtraction. Its left derivative is $-s$, hence uniqueness. The formula for $H$ gives the median regret by comparing the two actions, with the constant mean difference cancelling. $\square$

**The information loss in reconstructing the law can be larger.** For $t\ne e_P$ the same identity gives $r|s_P-s_Q||M_P-t|\le2k\epsilon$. Also $|M_P-t|\ge |e_P-t|/k$. Integrating $\min(1,2k^2\epsilon/(r|e_P-t|))$ over the support bounds the one-dimensional Wasserstein distance $W_1$. For $b=2k^2\epsilon/r>0$ and $L=u-l>0$, this is at most $2b(1+\log_+(L/b))$, with $\log_+(x)=\max(0,\log x)$.

The logarithm is necessary in general. Fix $k=4$, $h=2^{-n}/8$. For $j=1,\ldots,n$ let $v_j=2^{-j}$. In each interval $[v_j,2v_j]$ put mass $h/v_j$ at its midpoint for $P$ and split it equally between endpoints for $Q$. In each law add mass $4\sum_j 1.5h=6nh$ at $-1$ and put the remainder at zero. These are probability laws, with the same mean, $e=0$, and identical reverse report at zero. Each spread costs $h/2$ in $W_1$, as is seen by integrating the absolute CDF difference on the disjoint interiors. Hence $W_1=nh/2$.

For $t>0$ the numerator of $M(t)$ is $-3E[Y1_{0<Y<t}]$, so $|M(t)|\le3t$. At any cutoff only one of the intervals can give different partial mass or partial first moment. The difference in $M$ on that interval is bounded by $3(h/v_j)(2v_j+6v_j)=24h$, by subtracting the ratios and using denominator at least one. At $t\le0$ the curves agree. For every small tolerance take $n$ with $24h$ just below that tolerance. The resulting loss in $W_1$ has order $\epsilon\log(1/\epsilon)$ even with the extra query at zero.

## Why one curve can fail at a high cutoff

Fix $k=4$, $T=0$, $\lambda=1$ and $0<d<1$. Use two laws with mass .60 at $-1$, .15 at $1$ and the remaining .25 at $-d$ or $+d$. The means differ by $.5d$. Enumerating the gaps between support points gives $\|M_--M_+\|_\infty=10d/11$. The weighted medians are $-1$ and $+d$. On $[-1,-d]$ the first regret rises at slope .05 and the second falls at slope .20.

For any action, average the two regrets with probabilities .8 and .2. The convex average is minimized throughout this interval and equals $.04(1+d)$. A common observation halfway between the two sets of reports is within $5d/11$ of either. Every decoder, even randomized, therefore has worst-case expected regret at least $.04(1+d)$. Uncertainty about the curve can go to zero while regret stays positive. Any fixed finite set of additional bounded continuous moment features also converges together. In contrast the difference of the reverse reports tends to $2.25(1/2.8-1/3.55)$ in absolute value.

The failure is caused by moving an atom through the decision cutoff near the fixed point of the update. It is not an inherent lower bound for a grid of fixed positive spacing as $\epsilon$ tends to zero. It rules out a uniform vanishing bound across grid refinements. If $Y\le T$ almost surely and the only high outcome is an atom at $T$, the inclusive definition still applies.

## Linear-time decoding with an extra report

Now take a finite grid $u_0<\cdots<u_J$ with the cutoff $T=u_c$, $1\le c\le J$. Assume $Y$ lies on the grid. Request the mean, the $J$ numbers $m_i=M(u_{i+1})$ and $N(T)$. Let every estimate differ from its population value by at most $\epsilon$. Clip reports to the support first. This cannot increase their error. No coherence or spacing condition is needed.

**Theorem 2.** The following algorithm returns an action with regret bounded simultaneously for every $\lambda\ge0$ by

$$
 R_\lambda(\widehat a)-\min_a R_\lambda(a)
 \le [4(1+\lambda)B+\lambda\{2(1+\lambda)A+(4+2\lambda)B\}]\epsilon,
\quad
 B=(2k+1)/r,\quad A=5k(k+1)/r^2 .
$$

The coefficient is independent of the size and spacing of the grid. The linear order in $\epsilon$ is optimal for a fixed bounded premium, up to constants. For example, for ordinary MAE two point masses at adjacent grid values $2\epsilon$ apart produce reports compatible with their common midpoint. Any action has worst expected regret at least $\epsilon$. For other fixed premiums choose the two point masses below the cutoff.

### Step 1. Two passes for the stop-loss transform

Initialize $p_0=k(\widehat\mu-u_0)$ and $q_J=u_J-\widehat\mu$. For each adjacent interval $[l,h]=[u_i,u_{i+1}]$ use the forward recurrence from left to right, then the backward recurrence from right to left.

$$
 p_{i+1}=
 \begin{cases}p_i(\widehat m_i-h)/(\widehat m_i-l)&\widehat m_i>h,\\0&\text{otherwise},\end{cases}
\qquad
 q_i=
 \begin{cases}q_{i+1}(l-\widehat m_i)/(h-\widehat m_i)&\widehat m_i<l,\\0&\text{otherwise}.\end{cases}
$$

Set $\widehat Z_i=p_i-q_i$ and $\widehat C_i=(\widehat Z_i-\widehat \mu+u_i)/r$. Clip the latter between $(\widehat\mu-u_i)_+$ and $u_J-u_i$.

To prove stability, note that for $d_i=1+rP(Y\ge h)$ the two true endpoints are $Z_i=d_i(m_i-l)$ and $Z_{i+1}=d_i(m_i-h)$. This holds because no mass is strictly inside the interval. If the forward coefficient $\beta$ is positive, then

$$
 |Z_{i+1}-\beta Z_i|=d_i(1-\beta)|m_i-\widehat m_i|.
$$

Taking positive parts does not increase the difference. If the coefficient is zero the true positive part at the right is at most $k\epsilon$. Induction gives $|p_i-(Z_i)_+|\le k\epsilon$. By the same argument on negative parts $|q_i-(-Z_i)_+|\le k\epsilon$. Hence the error of $\widehat Z$ is at most $2k\epsilon$ and the error of $\widehat C$ at most $B\epsilon$. The moving lower clipping bound differs from its true counterpart by at most $\epsilon$. The sweep never divides by a number at a crossing.

### Step 2. Recover only as much probability as the decision needs

Write $V_+=M(T)-T$, $V_-=N(T)-T$, $s=s(T)$, $d_+(s)=1+rs$, $d_-(s)=k-rs$. We have

$$
 d_+(s)V_+=Z(T),\quad d_-(s)V_-=(k+1)(\mu-T)-Z(T),\quad
 d_+(s)V_+-d_-(s)V_-=rH(T).
$$

Use the equation with the larger $|\widehat V|$. Insert the estimated $Z$ and mean, solve for $s$, and clip to $[0,1]$. If both estimated offsets vanish use $1/2$.

At the true $s$ the estimated equations have absolute residual at most $(4k+1)\epsilon$ by the first step and $d_\pm\le k$. Thus $r\max|\widehat V|\,|\widehat s-s|\le(4k+1)\epsilon$. Since $d_++d_-=k+1$, the third identity yields

$$
 H(T)|\widehat s-s|\le A\epsilon .
$$

This **scaled** probability bound is essential. If $Y=T$ almost surely, every weighted mean equals $T$. An unstable probability estimate at that point need not matter for choosing the magnitude.

### Step 3. Choose an action

For every grid action, form

$$
 \widehat J_\lambda(a)=a+2\widehat C(a)+
 \lambda[2\widehat C(\max(a,T))+|a-T|\widehat s].
$$

Choose its lowest minimizing action. The exact $J$ equals $R_\lambda+\mu+\lambda C(T)$, by evaluating the high term on each side of $T$. A true optimum $a^*$ exists on the grid. By comparing its risk with $R_\lambda(T)$ and using the triangle inequality, $|a^*-T|\le 2(1+\lambda)H(T)$. Also $\widehat J_\lambda(\widehat a)\le\widehat J_\lambda(T)$. Drop the nonnegative estimated high terms on the left and apply the stop-loss error bound to obtain

$$
 |\widehat a-T|\le2(1+\lambda)H(T)+(4+2\lambda)B\epsilon .
$$

When comparing the two actions the stop-loss errors cost at most $4(1+\lambda)B\epsilon$. The survival error is multiplied by $\lambda$ times the **difference** between their two distances to $T$ in absolute value, bounded by the larger distance. Step 2 and $|\widehat s-s|\le1$ finish the proof. $\square$

## Scope of the reduction

* **Continuous outcomes.** Quantize without moving a label across $T$. If the displacement is at most $h$, training the queries on those quantized labels and deploying the resulting decision costs at most an additional $2(1+\lambda)h$ in true regret. This follows by comparing the two risks at each action. If the original unrounded labels are used with the same membership weights, also allow up to $h$ additional error in each mean.
* **Learning.** Summing the weighted squared losses over the $J+2$ reports gives conditional excess at least $\epsilon(x)^2$ where $\epsilon(x)$ is the largest scalar error at input $x$. Taking expectations and applying Cauchy–Schwarz gives the same bound on expected regret with $\epsilon$ replaced by the square root of total expected excess. For a score **averaged** over reports the coefficient includes $\sqrt{J+2}$. This is a population calculation with excess measured from the unrestricted optimum. It does not bound finite training error. Restricting reports to come from one predicted law gives a strictly proper score on the grid, since its targets identify the law. Incoherent reports may give negative estimates of some losses, so the decoder is only a decision rule.
* **Comparators.** Ordinary regression, an explicit cutoff classifier, weighted quantile regression and a complete distribution trained by a logarithmic or ranked probability score are important alternatives. A threshold score can help or hurt when rare events give noisy labels. The one-extra-report result is specific to the stated training family.

## Related work and proposed distinction

* [Frongillo and Kash, COLT 2015](https://proceedings.mlr.press/v40/Frongillo15.html) characterize elicitation of vectors of ratios of linear functionals. [Allen](https://arxiv.org/abs/2305.07312) reviews weighted scores for emphasizing parts of an outcome distribution. There is no novelty claim about eliciting a weighted mean or combining scores.
* [Daouia, Stupfler and Usseglio-Carleve, 2024](https://www.tse-fr.eu/publications/journal-article/expectile-computation-cookbook) analyze expectile computation including Newton updates. [Berger and Hill, 2006](https://www.math.ualberta.ca/~aberger/papers/newton_maps_anziam.pdf) study a broader inverse problem involving smooth Newton maps. [Carraro, El Karoui and Obłój, 2012](https://people.maths.ox.ac.uk/obloj/AOP614.pdf) discuss the related upper-tail barycenter function. Here the below-cutoff mass always retains positive weight, the update has an interior fixed point, and atoms are allowed.
* [Rowland et al., ICML 2019](https://proceedings.mlr.press/v97/rowland19a.html) reconstruct distributions from collections of statistics in distributional reinforcement learning. [Jullien et al.](https://arxiv.org/abs/2305.16877) study joint estimation with expectiles and quantiles. Reconstructing a distribution from regressions is established practice.

The narrower proposal is the stability separation for the *fixed multiplier*, the matching logarithmic transport example, and the two-pass decoder with a single additional cutoff regression for a uniform decision bound. A targeted search for these combinations has yet to identify the same theorem. That is preliminary evidence, not a priority determination. A direct classification or distributional baseline could still be preferable for earthquakes.
