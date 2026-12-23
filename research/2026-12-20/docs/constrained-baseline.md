# When does the baseline make a gain easier to certify?

[Population setup](constrained-regret.md) · [Unrestricted certificates](constrained-gain.md) · [Mass near the cutoff](constrained-margin.md)

The earlier example where the attainable gain changes from zero to one has a distinctive feature. The outcome is almost surely close to the threshold, yet the reference sometimes predicts a value one full unit away. Is this necessary? Here we quantify exactly how a restriction on the **observable reference** changes the answer. This note concerns the population decision problem only. Neither empirical candidate nor any comparison on the measured datasets changes.

## Information and result

Translate the cutoff to zero. Keep the finite design, bounded interval $[-1,1]$, forecast $Q$, source discrepancy bound $\delta$ and covariate likelihood ratio bound $M$ from the [main result](constrained-regret.md). Use CRPS plus the weighted distance response, $D_d$, and put $z=M\delta>0$. Let $m(x)=E_{Q_x}|Y|$. Let $\omega:[0,1]\to[0,1]$ be nondecreasing, with $\omega(t)\ge t$ and $\omega(t)/t$ nonincreasing for $t>0$. Allow the unrestricted case $\omega=1$. Restrict the reference to

$$
                    |b(x)|\le\omega(m(x)).
$$

Both arguments in this inequality are known, even without deployment labels. A mean under $Q$ obeys the identity envelope, and a median under $Q$ obeys $\min(1,2t)$. There is an important caveat about the median below.

Allow a known prevalence interval $[p,(1+\kappa)p]$ where $0<p$, $0\le\kappa\le1$ and $(1+\kappa)p\le1/8$. A point interval gives known prevalence. Keep the assumption $g_P\ge g$ with $0<g\le1/16$.

**Proposed theorem.** The minimax regret of an action preserving ordinary MAE remains of order

$$
 \min\{1,\ z^{1/4}/p+\sqrt z/g\}.
$$

The minimax missed gain of a valid numerical certificate and the minimax absolute error in estimating $G_P$ are both of order

$$
 \min\left\{1,\ \frac{z^{1/4}}p+\frac{\sqrt z}g+
         \omega\left(\min\left\{1,\frac{\sqrt z}p\right\}\right)+\kappa\right\}.
$$

Constants are universal. No margin condition on the true outcome is imposed. The population construction attaining the upper bounds does not need $g$ or $\omega$. To certify the *sign* alone, even the prevalence interval can be omitted. Estimating a conditional gain in units of MAE generally does require prevalence information.

For known prevalence, $\omega(t)=t^\beta$ with $0<\beta\le1$ and fixed positive $p,g$, the exponent for certifying the gain is $\min(1/4,\beta/2)$. At $\beta=1/2$ the rate matches the one for selecting an action. At $\omega=1$ the order-one obstruction returns. If $b$ is itself a conditional median under $Q$, then $g_P\le2\sqrt{2z}$. The ordinary-room term is already of constant order there. The envelope condition alone never ensures a nontrivial gain.

## An explicit bound on the improvement of a given action

Use the unnormalized improvement $N_P(a)=\pi[H_P(b)-H_P(a)]$. Write $v_+=\max(v,0)$, $d(x)=|b(x)|-|a(x)|$, $q(x)=Q_x(Y\ge0)$ and

$$
 r(x)=\begin{cases}q(x)&d(x)\ge0,\\1-q(x)&d(x)<0.\end{cases}
$$

All expectations below use the known deployment input law $\nu$. For any fixed action, compute

$$
 U=2\sqrt{z E|a_+-b_+|},\qquad
 B=\min_{c\ge0}\{11c\sqrt z+E[r(|d|-cm)_+]\},\qquad
 L_0=N_Q(a)-U-B .
$$

The forecast contribution $N_Q(a)$ is $E_{\nu Q}[1_{Y\ge0}(|Y-b|-|Y-a|)]$, which is defined even if the forecast assigns zero mass to high outcomes. The scalar objective for $B$ is convex and piecewise linear. Its only possible positive breakpoints are $|d|/m$ for $m>0$. A sorted cumulative sum suffices. In particular, a switch between two reports equally far from zero has no discontinuity penalty, even if they have opposite signs.

**Claim.** $N_P(a)\ge L_0$. To see this, subtract $d\,1_{Y\ge0}$ from the integrand of $N_P$. The resulting continuous function has derivative of magnitude two exactly between $a_+$ and $b_+$ and zero elsewhere, up to measure-zero endpoints. Integration against the CDF difference and Cauchy–Schwarz over $x,y$ bound the contribution error by $U$. For the jump, put $s(x)=P_x(Y\ge0)$. The [distance inequality](constrained-regret.md) gives $E[m|s-q|]\le11\sqrt z$. Split $d$ at absolute value $cm$. The retained part contributes error at most $11c\sqrt z$. The part in excess can reduce the forecast gain by at most $r(|d|-cm)_+$ since $s$ lies in $[0,1]$. Minimize the resulting bound.

For the rate, let $d_c$ be $d$ clipped to $[-cm,cm]$. The identity $qd-r(|d|-cm)_+=q d_c-(-d-cm)_+$ yields, for every $c\ge0$,

$$
 0\le N_P(a)-L_0\le 2U+22c\sqrt z+
 E[s(d-cm)_++(1-s)(-d-cm)_+] .
$$

The last two terms keep the direction of the requested improvement. Paying for *both* sides as though their mass were one would lose the prevalence factor in the envelope term.

## Uniform upper bound

Use the earlier ordinary constraint $A_Q(a)\le A_Q(b)-2e$, where $e=\sqrt{2z}$. Restrict $|a|\le2\tau$ on inputs with $m\le\tau=z^{1/4}$ and use all actions elsewhere. Minimize the forecast high contribution. If infeasible, return the reference with zero certified gain. In the nontrivial regime $4e\le g$ the proof of the [action result](constrained-regret.md) shows feasibility and regret of order at most $\tau/p+\sqrt z/g$. The witness for that proof is purely analytical.

On a feasible solution, issue the action with lower bound $L=L_0/[(1+\kappa)p]$ if $L_0>0$. Otherwise issue the reference with zero. The ordinary constraint holds for every compatible truth by the $e$ bound, and $N_P(a)\ge L_0$ proves the high improvement whenever one is claimed.

It suffices to work with $\tau<p$. Put $u=\sqrt z/p$ and $c=\max\{1/\tau,\omega(u)/u\}$. If $m\ge u$, $|b|\le cm$ by the ratio condition. On the remaining inputs $|b|\le\omega(u)$. Thus $E[s(d-cm)_+]\le\pi\omega(u)$. When $m>\tau$, $cm\ge1$. Otherwise $|a|\le2\tau$. Consequently $E[(1-s)(-d-cm)_+]\le2\tau$. Also $c\sqrt z\le\tau+p\omega(u)$. These inequalities concern a proof choice of $c$. The procedure optimizes the scalar bound and needs no envelope as input.

The normalized shortfall $G_P-L$ is at most the feasible action's high regret plus $(N_P(a)-L_0)/\pi+2\kappa$. This holds also when $L_0\le0$ by taking the zero certificate. It follows directly by adding and subtracting $N_P(a)/\pi$, using $N_P(a)\le2\pi$. This proves the upper rates, including estimation by the number $L$. In the remaining regimes use the bound of two. The action alone for the regret statement uses the forecast minimizer even if its positive gain cannot be certified.

## Sharpness

Use the [source dilution argument](constrained-regret.md) throughout. Each example costs at most $z$ in deployment discrepancy. For the first three lower bounds the true and forecast prevalences all equal $p$.

1. **Rare targets.** The four-input unrestricted distance example has reference zero at every input. It yields the $z^{1/4}/p$ term for action regret. One truth has gain zero and the other has gain twice the regret lower bound, giving the same order for estimation and certification.
2. **Ordinary room.** Use the [two-input gain example](constrained-gain.md) with $b=(-1/2,-1/2)$. The forecast has $m\ge5/8$ at both inputs. Hence even the identity envelope allows the example. Both truths have exactly the same conditional high loss for every action. A procedure feasible in the first world can improve this loss by at most zero in the second, while its oracle improves by $h/[8(2g+h)]$, where $h=\min(g/2,\sqrt{z/6})$. This yields the $\sqrt z/g$ term for all three criteria.
3. **The baseline envelope.** Put $d_0=\min(1/2,\sqrt z/(6p))$. Use three inputs A, B, D with probabilities $1/4,1/4,1/2$. At A and B put $1-4p$ at $-d_0$. Put the remaining $4p$ at zero for A and at $-d_0^2$ for B, reversing A and B in the other truth. The forecast divides that remaining mass equally between the two points on both inputs. D always gives $-1$.

   At each affected input $m\ge d_0/2$. Set $b=(-\omega(d_0/2),0,0)$. Reporting $(0,0,-1)$ achieves zero high loss in both truths. The ordinary saving at D covers the possible cost at A, and $g_P\ge1/2$. The gains are zero and $\omega(d_0/2)$, the latter at least $\omega(\min(1,\sqrt z/p))/12$ by the ratio condition. The CRPS divergence at either input is $4p^2d_0^2$. The weighted distance contribution is at most $4p^2(d_0^2+3d_0)^2$ since $r_Q$ in the [main notation](constrained-regret.md) is at most $d_0$. The deployment average is at most $34p^2d_0^2\le z$. The two truths have a common optimal action.
4. **Uncertain prevalence.** Use input masses $p,\kappa p,1-(1+\kappa)p$. The outer labels are always $1$ and $-1$. The middle input gives $-\eta$ in the first truth and zero in the second. Use the first as forecast, with $\eta=\min(1/2,z/2)$. Its discrepancy in the other truth is at most $\kappa p(\eta+\eta^2)\le z$. The baseline is zero. The common report $(1,0,-1)$ gives zero high loss and saves at least $1-\kappa p$ in ordinary loss. The two gains are $1$ and $1/(1+\kappa)$. Their difference is at least $\kappa/2$. This pair obstructs numerical certification and estimation, though the same positive unnormalized gain $p$ is attainable in both.

A valid certificate cannot exceed the smaller gain in either indistinguishable pair. An estimator incurs at least half the gain separation in one world. Taking the largest of the four independent lower bounds establishes the sum up to constants. The last two examples deliberately allow a common optimal action. They separate knowing what to issue from knowing how much it helps.

## Numerical checks

[Source](../experiments/constrained_baseline.py) · [All 135 cases](../results/constrained/baseline.csv) · [Tests](../tests/test_constrained_baseline.py)

The checks use the same 15 pairs of prevalence and discrepancy as the earlier calculations. There are 75 envelope cases using five exponents, 30 prevalence intervals and 15 cases each for rarity and ordinary improvement room. The largest difference between the analytic and independently optimized gain separation was below $9\times10^{-16}$. Both populations satisfied the issued lower bound in every case. Only interval examples permitted a positive guarantee, obtained in 27 of 30 cases. The examples share designs and do not represent trials on observed datasets.

For the jump penalty an independent calculation maximizes $\sum_i |d_i|v_i$ with $0\le v_i\le\nu_i r_i$ and $\sum_i m_i v_i\le 11\sqrt z$. The scalar minimization above is its linear-program dual. The primal fills a fractional knapsack in descending value per unit cost, including all positive-value zero-cost mass. It uses exact fractions after representing the floating-point budget and inputs. The largest absolute difference was below $3\times10^{-17}$ on these cases. This calculation checks the relaxation. The original decision programs still use floating-point arithmetic.

The first numerical primal used a general linear programming solver. It discarded very small positive coefficients, including an example whose correct optimum is .022 and for which it returned .125. A rescaling still failed with many small coefficients. The direct fractional calculation replaces that primal check. We also compute breakpoints in float64 and test a lower-precision input for which early rounding leaves a spurious positive value. The time-split and earthquake scores do not use the numerical theorem solver.

~~~sh
python -m experiments.constrained_baseline
python -m unittest discover -s tests -p 'test_constrained_*.py' -q
~~~

## Scope

The supplied conditional score budget, bounded outcomes, reliable deployment design and shared conditional law are substantive assumptions. One cannot insert an average observed CRPS or a fitted neural training objective in place of excess score. This is a bound on population information. It is distinct from the empirical test of two fitting procedures, and it is not an early-warning guarantee.
