# Which training signal wins when the target histogram cannot change?

[Question](wave-margins-plan.md) · [Four-input construction](wave-order.md) · [Numerical certificate](../experiments/wave_margins.py) · [Checks](../tests/test_wave_margins.py)

**Fix the whole response distribution.** Fix a uniform one-dimensional test input as well. Even with a smooth positive joint density, the implication “if the second signal admits a 5% high-MAE reduction with no overall harm, the first can do so too” across all such symmetric tasks still recovers the binary Blackwell order. Only the dependence of the response on the input needs to change.

This is a comparison of *training information*, averaged over training draws. It does not rank fixed algorithms. The dependence between the response and the prediction input may vary arbitrarily within the stated class. There is no bound on density derivatives across tasks.

## Statement

Use the [symmetric binary setup and notation](wave-order.md), including conditional independence of the training observation and the new record given the sign. Fix $0<p\le1/4$, $0<c\le1/2$ and any smooth strictly positive probability density $g$ on the closed unit interval assigning probability $p$ to its upper half. Let $G$ be its CDF and $Q=G^{-1}$. Write

$$
d=E_g[Y\mid Y\ge1/2]-E_g[Y\mid Y<1/2]>0.
$$

Allow only tasks with smooth strictly positive joint densities on the unit square, $X$ uniform, $Y$ of density $g$ under both signs and the sign exchange $X\mapsto1-X$. When $g$ is a polynomial one may even restrict to polynomial joint densities of unrestricted degree. For a task $\tau$ let $V_{\mathcal E}(\tau)$ denote the smallest possible maximum excess over the two requirements, in the worse of the two populations, using experiment $\mathcal E$. Explicitly this is

$$
\inf_f \max_{\theta=\pm1}
\max\{R_\theta(f)-R_0,\ T_\theta(f)-(1-c)T_0\}.
$$

Each benchmark is the conditional median of $Y$ given $X$ under the equal sign mixture, recomputed on the same task. It is almost surely unique. By symmetry and [equation (1)](wave-order.md), this value equals the analogous fair-average optimum and is attained. Define two directional gaps

$$
\delta=\max_{0\le t\le1}[C_{\mathcal F}(t)-C_{\mathcal E}(t)],\qquad
\Gamma=\sup_{\tau: V_{\mathcal F}(\tau)\le0} [V_{\mathcal E}(\tau)]_+,
$$

where an empty supremum in the nonnegative range is zero. Recall $C(t)=E[(W-t)_+]$ for the posterior sign mean $W$ under a fair prior. The maximum defining $\delta$ exists by continuity and is nonnegative by $t=1$.

**Theorem.** For the fixed marginals above,

$$
\frac{dpc}{2}\,\delta\ \le\ \Gamma\ \le\ \delta . \tag{1}
$$

Thus $\Gamma=0$ is equivalent to $\mathcal E$ being at least as informative as $\mathcal F$ in the classical Blackwell order. In particular, a crossing of the two posterior curves allows two tasks with opposite decisions and the very same input and target marginals. The upper and lower constants can be far apart for rare targets.

**Upper bound.** In [equation (2) of the four-input proof](wave-order.md), the total weight applied to $C(t)$ for any scalarization is $\int |v|\,d\nu\,dz\le1$. Indeed each of the two signed densities defining $v$ has integrated absolute value at most $E_\theta b_u(Y)=1$ at any cut. Thresholds exceeding one contribute zero. With all other task quantities fixed, the increase of optimized scalarized excess on replacing $\mathcal F$ by $\mathcal E$ is at most $\delta$. Taking the maximum over scalarizations preserves this inequality. This proves the upper bound, even without smoothness or fixed marginals.

## Lower bound in two steps

### 1. A calibrated quantile for every input

Assume $\delta>0$ and take a maximizing $t$. In the [binary construction](wave-order.md) use $\eta=\delta/2$, $\alpha=c/2$ and denote the four observable categories by $J$. Write $s=p\alpha\eta=pc\delta/4$. Using $\mathcal F$ gives a policy with both excesses at most $-s$, since the high surplus is $s/p$. Using $\mathcal E$ leaves at least one fair-average excess at least $2s$ for every policy. Indeed for $x\ge a$ the overall excess is at least $2s$, and for $x\le a$ the high excess is at least $s/p\ge2s$.

Draw $X$ uniformly. Split the first half of its interval into three consecutive cells of lengths $N/2,M/2,L/2$, encoding the near tie, positive challenge and remaining input. Reflect the cells into the second half, switching the challenge sign. Keep the within-cell rank $U$ oriented from left to right in the first half and from right to left in the second. The rank is uniform given every category and is unchanged by reflection. Draw the flag $H$ from the binary law given $J$ and the population sign, independently of $U$. Define

$$
l(u)=Q((1-p)u),\qquad h(u)=Q(1-p+pu),\qquad Y=l(U)+(h(U)-l(U))H .
$$

Then $G(Y)$ is exactly uniform under each sign, since its two adjacent intervals have probabilities $1-p$ and $p$. The new flag agrees with $H$ almost surely. The pooled conditional median is $m(X)=l(U)$ because the pooled high probabilities $q_j$ are all strictly below $1/2$. The two endpoints have mean separation $E[h(U)-l(U)]=d$.

Clip any prediction to the interval $[l(U),h(U)]$. This cannot increase either loss. The absolute error now has the form $(h(U)-l(U))|H-a|$ for a fractional action $a\in[0,1]$. Given $D,J$ average that action over the remaining input randomness with weight $(h(U)-l(U))/d$. Those random variables have the same conditional law for either sign and flag. Since binary absolute error is affine on this interval of actions, the original clipped losses equal **$d$ times the binary losses**, including after conditioning on a high flag. The same is true of the benchmark. Conversely a binary action can be used at every rank. Therefore the two excesses of the successful rule are at most $-ds$ and every rule using $\mathcal E$ has at least one fair-average excess at least $2ds$.

This intermediate joint law is concentrated on curves. A general weak approximation need not preserve a decision problem, so the next step also controls what can be inferred from the smoothed input.

### 2. Smooth the ranks without adding information

Use the [Bernstein copula construction of Sancetta and Satchell](https://doi.org/10.1017/S026646660420305X). Start from $(X,V)=(X,G(Y))$. For an integer $n\ge2$, given a coordinate $v\in[0,1)$ choose $k=\lfloor nv\rfloor$ and replace it by a draw from $\mathrm{Beta}(k+1,n-k)$. Do this independently for both coordinates. With probability $1/n$ instead replace the pair by two independent uniforms. Denote the result by $(X_n,V_n)$, with $Y_n=Q(V_n)$.

* Each uniform marginal stays uniform. Its cell weight is $1/n$ and its replacement density is $n\binom{n-1}{k}u^k(1-u)^{n-1-k}$. Summing gives one. Reflection exchanges $k$ with $n-1-k$ outside a null set.
* Both sign laws have positive polynomial densities on the rank square. Substitution of $G(y)$ and multiplication by $g(y)$ preserve smoothness and positivity, and preserve polynomial form if $g$ is polynomial. The lower median is now unique at each input.
* The randomization that produces $X_n$ given $X$ uses no private signal, sign or response. Any rule using $(D,X_n)$ can be simulated using $(D,X)$ in the initial task. The simulated prediction has exactly the same joint law with the *old* response as under this coupling. This prevents an arbitrary learner from using highly varying functions of the smoothed input to escape the old bound.

Both ranks converge to their original values in probability. In particular $Y_n\to Y$ in mean and the probability of a flag change goes to zero. Thus both losses of any coupled action move by a vanishing amount uniformly over rules. For the high loss use its numerator before division by the fixed $p$, bounding a changed indicator by one. The explicit policy using $\mathcal F$ can be evaluated at $X_n$ in place of $X$ since at fixed $D$ it is continuous inside each of six cells.

**The benchmark also changes.** Write $m_n$ for the new mixture median and $\kappa=\min_j(1-2q_j)>0$. In the original task, conditional expected absolute error of any action exceeds that at $m(X)$ by at least $\kappa$ times the distance to $m(X)$. This follows from the reverse triangle inequality on the less probable high endpoint. It continues to hold after conditioning on $X_n$ given $X$, since the input randomization is independent of the old label given $X$. Hence, in the fair mixture,

$$
\begin{aligned}
\kappa E|m_n(X_n)-m(X)|
&\le E|Y-m_n(X_n)|-E|Y-m(X)|\\
&\le 2E|Y_n-Y|+E|m(X_n)-m(X)|.
\end{aligned}
$$

The second step uses optimality of $m_n$ against $Y_n$ compared with $m$ evaluated at $X_n$. The right side tends to zero by boundedness and piecewise continuity. This controls the new reference in both risks. Its risks coincide at the two signs by symmetry.

We therefore have $V_{\mathcal F}\le-ds+o(1)$ and $V_{\mathcal E}\ge2ds-o(1)$ on the smooth tasks. For all sufficiently large $n$ the first signal in these inequalities succeeds and the second fails. Taking the supremum proves (1). No optimal task or finite common degree is required.

## Closest comparisons of information

The directional gap $\delta$ is a classical testing quantity. At prior $\pi=(1-t)/2$ on the positive sign, the optimal binary error is
$
E\min\{\pi(1+W),(1-\pi)(1-W)\}=\pi-C(t)
$
with the expectation taken under the equal mixture. Symmetry covers the other priors. Thus $\delta$ is the largest directed difference in optimal sign error over priors. The $\beta$ curve in [Yu and Polyanskiy, Definition 17 and Proposition 18](https://people.lids.mit.edu/yp/homepage/data/2022_bpuniq.pdf#page=9) equals $t+2C(t)$ on this interval. [Torgersen, Theorem 15 and Corollary 16](https://link.springer.com/content/pdf/10.1007/BF00534598.pdf#page=14) already reduce deficiency of binary experiments to tests. Our use of error specifies the normalization.

There are other ways to reduce a family of losses to a fixed objective. [Buscemi, Corollary 3](https://arxiv.org/pdf/1511.08893#page=9) uses conditional min-entropy, equivalently optimal guessing, with varying auxiliary variables, probabilities and encodings. [Brooks, Frankel and Kamenica](https://doi.org/10.1257/aer.20230430) compare the value of signals allowing arbitrarily correlated supplementary information. In this note the test record is independent of the training experiment conditional on the sign.

The part of (1) worth comparing with further work is the **lower bound with fixed margins and a fixed pass threshold**. Both the probability of a high outcome and the relative improvement are prescribed, the overall allowance is zero, and even the response density can be given in advance. The benchmark remains task dependent. Precedent for Blackwell comparison, posterior curves, binary deficiency and using a single type of loss rules out a broad novelty claim.

## Explicit bounds for the two crossing examples

For $p=1/100$ one can use the same decreasing polynomial density in both tasks,

$$
g(y)=\tfrac1{225}+\tfrac{224}{225}\cdot7(1-y)^6.
$$

Integration gives $d=191/396$ and $Q$ is Lipschitz with constant $K=225$. The following bounds also work with any $K\ge1/\min g$.

Let $\ell=\min(N,M,L)/2$ and use $n=z^4$, $w=1/z$, for an integer $z\ge2$. A beta replacement has mean within $1/(n+1)$ of its input and variance at most $1/[4(n+2)]$. Its mean squared displacement is at most $1/n$. Including the independent redraw gives at most $2/n$ per coordinate. Thus the probability of a displacement larger than $w$ is at most $2w^2$. Use

$$
A=2Kw^2,\qquad B=Kw/\ell+10w+2w^2,\qquad F=2w+2w^2.
$$

Here $E|Y_n-Y|\le A$ by the second moment. The probability of a changed flag is at most $F$, counting a boundary strip in the uniform response rank. For either $m$ or the successful explicit policy, evaluation at $X_n$ instead of $X$ changes the prediction by at most $B$ in mean. Within one cell its Lipschitz constant is at most $K/\ell$, and five internal boundaries have combined neighborhood length at most $10w$. These bounds apply at either sign. For the reference, the previous display adds at most $(2A+B)/\kappa$ in mean absolute movement. One common bound on the error in either excess used for the two transfer inequalities is therefore

$$
\epsilon_z=\frac{2(A+F)+B+(2A+B)/\kappa}{p}.
$$

The high numerator includes the flag change. For the overall calculation using the same expression only enlarges the bound. The [rational calculation](../experiments/wave_margins.py) chooses a power of ten for $z$ with $2\epsilon_z<ds$. Here are conservative decimal bounds with $c=1/20$.

| Successful signal | $\delta$ | $n$ | Both excesses below | At least one opposing excess above |
|---|---:|---:|---:|---:|
| Noisy sign | 0.15 | $10^{60}$ | $-6.55\cdot10^{-6}$ | $15.59\cdot10^{-6}$ |
| Occasional reveal | 0.05 | $10^{64}$ | $-2.25\cdot10^{-6}$ | $5.26\cdot10^{-6}$ |

These astronomical cell counts are sufficient bounds for existence. They are neither required sample sizes nor a recommendation for regression. The [tests](../tests/test_wave_margins.py) integrate small kernels exactly, check marginals and reflection, and verify the numerical margins with integer ratios. No large polynomial is constructed.

~~~sh
python -B -W error -m experiments.wave_margins
python -B -W error -m unittest discover -s tests -p 'test_wave_margins.py'
~~~

**Scope.** The theorem allows task-dependent associations even when marginal distributions are immutable. The construction can concentrate the conditional law very sharply. It leaves open what happens with a uniform bound on derivatives or a realistic observation model. A waveform network can fail to extract a useful signal even when access to the complete training experiment has value. Neither this theorem nor the [specific hidden matching bound](wave-uniform.md) certifies a trained network or a tree on earthquakes.
