# When the same training records suffice only with their links

[Underlying experiment](wave-match.md) · [Proof extension plan](wave-mean-plan.md) · [Outward bounds](../results/wave/mean_check.csv) · [Executable calculation](../experiments/wave_mean.py) · [Tests](../tests/test_wave_mean.py)

**Result in a constructed model.** There is a training and deployment shift where a simple within-event fit meets both MAE requirements in expectation over training, using 32 rare events. Any learner given the same labels, records and deployment information, but with the rare-event matching hidden, fails at least one requirement for at least one of the two possible populations. Failure for the hidden-link learner also holds in the limit of many observations within each of two fixed, repeated high labels.

The earlier [sign argument](wave-match.md) concerned the probability that a fitted rule passes. A procedure could alternate large improvements and failures and still meet both requirements on average. This calculation rules out that possibility for an unrestricted learner in the specified experiment. The construction and 5% target are unchanged. The proof extension followed inspection of that example. These are synthetic results. Neither comparison establishes an effect on seismic forecasts.

## 1. Two population requirements

Here is the full setting. $H$ indicates a high event. Its test probability is $p=1/100$. Given $H=0$, $Y$ is uniform on $[-0.1,0]$. Given $H=1$, $Y$ is equally likely to be 1 or 1.1. At prediction both learners observe a fair sign $Z$ and amplitude

$$
A=aH+\theta bZ+\epsilon,\qquad a=5/2,\quad b=1/4.
$$

$Z$ and the standard Gaussian $\epsilon$ are independent and independent of the label. The unknown direction $\theta\in\{-1,1\}$ is fixed across training and prediction. The learner knows both possible laws and how they transfer. There is no deployment calibration sample or shared prediction history.

In training, each high event has two observations with independent fair contexts $Z_1,Z_2$ and
$A_1=a-\theta bZ_2+\epsilon_1$,
$A_2=a-\theta bZ_1+\epsilon_2$.
There are 16 independent events at each of the two high labels. For low events use the same fair context on the two sides and $A_i=bV+\epsilon_i$ for a shared independent fair $V$. All errors and different events are independent given the training labels. One learner sees the links. For the other, the opposite list is uniformly permuted within each high label, independently across the two labels. Low groups are disclosed and provide no sign information. There are no extra keys.

Let $R$ be overall MAE and $T$ be MAE conditional on $H=1$. Let $R_0,T_0$ be the risks of the exact amplitude-only conditional median [given here](wave-match.md). Both are sign-invariant. For each possible sign the goal is

$$
E_{\rm train} R\le R_0,\qquad E_{\rm train} T\le t=0.95T_0.
$$

The expectations include learner randomization. The benchmark ignores context. Everyone has the same prediction inputs. Success depends on transporting the relationship between observations.

**The paired estimator.** Estimate the sign from the sum of $(Z_1-Z_2)(A_1-A_2)$, breaking ties uniformly. With estimate $v$, take the posterior median under log odds $\log(1/99)+0.20+a(A-vbZ-a/2)$. This is a prescribed readout. Given $K$ discordant high pairs the error probability is $\Phi(-b\sqrt{2K})$, including $1/2$ for $K=0$. Average over $K\sim{\rm Binomial}(32,1/2)$. The [outward numerical bounds](../results/wave/mean_check.csv) yield

| Rule | Overall MAE | High MAE |
|---|---:|---:|
| Amplitude median | 0.03405021 to 0.03405024 | 0.83094959 to 0.83095086 |
| Paired, averaged over fits | below 0.03398183 | below 0.76986329 |

This is at least 7.35% lower high MAE, with overall MAE also lower, for both signs. The estimator also meets the original 5% and overall requirements for all sufficiently large balanced samples. As the sign error vanishes, the high-MAE reduction converges to approximately 7.14%. The wrong sign sometimes lowers high MAE further at the cost of overall MAE.

## 2. An inequality for every learner

Use the equal prior on the two possible signs and let $W=E[\theta\mid D]$ for the observed training data $D$ under this prior. Take $\lambda=p(e^{0.20}-1)$. At a posterior mean $w$ define

$$
J(w)=\inf_f E_{\theta\mid w}\!\left[R_\theta(f)+\lambda(T_\theta(f)-t)\right]-R_0,
\qquad g(w)=\frac{3w^2}{4-w^2}.
$$

The infimum is over every one-station prediction rule. Conditional on a training sample the sign posterior determines the predictive law, so the average excess weighted risk of every learner is at least $E[J(W)]$. Randomized actions cannot reduce the infimum. If both constraints hold under both signs this excess must be nonpositive.

The following bound is particular to the fixed distribution and losses.

$$
10^6J(w)\ \ge\ 59.8-305g(w),\qquad |w|\le1. \tag{1}
$$

**Risk calculation.** For the observed context, put $s=wZ$. Write $\phi$ for a standard normal density. Define the density and CDF of the low component by

$$
f_s(x)=\tfrac12\{(1+s)\phi(x-b)+(1-s)\phi(x+b)\},\qquad F_s(x)=\int_{-\infty}^x f_s(v)\,dv .
$$

The high component has density $f_s(x-a)$. Adding $\lambda T$ multiplies the high mass by $e^{0.20}$ before optimizing. Let $\rho=e^{0.20}/99$, $h(x)=\rho f_s(x-a)/f_s(x)$ and $h(k)=1$. The decision is a tilted conditional median. Its value is $(h(x)-1)/20$ below $k$ and 1 above it. The log derivative of $h$ lies in $[a-2b,a+2b]$ because a mixture log derivative is $-x$ plus a conditional shift in $[-b,b]$. Thus the crossing is unique.

Write $G=\int_{-\infty}^k h(x)f_s(x-a)\,dx$. For $x<k$ direct integration of the uniform body gives conditional loss $(1+h(x)^2)/40$. Its high counterpart is $1.10-h(x)/20$. Above the jump the two costs are 1.05 and 0.05. The identity $h^2 f_s=\rho h f_s(\,\cdot-a)$ gives the stratum risks

$$
C_s=1.05-1.025 F_s(k)+\rho G/40,\qquad
T_s=0.05+1.05 F_s(k-a)-G/20.
$$

Average $0.99C_s+0.01T_s+\lambda(T_s-t)-R_0$ over the two signs of $s$. The reference uses $s=0$, $\rho=1/99$ and no added term.

**From grid values to (1).** As an infimum of affine functions of $w$, $J$ is concave. Reversing the context proves it is even. On the 41 nonnegative points $j/40$ the checked lower bound on the minimum of $10^6J+305g$ is 60.11793. Between adjacent points $J$ is above its chord. Also $g''(w)=24(4+3w^2)/(4-w^2)^3\le56/9$. The loss below the chord for $305g$ is at most $305(56/9)/(8\cdot40^2)<0.149$. This proves (1). The numerical enclosures are justified below.

## 3. A channel comparison for the sign posterior

To control $E[g(W)]$, introduce a proof prior with sign mean $d=1/2$ while retaining $W$ as the statistic computed with equal priors. The new prior gives the observation law density factor $1+dW$ relative to the old one and the posterior mean becomes $(W+d)/(1+dW)$. Symmetry of the original $W$ implies

$$
\frac{E_d[\operatorname{Var}_d(\theta\mid D)]}{1-d^2}
=E_0\frac{1-W^2}{1+dW}
=E_0\frac{1-W^2}{1-d^2W^2}
=1-E_0g(W). \tag{2}
$$

The subscript 0 here denotes equal sign priors.

For a high training record write $u=a-A_i=bV+\epsilon'$ with $V=\theta Z_{\rm other}$. The latent matching and both context lists determine which inputs to use. Given the inputs the channel noises are independent. Conditional on $|u|$, its sign is a binary symmetric observation of $V$ with reliability $s=|\tanh(bu)|$. Its absolute value is independent of the input, matching and every other observation. The mean squared reliability satisfies

$$
q=E\tanh^2(bu)=E\tanh(b^2+b\epsilon')\le b^2=1/16.
$$

Indeed, for a fair input the conditional mean given $u$ is $\tanh(bu)$, yielding the second equality by symmetry. Subtract the expectation of the odd function $\tanh(b\epsilon')$ and use its unit Lipschitz bound. The magnitude law is the same for either input.

Condition on all remaining observations $S$, including the contexts. Let $m=E_d[V\mid S]$, $c=\operatorname{Cov}_d(\theta,V\mid S)$. At observed output sign $y$, the change in the posterior mean is $ysc/(1+ysm)$ on outputs of positive probability. By total variance, the expected posterior variance reduction is

$$
E_s\frac{c^2 s^2}{1-m^2 s^2}
\ \le\ \frac{c^2}{16(1-m^2)} .
$$

If $|m|=1$, the input is known and both reductions are zero. Otherwise the right side equals the reduction from revealing $V$ perfectly with probability $1/16$ and erasing it independently otherwise. Replacing one channel at a time therefore **lowers** the expected posterior variance. Each comparison conditions on the other channels, regardless of which ones have already been replaced. No independence of the latent input bits is assumed.

This use of erasures concerns squared posterior error. There is no such general inequality for all losses. For example the single Gaussian measurement distinguishes equiprobable bits with total variation $2\Phi(1/4)-1\approx0.197$, larger than the erasure value $1/16$. Equations (1) and (2) supply the separate link to the two MAE requirements.

The conditional variance identity appears in [Abbe and Boix, proof of Claim 6.2](https://arxiv.org/pdf/1806.03227#page=13). The erasure comparison has precedents in [Roozbehani and Polyanskiy, Lemma 2](https://arxiv.org/pdf/1911.12263#page=17) and [Polyanskiy and Wu, Propositions 15–16](https://arxiv.org/pdf/1508.06025#page=18).

## 4. A finite count with no revealed matching

Fix one of the two high labels. The table $T$ of true left and right context signs is a $2\times2$ contingency table with total 16. Its mass is $16!/(4^{16}\prod T_{ij}!)$. We see both margins. Assume provisionally that the direction is positive. Let $L_{ij}$ count left records with context $i$ that reveal a bit $j$ and $B_{ij}$ count right records with context $j$ that reveal a bit $i$. The erased counts follow from the margins. Because the matching is hidden uniformly, the likelihood is invariant under independent permutations of the two observed lists. Every ordering consistent with these counts has the same probability, so discarding ordering loses no information about the direction.

Put $k=\sum_{ij}(L_{ij}+B_{ij})$. When the direction is positive, the observed table probabilities are

$$
P_+(L,B,\mathrm{margins})=
\frac{15^{32-k}}{4^{16}16^{32}}
\sum_{T:\,\mathrm{margins}}
\frac{16!}{\prod_{ij}T_{ij}!}
\prod_{ij}{T_{ij}\choose L_{ij}}{T_{ij}\choose B_{ij}}.
$$

The two reveal masks are independent conditional on the underlying pairs. A pair revealed on both sides contributes to both counts. To get $P_-$ flip the columns of $L$ and rows of $B$ inside the expression. Keep the observed context margins fixed. Let $X=(P_+-P_-)/(P_++P_-)$ under the equal mixture of this block. This variable is symmetric, also after restricting to $k\le6$. Define

$$
M_j=E[(1-X^2)X^{2j}\mathbf 1_{\{k\le6\}}].
$$

[Enumeration](../experiments/wave_mean_counts.py) gives 463,963 count configurations with positive $P_+$ on this restriction, 377,375 with both masses positive. Configurations supported at only one sign contribute zero to both moments. The retained mass is about 0.99687314. The interval calculations yield $0.88641266<M_0<0.88641267$ and $0.06362070<M_1<0.06362071$.

**Two blocks.** Under independent draws $X,Y'$ from the two separate block mixtures, define $u=XY'+d(X+Y')$. The density factor for combining blocks with the same latent direction and prior mean $d$ is $1+u$. Multiplying the two sign likelihoods and averaging the posterior variance gives the normalized expected value

$$
E\left[\frac{(1-X^2)(1-Y'^2)}{1+u}\right].
$$

Set the integrand to zero on zero combined mass. Restrict to $k\le6$ in each block, discarding only nonnegative terms. For $1+u>0$ use $1/(1+u)\ge1-u+u^2-u^3$, whose remainder is $u^4/(1+u)$. At zero denominator the numerator is zero. Symmetry removes each term with an odd power of either block. The quadratic contributes $M_1^2+2d^2M_0M_1$ and the cubic subtracts $6d^2M_1^2$. At $d=1/2$ the bound is

$$
M_0^2+\tfrac12 M_0M_1-\tfrac12 M_1^2>0.81190070.
$$

By the channel comparison this is also a lower bound for (2) with the original Gaussian observations. Consequently

$$
E_0 J(W) \ \ge\ [59.8-305(1-0.81190070)]10^{-6}
\ >\ 2.4297\cdot10^{-6}.
$$

This contradicts simultaneous expected success at both signs. For example, if a hidden-link learner protects expected overall MAE at both signs, its mean high MAE at one sign must exceed $t$ by at least $2.4297\cdot10^{-6}/\lambda>0.00109$. Its worst-sign high reduction is below 4.87%. This small certified lower bound establishes a separation with identical records and labels. The exact optimal gap remains unknown.

## 5. Increasing the two block sizes

Use the [limiting likelihood calculation](wave-match.md) based on [Bai and Hsing](https://doi.org/10.1007/s00440-004-0384-5). As both label blocks grow, it gives four independent sign-sensitive Gaussian pairs with correlations $\theta r$ for $r=\sqrt q\le1/4$. The other two channels have identical laws under both directions. The same approximation applies to (2). With likelihoods $x,y$ relative to the independent-row reference, its normalized variance is the integral of $xy/(\pi x+(1-\pi)y)$ for $\pi=(1+d)/2$. This function, set to zero at the origin, is Lipschitz on the nonnegative quadrant because both partial derivatives are bounded. The likelihood approximation in mean square therefore suffices. One can take the bounded continuous approximations in that calculation nonnegative by truncating at zero.

For the four pairs $(A_i,B_i)$ the half log likelihood ratio is $S=r\sum_i A_i B_i/(1-r^2)$. Under the positive direction, taking independent sums and differences of each Gaussian pair gives

$$
S=\frac{r}{1-r}U-\frac{r}{1+r}V,\qquad U,V\ \text{independent with density }x e^{-x},\quad x>0.
$$

The equal-prior posterior is $W=\tanh S$. The law of $|S|$ is the same at either sign. Convolving these two scaled gamma densities gives density $(1-r^2)^2(1+x)e^{-x}\cosh(rx)/2$ for $x=|S|/r$. Substitution gives

$$
1-E_0g(W)=\frac{(1-r^2)^2}{2}\int_0^\infty
(1+x)e^{-x}\frac{4\cosh(rx)}{3\cosh^2(rx)+1}\,dx .
$$

The expression decreases in $r\ge0$ over the range here. At $r=1/4$, sum only over $[0,20]$ with step $1/8$. Use the right endpoint of the decreasing hyperbolic factor and the exact mass of $(1+x)e^{-x}$ on each interval. This gives a lower bound of 0.82479621, hence limiting excess weighted risk above $6.36\cdot10^{-6}$. In particular, the contradiction holds for all sufficiently large blocks. This proof gives no finite cutoff for that statement and does not cover every intermediate sample size.

## 6. How to check the arithmetic

[Integer arithmetic](../experiments/wave_mean_math.py) encloses values on a grid of spacing $10^{-90}$ with directed rounding. The exponential uses the positive series at $|x|/128$, through power 58. Since the argument is below one, twice the next term bounds the rest. Square seven times, then invert for negative arguments. Machin's arctangent formula with consecutive alternating sums brackets $\pi$. The CDF integrates the exponential series from zero through terms 79 and 80. These bound the omitted alternating tail for $|x|\le5$ since term magnitudes there decrease from index 13 onward. Integer square roots bracket the radicals.

[Risk calculation](../experiments/wave_mean_risk.py) checks all crossings in $[2,4]$ and brackets each by 48 bisections. For $G$ it integrates from $-11$ to the lower end of the bracket by 8,192 midpoints. The missing left tail is smaller than $\phi(11)/11$ because $h\le1$ and the high component means are positive. The bracket width bounds the remaining mass up to the true crossing. To bound the midpoint error, $|(\log h)'|\le3$ and $|(\log h)''|\le b^2$ by the difference of two conditional shift variances, each between zero and $b^2$. Thus $|h'|\le3$ and $|h''|\le9+b^2$ below the crossing. Standard Gaussian densities and their first two derivatives have absolute upper bounds $0.4,0.25,0.4$, which apply to mixtures too. The product $h f_s(\,\cdot-a)$ has second derivative below 6 in absolute value. The integrated error is at most $6\cdot15^3/(24\cdot8192^2)$.

At the paired action, the amplitude after subtracting the assumed shift is Gaussian plus an independent symmetric displacement of size zero or $2b$. For each component of mean $\mu$ and odds power $j$, completing the square gives the integral below $k$ as

$$
\rho^j\exp\{ja(\mu-a/2)+(ja)^2/2\}\Phi(k-\mu-ja).
$$

The body needs powers zero and two, the high loss zero and one. This also verifies the sign-specific reference calculations independently of the original floating-point integration.

The [moment code](../experiments/wave_mean_counts.py) accumulates integer table weights and verifies the total at each count against the binomial mass. For each shared state it floors the exact moment contribution at scale $10^{24}$ and adds one unit per state for the upper bound. [Tests](../tests/test_wave_mean.py) check every indexed observation for blocks of one through three pairs by enumerating both sign lists, every matching and every reveal mask. They compare the two-block expression to direct Bayes calculations and compare the numerical enclosures with high-precision functions, ordinary quadrature and an independent two-gamma integral.

Run these commands from the research directory with the [pinned dependencies](../requirements-decision.txt).

~~~sh
python -W error -B -m unittest discover -s tests -p 'test_wave_mean.py'
python -W error -B -m experiments.wave_mean --verify
~~~

## 7. What this leaves open

The strongest part of the example is the combination of the same two prediction inputs, a checkable learning rule, hidden linkage, a specified shift and two simultaneous constraints on **expected** MAE. The lower bound applies even if the learner knows the model family. It may use all observations and exact training labels. The comparison would break down with auxiliary linkage keys, distinct continuous labels identifying the high groups, or an unlabeled deployment sample from which the sign could be estimated. Increasing the number of independent repeated-label blocks is a different asymptotic experiment. The actual [training magnitudes](wave-labels.md) identify some groups directly. The [constrained shuffle](wave-overlap.md) differs from the uniform hidden permutation here.

The literature already covers broken-sample indistinguishability, channel comparisons and posterior error in related models. See the [precedents for the first result](wave-match.md), [Makur and Polyanskiy on channel comparison](https://arxiv.org/pdf/1609.06877#page=7) and [Gong, Wu and Xu's 2026 preprint on shuffled Gaussian regression](https://arxiv.org/pdf/2611.29186#page=12). The new connection in this work requires independent priority and mathematical review. A synthetic separation alone does not establish a usable field method or a general sample-complexity law.
