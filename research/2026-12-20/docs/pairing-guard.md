# How much can we gain by breaking the pairing?

[Plan and failure checks](protocol-148.md) · [Solver](../experiments/pairing_guard.py) · [Exact and simulated risks](../experiments/pairing_limits.py)

Suppose calibration has many ordinary examples and no large ones. Crossing a prediction with a normalized error from another input may create a large label. There are two separate questions.

1. **Is a large gain identifiable?** It sometimes is, even if there is almost no chance of observing one large example. The conclusion can reverse when standardized errors depend on the context.
2. **Can one estimate gains efficiently while guarding against an incorrect independence assumption?** There is a rule that adapts to dependence, with a logarithmic worst-case price that cannot in general be removed if we want product-estimator accuracy under independence.

This note gives the argument for **estimation of gains** of fixed forecasts. Each observation in the theorem is an independent pair. The [earthquake experiments](exchange.md) include unequal cluster sizes, fitted decisions and dependent station measurements. Their practical P145 coefficient is a different procedure. Do not use this result to certify the reported earthquake gains.

## An ambiguity that more calibration waveforms might not fix

There are three contexts $X=+,-,0$ with probabilities $p/2,p/2,1-p$ respectively, where $0<p<1/2$. Let $U$ be binary and $Y=4+1\{X\ne 0\}+U$. The high threshold is 6. The two methods report the following values.

| Context | Reference | Alternative | Change in absolute loss, reference minus alternative |
|---|---:|---:|---:|
| + | 4.25 | 4.75 | +0.50 |
| − | 4.75 | 4.50 | −0.25 |
| 0 | 4.00 | 4.00 | 0 |

Under the first law U has probability p of one in all contexts. Under the second the three conditional probabilities are $0,2p,p$. The marginal distributions of X and U are unchanged, as are the high probability $p^2$ and the overall gain $p/8$. Yet the conditional **high gain changes from +1/8 to −1/4**. The difference is entirely in the pairing.

For k independent observations set $p=k^{-3/4}$. A high label appears with probability at most $kp^2=k^{-1/2}$. Under the first law a high crossed pair exists with probability $[1-(1-p)^k]^2$, tending to one. Let $a(X)$ be the last column of the table. Estimate the high gain numerator $\theta=p^2/8$ by $B=\bar a\,\bar U$. By independence its mean squared error divided by $\theta^2$ is

$$
\left(1+\frac{10-p}{kp}\right)\left(1+\frac{1-p}{kp}\right)-1\ \longrightarrow\ 0.
$$

The observed mean of $a(X)U$ has relative squared risk $(10-p^2)/(kp^2)$, which diverges. These formulas use $E a^2=10p/64$. The product estimate here really can recover the gain *in relative error* although the observed high set is empty with probability tending to one.

On the other hand the one-pair total variation distance of the two laws is $p^2$. By the product coupling bound, the two k-sample laws are at distance at most $kp^2$. Even an optimal rule deciding which **sign** to use has average error at least $(1-kp^2)/2$ under a uniform prior on the two cases. Both the marginal gain and the high prevalence can be provided to the rule for free. This impossibility applies to the choice between these two forecasts. It does not preclude a third decision exploiting additional structure. The example lets the distribution change with k.

## Estimate, then protect the pairing

Write a record as $(X,U)$ including all recipient information in X and the donor residual in U. For a fixed loss contrast $f$ define

$$
G_{ij}=f(X_i,U_j),\quad A=\frac{1}{k}\sum_i G_{ii},\quad
B=\frac{1}{k^2}\sum_{ij} G_{ij},\quad \theta=E f(X,U).
$$

For instance the gain when the high outcome is recomputed is
$f(x,u)=1\{p(x)+d(x)u\ge T\}(|r(x)-p(x)-d(x)u|-|q(x)-p(x)-d(x)u|)$.
All these variables have finite second moments under the joint and product laws. We take $k\ge2$. The point estimate A retains the pairing. B averages over all possible pairings. Under dependence B may have nonzero bias, even asymptotically.

Let $\sigma$ be a uniform permutation of the donors with the matrix held fixed. Use $A_\sigma=k^{-1}\sum_i G_{i,\sigma(i)}$ and $D_\sigma=A_\sigma-B$. Remove row and column means from G and add back B to get H. Then

$$
E_\sigma A_\sigma=B,\qquad V=E_\sigma D_\sigma^2=
\frac{\sum_{ij}H_{ij}^2}{k^2(k-1)},\qquad
\max_\sigma|D_\sigma|\le(k-1)\sqrt V .
$$

For the variance, the diagonal terms in $E_\sigma(\sum_i H_{i,\sigma(i)})^2$ contribute $\|H\|_F^2/k$. In the off-diagonal terms the sum over distinct columns equals the negative row inner product. Summing over distinct rows yields another $\|H\|_F^2/[k(k-1)]$. The last bound uses Cauchy–Schwarz against the permutation matrix minus the matrix with all entries $1/k$, of squared Frobenius norm $k-1$.

### An exact decision on each finite set of pairings

Among real estimators $T_\sigma$ on this finite set, minimize the largest departure from the observed estimate under a budget limiting how much pairing noise can be retained,

$$
\min_T \max_\sigma |T_\sigma-A_\sigma|
\qquad\text{subject to}\qquad
E_\sigma(T_\sigma-B)^2\le V/k.
$$

The optimum is soft thresholding around the product mean. Let $S_t(x)=\operatorname{sign}(x)(|x|-t)_+$. Use $T_\sigma=B+S_t(D_\sigma)$ with the smallest t satisfying $E_\sigma S_t(D_\sigma)^2\le V/k$. To prove this, fix the radius t. The allowed interval for each $T_\sigma$ is $[A_\sigma-t,A_\sigma+t]$. Its point nearest B uniquely minimizes the corresponding squared charge. The sum is continuous, decreasing strictly until it vanishes if the variance is positive. This gives both minimality and uniqueness, including the zero-variance case. No probabilistic model on real pairings is needed for the finite optimization.

The choice of $1/k$ is substantive. Under independence a pure interaction can be estimated k times more accurately in mean squared error by B than by A. A fixed fraction of the conditional variance would lose that improvement. A stricter budget $\eta^2V/k$ for $0<\eta<1$ gives a corresponding tradeoff.

### A computable conservative radius

Exact enumeration is infeasible at large k. Set

$$
v=\frac{\min(\sum_i R_i^2,\sum_j C_j^2)}{2k^2},
\qquad M\ge\max_{ij}|H_{ij}|,\qquad x=\log(2k(k-1)^2),
$$

where $R_i,C_j$ bound the ranges of the original rows and columns respectively. For $V>0$ take the **smallest** of

$$
(k-1)\sqrt V,\quad \sqrt{2vx},\quad
\sqrt{2v\log(4kv/V)},\quad
\sqrt{4V(k-1)x/k}+2Mx/(3k).
$$

Set t to zero for a constant orbit. Each listed number separately satisfies the budget. Their minimum is still valid because it depends only on the orbit. An arbitrary estimate of the radius using the observed pairing need not share this property.

**Proof.** By [Carlen, Lieb and Loss](https://arxiv.org/abs/math/0508096), applied to a matrix of exponentials, any matrix J with zero row sums and the same permutation contrasts satisfies

$$
E_\sigma\exp(s D_\sigma)\le
\prod_i\left(\frac1k\sum_j \exp(2s J_{ij}/k)\right)^{1/2}.
$$

Subtract row means alone. The bounded-variable exponential moment bound gives $\log E_\sigma \exp(s D_\sigma)\le s^2\sum R_i^2/(4k^2)$. The transpose gives the column analogue. Thus $P_\sigma(|D_\sigma|>t)\le 2\exp(-t^2/(2v))$. In particular $V\le v$. At $t=\sqrt{2vx}$ use $S_t(D_\sigma)^2\le (k-1)^2V1\{|D_\sigma|>t\}$ to obtain $V/k$. Alternatively integrate the tail by $E_\sigma S_t^2=\int_0^\infty 2zP_\sigma(|D_\sigma|>t+z)\,dz\le 4v\exp(-t^2/(2v))$. This proves the third radius.

Now use $J=H$, both signs of s and $\log(1+z)\le z$. Bounding the exponential series by $e^z-1-z\le z^2/[2(1-|z|/3)]$ for $|z|<3$ gives

$$
\log E_\sigma e^{sD_\sigma}\le
\frac{s^2 V(k-1)/k}{1-2|s| M/(3k)} .
$$

The sub-gamma tail bound gives probability at most $2e^{-x}$ beyond the last radius. To see this directly put $a=2V(k-1)/k$, $b=2M/(3k)$, $s=\sqrt{2x/a}/(1+b\sqrt{2x/a})$ in the Chernoff bound at $\sqrt{2ax}+bx$. Use the same maximum argument. The first radius sets the deviation identically to zero.

In [the implementation](../experiments/pairing_guard.py) the absolute-error contrast is constant, affine, then constant along sorted residuals, restricted to a suffix. Prefix sums through second moments give row sums and squared norms. Range additions of slope and intercept recover all column sums. For each donor column a prefix maximum of active absolute movements gives a bound on half its range. For row ranges only the two accepted extremes and possible zero matter. Twice the smaller maximum range bounds the centered norm of an entry. The per-coordinate cost is $O(k\log k)$ time and $O(k)$ space. Near cancellation in the centered variance calculation the code uses the second radius alone. The identities refer to exact arithmetic. The tests include dense comparisons against the actual code.

## Independent residuals and the cost of adapting

Assume first that X and U are independent and the pairs are independent and identically distributed. The actual pairing is then uniform conditionally on the unordered marginal lists, including multiplicities. The permutation budget really controls error relative to B. Let $R(C)=E(C-\theta)^2$ and take $T=B+S_t(A-B)$ with the exact or conservative radius. Then

$$
\sqrt{R(T)}\le \sqrt{R(B)}+\sqrt{(R(A)-R(B))/k}\le 2\sqrt{R(B)} .
$$

To see why, decompose $f(X,U)$ under the product law into its mean, centered row and column effects and a remainder with zero expectation conditional on either argument. Write w for the sum of the variances of the two main effects and z for the interaction variance. Orthogonality, even for two interaction terms sharing a single index, gives $R(A)=(w+z)/k$ and $R(B)=w/k+z/k^2$. Conditioning on the orbit gives $EV=R(A)-R(B)$. Apply the triangle inequality in mean square. A budget $\eta^2V/k$ gives factor $(1+\eta)^2$ by the same proof.

Without independence the estimate can deviate from A by at most the chosen radius. This gives a distribution-free comparison for independent identically distributed **pairs**, including pairs whose two components are dependent. Suppose the smaller of the expected squared ranges of $f(X,\cdot)$ and $f(\cdot,U)$ is at most $4a^2\pi$, and $\operatorname{Var}(f(X,U))\le a^2\pi$. Use the actual ranges or bounds satisfying those same moment limits in the second radius. Exact row and column ranges in this condition may be taken over the supports of the two marginals. The symbol $\pi$ summarizes these moments. It need not literally equal a high-label probability. Then

$$
R(T) \le \left(\sqrt{R(A)}+\sqrt{2xEv}\right)^2
\le \frac{a^2\pi}{k}(1+2\sqrt{x})^2 .
$$

This argument also applies to the exact optimizer since its radius is no larger. More generally use $Ev$ itself. One must not substitute a measured prevalence for the range condition without proof. The actual high labels can be rare while many recombinations cross the threshold.

### Why the logarithm can be necessary

Take $X=\pm1$ equiprobably and $Z\in\{-1,0,1\}$ with probabilities $\pi/2,1-\pi,\pi/2$. They are independent under $P_0$. Set $dP_\rho/dP_0=1+\rho XZ$ for $|\rho|\le1$. Let $U=Z$ except that zero is replaced by −2. With location 7, scale 1, $Y=7+U$, high cutoff 6, reference 7 and alternative $7+aX$ for $0<a\le1$, the high numerator gain is exactly $aXZ$. It satisfies the preceding conditions using the column range $2a|Z|$. The true high probability is $\pi$ throughout. The target is $a\pi\rho$ and $R_0(B)=a^2\pi/k^2$.

Consider **any** estimator L with $R_0(L)\le C a^2\pi/k^2$ for fixed C. A direct constrained-risk inequality as in [Duchi and Ruan](https://proceedings.mlr.press/v130/duchi21a.html) gives

$$
R_\rho(L)\ge a^2\left(\pi|\rho|-
\frac{\sqrt{C\pi}}{k}(1+\pi\rho^2)^{k/2}\right)_+^2 .
$$

Indeed, bound $|E_\rho L|$ by Cauchy–Schwarz under the independent law. The second moment of the k-sample likelihood ratio is $(1+\pi\rho^2)^k$. Then square the unavoidable bias. When $k\pi\ge \frac12\log k$, choose $\rho^2=\log k/(2k\pi)$. For all sufficiently large k at fixed C, the lower bound is at least $a^2\pi\log k/(8k)$. The observed estimator has risk at most $a^2\pi/k$ everywhere. Thus the rate of the price of adaptation is sharp in this class, up to constants. It is a worst-case statement under a constraint at the independent submodel. It does not assert that our constants or method are best in a given finite sample.

## What follows for decisions?

Each gain of a fixed menu can be estimated this way. Suppose their two-coordinate errors are at most e in absolute value simultaneously, with no requirement of independence between menu entries. The same bound holds on every convex combination of the gains, even if selected after estimation. A gain estimate exceeding e in each coordinate then implies genuine improvement for the randomized combination. The deterministic weighted average of the point predictions has at least those gains by convexity of absolute error and nonnegative threshold indicators. If the absolute gains and estimates are bounded by L, the objective $(g_1^+)^2g_2^+$ is $3L^2$-Lipschitz in the maximum norm on the box. Exact maximization on estimated gains gives at most $6L^2e$ regret relative to the best randomized combination. This comparison does not cover an arbitrary challenger outside the menu. Using a union bound on coordinate squared errors is possible but can be very loose. A bound on an expected squared error is not a sample-by-sample guarantee of both metrics, and the code's empirical hull choices use rounded costs.

**Cluster extension and its price.** If each independent cluster contributes one representative drawn in proportion to within-cluster record weights, multiply its gain by the total cluster weight and include that weight in X. This targets the expected cluster sum. Division by expected weight translates this to a record-average gain. The same idealized null now concerns the selected residual and **all** recipient features including cluster weight. Repeating the representative draw and averaging the resulting estimates cannot increase the mean squared error above the one-draw bound by Jensen. These replicates share clusters, so their errors need not decrease as the inverse of the replicate count. This construction does not justify permuting arbitrary individual records between dependent clusters.

## Prior work and scope of the claim

[Product-form Monte Carlo](https://link.springer.com/article/10.1007/s11222-021-10069-9) gives the independent comparator and variance decomposition. [Permutation concentration](https://arxiv.org/abs/1805.03579), the permanent inequality, [group averaging](https://arxiv.org/abs/1907.10905), [testing for independence before shrinkage](https://www.sciencedirect.com/science/article/abs/pii/S0378375807003692) and [adaptive robustness](https://arxiv.org/abs/2305.14265) are established. Work on [adapting to experimental and observational data](https://arxiv.org/abs/2109.10522) also studies when logarithmic losses cannot be avoided. [Symmetry breaking](https://arxiv.org/abs/2510.01349) and [group-symmetric covariance shrinkage](https://arxiv.org/abs/2605.17111) are relevant recent comparisons.

The proposed combination is a worst-pairing distortion criterion with a conditional quadratic budget, an efficient radius for gain estimation, and a matching order lower bound realized **inside a rare-label absolute-error problem**. We have not established bibliographic priority. In particular, soft thresholding itself, logarithmic adaptation penalties and conditional averaging are old ideas. The sign-reversal example is a direct two-point argument. An empirical case for the statistical construction must compare it with unmodified products, regression and posterior averaging.
## What the checks found

* In the [90 exact permutation examples](../results/pairing_guard/verification.csv) the computed radius always sufficed. It was conservative. On 78 nonconstant examples its median ratio to the optimal radius was 4.61. [Exact risks](../results/pairing_guard/exact.csv) include multinomial enumeration for k up to 16 and checks of both covariance identities. The [sign example](../results/pairing_guard/reversal.csv) at k = 32,768 has probability .99449 of no actual high label but probability only .00000286 of no crossed high pair under independence. Even so, without knowing the pairing law the lower bound on average sign error across the two alternatives is .49724.
* The [seeded simulation](../results/pairing_guard/simulation.csv) uses the exact rare signed-product example above with a = 1. Divide every squared risk by π/k. With π = .125 and k = 32,768, the protected estimator and product gave approximately .000031 at independence, compared with 1.002 for the observed mean and .336 for the one-coordinate P145 estimate. At the local alternative ρ = .035626 the protected estimator gave 5.198, close to the simple lower bound of 4.543. The empirical mean gave 1.005. It does not have product-level accuracy under independence.
* **The large-dependence case is a warning.** With the same size and prevalence at ρ = .75 the protected estimator's scaled risk was 50.78 with Monte Carlo standard error .052. Once past the threshold the soft rule keeps a displacement toward B. Here the estimate can be badly biased even though it is much better than trusting the product. At k = 2,048 and ρ = .75, soft, hard, empirical, P145 and product gave 39.55, .927, .927, .941 and 143.86 respectively. The same hard switch was poor at ρ = .25. The soft estimator is a rate result with an unattractive finite-sample tradeoff. The hard rule with this threshold is a comparison and does not inherit the integral soft-threshold budget proof.

Reproduce with `python -m experiments.pairing_limits`. The simulation compares risk estimators, not earthquake predictions. Absolute error on high cases and average estimation error of high-gain numerators are different targets.
