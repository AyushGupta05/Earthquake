# Keeping the original observation in a randomized estimate

[Design P162](protocol-162.md) · [Adaptation P163](protocol-163.md) · [Assignment law](assignment.md) · [Failure case](assignment-checks.md)

An observed gain can be extremely noisy. A much more stable model can be wrong. How much of the stability can we get if we insist on staying close to the observation? We study an estimator of **differences in expected loss**. This is a step in selecting a forecast. The forecast's realized error on another sequence of earthquakes is a separate question.

Here is the proposal. Hide the original observation at a uniform position along a path of possible observations. Bring the values along that path as close together as their individual movement limits allow, preserving the sum. Report the new value **at the original position**. Its displacement from the observation is bounded regardless of model error. If the model is correct, this estimator is unbiased, contracts every convex loss of estimation and solves an exact minimum-variance problem. Our proposed proofs below include a cost for protection that depends on the computational budget. Independent checking is warranted.

## 1. Construction

Use any stationary Markov experiment with state law Q and forward and reverse kernels. An example is the [conditional permutation](assignment.md) of independent paired data, with the state equal to the whole panel, Q its law under the model and forward and reverse both given by the matching transition. Each state has a statistic $A_j$ in a Euclidean space. The null is that the observation has the specified stationary law. Unknown quantities are fine if they cancel from the transitions.

Draw J independently and uniformly among L positions. Put the observation at J, draw the past with the reverse kernel and the future with the forward kernel, independently given the observation and J. This is the serial construction of [Besag and Clifford](https://doi.org/10.1093/biomet/76.4.633), reviewed by [Howes](https://arxiv.org/abs/2310.04924). Under the null, the path conditional on each possible J has the same stationary forward law by the definition of time reversal. Hence J is still uniform given the unmarked path. No mixing estimate or independence of successive states is needed. This is the only place we use time reversal.

Write $B=L^{-1}\sum_j A_j$. Choose limits $r_j\ge0$ that may depend on the whole **unmarked** path. In particular $r_j$ may depend on $A_j$. Solve

$$
\min_{z_1,\dots,z_L}\ \frac1L\sum_j\|z_j-B\|^2,\quad
\sum_j z_j=LB,\quad \|z_j-A_j\|\le r_j .
\tag{1}
$$

Return $T=z_J$. The limits hold in every realization, including when the model of Q is entirely wrong. The unbounded choice gives B, the zero choice $A_J$. An unmarked path may include its direction and its two endpoints. Random seeds that reveal the original position must be kept out of the choice of limits and solution.

### Theorem 1. Optimal adjustment of the unmarked path

There is a unique adjusted table. Let $\operatorname{clip}_r(x)$ denote projection on the ball about zero of radius r. Find any c solving

$$
\sum_j \operatorname{clip}_{r_j}(A_j-c)=0,\qquad
z_j=A_j-\operatorname{clip}_{r_j}(A_j-c).
\tag{2}
$$

This is a multivariate Huber location equation, with potentially different thresholds. The statistic reported at J is generally **different from c**. Conditional on the path under the null,

$$
 E(T\mid\text{path})=B,\qquad
 \phi(B)\le E(\phi(T)\mid\text{path})\le E(\phi(A_J)\mid\text{path})
\tag{3}
$$

for every finite convex function $\phi$. In particular all contrasts have error covariance between that of B and that of the original observation after averaging over paths. The trace of conditional covariance is minimal among all adjustments preserving this conditional mean and these limits. This includes random adjustments, since conditional averaging at each position preserves the constraints.

**Proof.** The sum of the radial Huber losses with these thresholds has a minimizer. Each summand as a function of distance t equals $t^2/2$ up to r and $rt-r^2/2$ thereafter. An infinite r gives the quadratic. Unless all radii vanish the function is coercive, and at a minimum its gradient is zero. For all zero radii use any center. Equation (2) projects c onto each ball about $A_j$. For any feasible table the average squared distance from c equals the objective plus $\|B-c\|^2$. Individual projection therefore solves (1), with uniqueness by strict convexity even if c is not unique.

Set $\alpha_j=\min(1,r_j/\|A_j-c\|)$, taking zero for zero radii and one for positive radii at zero distance. If their sum is positive then c is the $\alpha$-weighted mean of the original statistics. The adjustment is multiplication on the position axis by

$$
D=\operatorname{diag}(1-\alpha)+\alpha\alpha^\top/\sum_j\alpha_j .
$$

This matrix is nonnegative, symmetric and doubly stochastic. If every weight is zero take D equal to the identity. Jensen row by row and the column sums prove (3). The covariance assertion follows for each squared scalar contrast. This argument proves contraction, not simultaneous optimality of each contrast. The optimization objective uses the specified Euclidean metric.

Clipping directly toward B can break the mean condition. For values $(0,0,3)$ and common radius one, direct clipping toward B gives $(1,1,2)$ with mean $4/3$ instead of one. Equation (2) uses $c=1/2$ and returns one of $(1/2,1/2,2)$.

### Numerical certificates

Every trial center c gives a lower bound on (1),

$$
\frac1L\sum_j(\|A_j-c\|-r_j)_+^2-\|B-c\|^2.
$$

Given any trial weights between zero and one, form their weighted center and scale the weights down together just enough that every displacement fits. The center stays the same. This gives a feasible upper bound, preserves the sum and retains the stochastic-matrix argument even if convergence is imperfect. By strong convexity the difference of the bounds is at least the mean squared deviation of this feasible table from the exact solution. Only statements about a numerical solution's optimal value need this tolerance. The formulas below use exact arithmetic.

## 2. Rare observations and a finite oracle bound

Now the state is n observations $(X_i,Y_i)$ and $A$ is the average of fixed vector gains $G(X_i,Y_i)$. The actual observations are iid. All randomness of the estimator is included in $R(T)=E\|T-\theta\|^2$, where $\theta=E G$. At the null we require stationarity at this iid law. Under alternatives the path need not be stationary. Suppose $\|G\|\le a\,1_{\{Y\in H\}}$ for a positive a. The number K of observed labels in H is preserved by the path. Write $\pi=P(Y\in H)$, $m=n\pi$, $s(u)=\min(1+u,L)$ and $h(u)=\log s(u)$. Choose the common limit

$$
r_K=\frac{a\sqrt{K}}n(1+\sqrt{2 h(K)}) .
\tag{4}
$$

An example is the difference in MAE between two magnitude forecasts, multiplied by the indicator of a large earthquake. The reverse triangle inequality bounds its norm by a bound on how far the forecasts differ. The target is an unconditional numerator. No ratio with an unknown frequency is needed for comparing the signs of two population gains. Zero K gives zero for any same-label reassignment.

**Theorem 2.** At every such null, with $B$ the L-state stationary average,

$$
 R(B)\le R(T)\le\min\left\{R(A),\
 3R(B)+\frac{16a^2}{n^2}(1+m/L)\right\}.
\tag{5}
$$

Also $R(T)-R(B)=o(a^2m/n^2)$ whenever $\min(m,L)\to\infty$. Under *every* iid law with that prevalence, for arbitrary errors in the specified assignment model,

$$
 \sqrt{R(T)}\le\frac{a\sqrt m}{n}\left(2+\sqrt{2\log\min(2+m,L)}\right).
\tag{6}
$$

**A deterministic comparison.** Work at a fixed path, write $X_j=A_j-\theta_0$ for any reference $\theta_0$, and let a bar average over positions. For this paragraph X denotes a vector of fluctuations. Set $u_j=\operatorname{clip}_r X_j$, $e_j=X_j-u_j$ at a common radius r. Let $\|v\|_L^2=L^{-1}\sum_j\|v_j\|^2$. Use the feasible competitor

$$
 z'_j=A_j-\lambda(u_j-\bar u),\qquad
 \lambda=\frac{r}{r+\|\bar u\|}.
$$

At zero r take $\lambda=0$. The displacement fits by the triangle inequality. By (1),

$$
\begin{aligned}
 \|z-B\|_L&\le \|e-\bar e\|_L+(1-\lambda)\|u-\bar u\|_L\\
 &\le \|e\|_L+\|\bar u\|
 \le 2\|e\|_L+\|B-\theta_0\| .
\end{aligned}
\tag{7}
$$

This use of a feasible competitor is important. Projecting an unknown population mean onto the individual balls need not preserve B.

**Null calculation.** Condition on K and choose $\theta_0=E(A\mid K)$, the same for every state by invariance and stationarity. The marginal distribution of $A_j$ given K is the average, with divisor n, of K independent gains drawn from the high population, since the other terms vanish. The norm of the centered sum has mean at most $a\sqrt K$. Changing one of these K observations changes the norm by at most $2a$. By bounded differences, for $K>0$,

$$
 P\big(n\|A_j-\theta_0\|/(a\sqrt K)>1+t\mid K\big)\le e^{-t^2/2}.
$$

Integrating the squared exceedance above $\sqrt{2h(K)}$ gives $E(\|e\|_L^2\mid K)\le 2a^2 K/[n^2s(K)]$. Indeed $\int_0^\infty 2v \exp[-(v+\sqrt{2h})^2/2]\,dv\le2e^{-h}$. The result is zero for K zero. Since $K/s(K)\le1+K/L$ and $E\|B-\theta_0\|^2\le R(B)$, inequality (7) squared gives (5) using $R(T)=R(B)+E\|z-B\|_L^2$.

For the stronger first-order claim at nonzero r, the second term in the first line of (7) is at most $\|X\|_L^2/r$. For K centered independent summands with individual second moment at most $a^2$ and norm at most $2a$, the fourth moment of their sum is at most $4K^2a^4$. Expand its fourth power. Single-index terms give at most $4Ka^4$, two-index terms at most $3K(K-1)a^4$ and terms with an unpaired index vanish. By Jensen over positions and the squared triangle inequality,

$$
 R(T)-R(B)\le\frac{a^2}{n^2}E\left[\frac{4K}{s(K)}
 +\frac{8K}{(1+\sqrt{2h(K)})^2}\right].
$$

Divide by m. On bounded K the contribution tends to zero. Above any growing cutoff with cutoff divided by m tending to zero, both multipliers of K vanish uniformly. Together with [the pair calculation](assignment.md), this gives the same first-order projection limit for fixed correctly specified paired laws with a positive interaction gap as n and L diverge.

**Arbitrary law.** The observed statistic still has risk at most $a^2 m/n^2$. The original position moves by at most (4). For $K\sim\operatorname{Bin}(n,\pi)$ the size-bias identity and concavity give $E K h(K)=m E h(1+\operatorname{Bin}(n-1,\pi))\le m\log\min(2+m,L)$. The triangle inequality in mean square yields (6), including K zero.

## 3. Estimating the scale from each assignment

For a loose envelope or a gain with a large nearly constant component it can be useful to measure the actual variation. Suppose $n\ge2$, $\|G\|\le a$, write $Z_i=G_i/a$ and evaluate S separately at every state. Use either row of this table.

| Scale | Observed S | b | Population m |
|---|---|---:|---|
| Second moment | $\sum_i\|Z_i\|^2$ | 1 | $n E\|Z\|^2$ |
| Variation | $\frac n{n-1}\sum_i\|Z_i-\bar Z\|^2$ | $2n/\lfloor n/2\rfloor$ | $n E\|Z-EZ\|^2$ |

Choose $u=u(S)$ as the largest value in $[0,n]$ satisfying

$$
 u-2\sqrt{bu h(u)}\le S.
$$

The feasible set is an interval. For $u>S$ divide by u and note that $1-S/u$ increases weakly while $h(u)/u$ decreases weakly. For $L=1$ take $u=\min(S,n)$. Define

$$
 t(v,x)=\sqrt{2vx}+4x/3,\qquad r_j=\frac an t(u(S_j),h(u(S_j))).
\tag{8}
$$

The limit can be different at every position. This version does not need a high indicator or preservation of K. It works for an iid panel and a stationary path under a correct model, including paths outside the assignment setting.

**Theorem 3.** For either row of the table, at every correct law,

$$
 R(B)\le R(T)\le \min\left\{R(A),\
 17 R(B)+\frac{512a^2}{n^2}(1+m/L)\right\}.
\tag{9}
$$

The excess $R(T)-R(B)$ is $o(a^2m/n^2)$ for $\min(m,L)\to\infty$. At all iid laws with the corresponding scale at most m and arbitrary model error,

$$
 R(T)\le (2+o(1))\frac{a^2m}{n^2}\log\min(m,L)
\tag{10}
$$

in that regime. Constants in (9) are loose. The purpose is a comparison to a possibly much smaller risk than direct estimation and a sharp **leading** worst-case cost. Finite-sample safety is the actual radius at the observation.

### Proof

**The lower tail of S.** On the observed state at any iid law, and hence on each state separately at a correct law, $E S=m$ and
$$
 E S^2\le m^2+bm,\qquad P(S<m-v)\le \exp[-v^2/(2bm)]\quad(v>0,m>0).
$$
In the first row S is a sum of independent terms between zero and b. In the second, take a uniform matching of $k=\lfloor n/2\rfloor$ pairs. Conditional on the data, S is the expectation over this matching of the sum of $n\|Z_i-Z_j\|^2/(2k)$ over the pairs. Use $\sum_{i<j}\|Z_i-Z_j\|^2=n\sum_i\|Z_i-\bar Z\|^2$. Given the matching alone these terms are independent and bounded by b. Their total variance is at most bm. The bound $e^{-x}\le1-x+x^2/2$ for $x\ge0$ bounds the negative exponential moment of the centered total by $\exp(\lambda^2 bm/2)$ for $\lambda\ge0$. Jensen over matchings transfers both bounds. Thus $P(u(S)<m)\le s(m)^{-2}$, since otherwise m itself is feasible except on that lower tail. No union bound over L is taken.

**Deviation of a vector sum.** Use units $a/n$ and write $X_j=n(A_j-\theta)/a$. In each stationary state it is a sum of independent zero-mean vectors of norm at most two and total second moment at most m. Directly,

$$
 E\|X_j\|^4\le 4m+3m^2,\quad
 P(\|X_j\|>t(m,x))\le 2 e^{-x}\quad(x\ge0).
\tag{11}
$$

For the first claim expand as in Theorem 2. For the second, $F(y)=\cosh(\lambda\|y\|)$ has Hessian norm at most $\lambda^2 F(y)$, including at zero by continuity. For one centered increment W, Taylor expansion and $F(y+tW)\le F(y)e^{2\lambda t}$ give

$$
 E F(y+W)\le F(y)\{1+E\|W\|^2(e^{2\lambda}-1-2\lambda)/4\}.
$$

Iteration gives the bound $\exp[m\lambda^2/\{2(1-2\lambda/3)\}]$ on $E F(X_j)$ for $0<\lambda<3/2$ by the exponential series. Markov at $\lambda=d/(m+2d/3)$ gives upper tail $2\exp[-d^2/\{2(m+2d/3)\}]$ at d, which implies (11). At $m=0$ sums vanish. This argument is a dimension-free Bernstein inequality, included to fix the constants.

**Feasibility with different radii.** Set $s=s(m)$, $r=t(m,h(m))$ in these normalized units, and call position j good when $u(S_j)\ge m$. Let $I_j$ indicate this event and $p=\bar I$. The good radii are at least r. Take $v_j=I_j\operatorname{clip}_r X_j$ and $e_j=X_j-v_j$. Integrating (11) and applying Cauchy–Schwarz on bad positions gives

$$
 E\|e\|_L^2
 \le \frac{8m+128/9+\sqrt{4m+3m^2}}s
 \le\frac{17(1+m)}s .
$$

Indeed $t(m,h(m)+x)-r\le t(m,x)$, whose square is at most $4mx+32x^2/9$. Integrate the tail by parts against $2e^{-x}/s$ on $x\ge0$. For the bad positions use their marginal probabilities $\le s^{-2}$ and the fourth moment.

Write $V=(n/a)^2\|z-B\|_L^2$. On $p\ge1/2$ a feasible change in normalized units is to subtract

$$
 \lambda(v_j-I_j\bar v/p),\qquad
 \lambda=\frac{r}{r+\|\bar v\|/p}.
$$

It has sum zero, moves only good positions and stays within their radii. Use zero at zero denominator. Dropping the centering of the resulting table can only increase its squared norm. As $(1-\lambda)\|v\|_L\le\|\bar v\|/\sqrt p$,
$$
 \sqrt V\le \|e\|_L+2\|\bar v\|/\sqrt p
 \le(1+2\sqrt2)\|e\|_L+2\sqrt2\|\bar X\|.
$$

On $p<1/2$ just use $V\le\|X\|_L^2$. This event has probability at most $2/s^2$ by Markov's inequality. Its contribution to $E V$ is at most $\sqrt{2(4m+3m^2)}/s$ by Cauchy–Schwarz. Square the previous bound using $(x+y)^2\le2(x^2+y^2)$, use $(1+m)/s\le1+m/L$, add $R(B)$ and restore units. This proves (9).

For the first-order statement center the competitor before bounding. When $p\ge1/2$ and $r>0$,
$$
 \sqrt V\le\|e\|_L+2\|X\|_L^2/r+\sqrt{2(1-p)}\|X\|_L .
$$
Here $(1-\lambda)\le\|\bar v\|/(pr)$ and the centered indicator has norm $\sqrt{p(1-p)}$. The three expected squares are $O((1+m)/s)$, $O((1+m)/h(m))$ and $O((1+m)/s)$ by (11), Jensen and $E(1-p)^2\le s^{-2}$. Each is $o(m)$ in the asserted regime. The bound on the complementary event was already sufficient.

**Arbitrary law.** Only the observation is used to bound the change. Its S has $E S\le m$ and $E S^2\le m^2+bm$. For the corresponding u, Jensen and Cauchy–Schwarz give $E u\le m+2\sqrt{b E u\, h(Eu)}$, so $E u\le(1+o(1))m$ uniformly since $b\le6$ and $h(x)\le\log(1+x)$. Also $u\le2S+4b h(u)$ implies $u\le 4S+C$ for an absolute C, so $E u^2=O((1+m)^2)$. Using $h(u)\le h(m)+u/(1+m)$ gives

$$
 E[u h(u)]\le (1+o(1))m h(m),\qquad
 E h(u)^2\le 2h(m)^2+O(1).
$$

The triangle inequality in mean square bounds $n\sqrt{R(T)}/a$ by $\sqrt m+\sqrt{2E[u h(u)]}+(4/3)\sqrt{E h(u)^2}$. This gives (10). The argument requires neither correct odds nor independent states along an incorrect trajectory.

## 4. A sharp cost tied to the required precision

**Theorem 4.** Consider [the random pairing experiment](assignment.md). Require an estimator to obey $R(T)\le C_1 R(B)+C_2a^2(1+m/L)/n^2$ at all correct laws in the corresponding setting, with fixed finite constants. For (4) take constants at least those of (5), or for (8) take constants at least those of (9), to ensure our estimator is eligible. Let the worst case include all iid alternatives of scale at most m, all supplied positive compatibilities and at least the scalar signed gain below. Here $0<m\le n$. Then the infimum over eligible procedures of that worst-case risk is

$$
 (2+o(1))\,\frac{a^2m}{n^2}\log\min(m,L)
 \qquad(\min(m,L)\to\infty).
\tag{12}
$$

The lower bound applies at any fixed finite constants. The rare-label and second-moment versions can even fix the scale exactly at m. No lower bound is asserted for a particular trained menu. The upper bounds were proved above and are uniform over smaller scales by using the given upper bound in the argument for arbitrary laws.

**Proof of the lower bound.** Let X be a uniform sign, Y take values $-1,0,1$ with masses $\pi/2,1-\pi,\pi/2$, $\pi=m/n$, and take them independent under the null. Supply constant compatibility. Use $G=aXY$. This is the high-case gain in absolute error of switching from 7 to $7+aX$ when the magnitude equals $7+aY$ for nonzero Y and $7-2a$ otherwise, at cutoff $7-a$. All three definitions of m agree at this null.

With direct statistic $A=a\overline{XY}$ the exact conditional mean is $C=a\bar X\bar Y$. The transition preserves C and
$$
 M(A-C)=\lambda_n(A-C),\qquad
 \lambda_n=1-\frac{\beta n}{2(n-1)}\in[0,1/2],
 \qquad \beta=2\lfloor n/2\rfloor/n .
$$

Indeed the expected new label in a row equals $(1-\beta/2)Y_i+(\beta/2)\sum_{j\ne i}Y_j/(n-1)$. Independent signs and orthogonality give $R(A)=a^2m/n^2$, $R(C)=R(A)/n$. With the [stationary variance polynomial](assignment.md),

$$
 R(B)=\frac{a^2m}{n^2}
 \left(\frac1n+(1-1/n)\psi_L(\lambda_n)\right)
 \le \frac{a^2m}{n^2}\left(\frac1n+\frac3L\right).
$$

This exact case exhibits a variance component that cannot be averaged away. Any eligible estimator has null risk $O(a^2(1+m/L)/n^2)$.

Write $d=\min(m,L)$. Tilt the one-row null law by the density ratio $1+\rho XY$ where $\rho=\sqrt{2(1-\delta)\log d/m}$ for fixed $0<\delta<1$. For large d this is positive. The marginal laws are unchanged, the target becomes $\theta=a\pi\rho$ and the variation scale only decreases. Supply the same constant compatibility. The log likelihood ratio on n rows under this alternative has mean
$$
 \tfrac m2\{(1+\rho)\log(1+\rho)+(1-\rho)\log(1-\rho)\}
 =(1-\delta+o(1))\log d
$$
and variance $O(m\rho^2)=O(\log d)$. Any auxiliary samples simulated by a procedure given the data add no likelihood information.

Fix $\eta>0$. The null probability of $|T|>\eta\theta$ is $O(1/(d\log d))$ by the risk constraint. On the event that the log likelihood ratio is at most $(1-\delta/2)\log d$, the corresponding alternative probability is bounded by this times $d^{1-\delta/2}$. The remaining probability tends to zero by Chebyshev. Thus for $0<\eta<1$ the alternative risk is at least $(1-o(1))(1-\eta)^2\theta^2$. Send $\eta,\delta$ to zero after the limit. This gives the constant two even with a single correct law imposing the risk constraint.

**Interpretation.** The cost is paid for demanding accuracy when the odds are right. Direct estimation has worst-case risk at most $a^2m/n^2$ and can violate that demand. This is not a computational lower bound. More operations cannot force worse performance. If one has L states but only requires the allowance $a^2(1+m/D)/n^2$ with $1\le D\le L$, use D in h in place of L and retain the whole path when solving (1). All upper-bound arguments still apply, with B the original L-state average. The same lower-bound proof uses $\min(m,D)$ since $1/L\le1/D$. One can choose the desired protection separately from the actual number of draws.

## 5. Where the possible contribution lies

* The path construction is from [Besag and Clifford](https://academic.oup.com/biomet/article-abstract/76/4/633/254338). [Dombowsky, Engelhardt and Ramdas](https://arxiv.org/abs/2603.15845) use it in a modern testing problem. Symmetry of the origin supplies the conditional experiment. We use it to control the risk of **estimators**.
* Radial Huber estimation, clipped scores and robust centers have substantial prior work, including [Mathieu](https://arxiv.org/abs/2104.04416) and [You and Cho](https://arxiv.org/abs/2607.27532). The Huber center here is a multiplier in a convex program. We recover the value specific to a position after subtracting its bounded score. It stays near the observation when the other states are untrustworthy.
* [Armstrong, Kline and Sun](https://arxiv.org/abs/2305.14265) study adaptive use of restricted and unrestricted estimates under misspecification. The change of measure follows a classical constrained-risk strategy, also used in our [earlier pairwise proposal](paired-oracle.md). The specific question here is the achievable risk relative to the **entire stationary path estimate**, with exact conditional unbiasedness at correct laws, a movement bound at every observed state, unknown effective scale and a matched example using absolute-error gains.
* The proofs leave substantial empirical questions. A loose envelope can make the protection invisible. An aggressively chosen empirical radius can satisfy (1)–(3) without satisfying (5)–(12). No part of this derivation assumes a neural network correctly describes the earthquake catalogue. The application uses fitted compatibilities, grouped records and decisions chosen after comparing many actions. None of the theorems proves that any forecast will improve at all deadlines.
