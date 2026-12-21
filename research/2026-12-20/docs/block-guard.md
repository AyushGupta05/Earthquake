# When to preserve the pairing

[Plan](protocol-149.md) · [Implementation](../experiments/block_guard.py) · [Checks](../experiments/block_checks.py) · [First attempt](pairing-guard.md)

A calibration record consists of a context X and a standardized residual U. Crossing contexts with other residuals gives a low-variance estimate of expected gain when the two are independent. Dependence can bias the estimate. Our first procedure kept the bias of a soft threshold even when the data made dependence obvious. We now use a different rule.

**Compute the candidate low-variance estimate using the whole sample. Test the dependence of this particular gain on pairing using small blocks. If the evidence is strong enough, keep the original pairs completely.** This removes the persistent shrinkage bias. The difference between the local and global averages matters in proving the risk guarantee. The test concerns a decision-relevant contrast. Many dependent laws need no correction if they leave that contrast unchanged.

## Proposed result

For independent identically distributed pairs $(X_i,U_i)$, define

$$
G_{ij}=f(X_i,U_j),\quad A=\frac1n\sum_i G_{ii},\qquad
B=\frac1{n^2}\sum_{ij}G_{ij},\qquad \theta=E f(X,U).
$$

The objective is squared error $R_P(T)=E_P[(T-\theta)^2]$. We write $P^\times=P_X\otimes P_U$. In the seismic example f is the reference absolute error minus the trial absolute error, multiplied by the high-label indicator **after** reconstructing the magnitude from the context and residual. This targets an unconditional high-gain numerator. The theorem is stated for fixed, measurable f. The joint distribution of recipient features and donor residuals may vary with n.

1. For every product distribution with a finite second moment and every $0<\eta\le1$, the estimator below satisfies $R_P(T)\le(1+\eta)^2 R_P(B)$ at every $n\ge2$. This includes $R_P(B)=0$.
2. Let $\mathcal F_n$ contain the pairs of functions and laws with $|f|\le a$ and $\max(E_P f^2,E_{P^\times} f^2)\le a^2\pi$ for $0<\pi=\pi_n\le1$. If $n\pi/(\log n)^3\to\infty$, choosing $\eta=1/\max(1,\log n)$ gives

$$
\sup_{\mathcal F_n}R_P(T)\le (2+o(1))\,\frac{a^2\pi\log n}{n}.
$$

3. For any fixed $C>1$, let the infimum be over estimators, allowed to know f, whose squared risk on every product law in the class is at most C times that of B. Then

$$
\inf_T\sup_{\mathcal F_n}R_P(T)=(2+o(1))\,\frac{a^2\pi\log n}{n}.
$$

The lower bound needs the product constraint at only one law. It still holds when the class is restricted to thresholded absolute-error gains, even with a common high-label probability. The upper bound is for all bounded functions satisfying the two moment bounds. The procedure does not need a or π. A probability of large events controls these moments only if the corresponding recombinations are rare too. There is no uniform dominance over the raw average. In fact the theorem measures how much can be lost in return for the product-law efficiency.

## Construction

Partition the n **independent pairs** in a predetermined order into $m=\max(1,\lfloor n/\ell\rfloor)$ consecutive blocks, with $\ell=\max(2,\lceil\log n\rceil)$ and sizes $b_j$ differing by at most one. Sizes are at least two. Independent random shuffling is allowed. Choosing an order by inspecting the pairing is outside this result.

Let A and B be as above. For block j compute the full product average $B_j$ inside it and the centered block matrix $H_j$ by subtracting both means and adding back the grand mean. Put

$$
B_L=\sum_j (b_j/n) B_j,\qquad D=A-B_L,\qquad c=B_L-B,
$$
$$
V_j=\frac{\|H_j\|_F^2}{(b_j-1)n^2},\quad V=\sum_j V_j,\quad
M=\max_j\min\left((b_j-1)\sqrt{V_j},\,2b_j\max_{r,s\in j}|G_{rs}|/n\right).
$$

If V vanishes choose B. Otherwise put $q(x)=\sqrt{2Vx}+Mx/3$. Take the smallest $x\ge1$ satisfying

$$
2e^{-x}\left(|c|+\sqrt{2V(x+1)}+\frac M3\sqrt{x^2+2x+2}\right)^2
\ \le\ \frac{\eta^2}{n}(V+c^2).
$$

This one-dimensional inequality is decreasing in x on this range. Each term inside parentheses multiplied by $e^{-x/2}$ is decreasing. Choose **A if $|D|>q(x)$ and B otherwise**. The variables c, V and M are unchanged by every within-block permutation of the donors. They may depend on the two marginal lists in every block. Only the paired average uses the actual pairing.

A full n by n matrix is unnecessary for the absolute-error example. [Sorted integration](pairing-guard.md) gives B in $O(n\log n)$ time. Form only $\sum_j b_j^2=O(n\log n)$ within-block entries. The largest required array can be reduced to linear space by streaming blocks. The present implementation vectorizes all blocks of one size and uses $O(n\log n)$ storage. For a single large block the sorted second-moment routine suffices.

## Why the product guarantee holds

Condition on the marginal lists of X's and U's separately inside each block. Under independence the true pairing within each block is a uniform permutation, with independent permutations across blocks. The global B, not just $B_L$, is now fixed. By the permutation formulas in the [first study](pairing-guard.md), D is a sum of independent, centered variables with total variance V and individual absolute values bounded by M. At zero variance D is identically zero. Otherwise Bernstein's exponential moment argument implies

$$
P(|D|>q(z)\mid\text{lists})\le2e^{-z}.
$$

One proof uses $\log E\exp(sD)\le s^2V/[2(1-s M/3)]$ for $0<s<3/M$ and the same inequality for −D. This follows from the Taylor-series bound for a bounded centered summand. Insert $s=\sqrt{2z/V}/(1+(M/3)\sqrt{2z/V})$ into the Chernoff bound.

On the rejection event we must charge **$(A-B)^2=(D+c)^2$**, since the output switches all the way from the global product to A. For the nondecreasing function $h(t)=(t+|c|)^2$, integration by parts bounds the conditional expected charge by

$$
2 e^{-x} E\, h(q(x+E_1)),
$$

where $E_1$ is a unit-rate exponential variable. Indeed the boundary contribution is $2e^{-x}h(q(x))$ and the remaining integral is bounded by $\int_x^\infty 2e^{-z} (h\circ q)'(z)\,dz$. The triangle inequality in mean square, $E E_1=1$ and $E E_1^2=2$ give exactly the left-hand side in the definition of x. With no rejection the charge is zero. Therefore

$$
E[(T-B)^2\mid\text{lists}]\le\frac{\eta^2}{n}E[(A-B)^2\mid\text{lists}].
$$

Unconditionally on a product law, $E(A-B)^2=R_P(A)-R_P(B)\le(n-1)R_P(B)$ by the orthogonal interaction decomposition in [P148](pairing-guard.md). No assertion is made that the conditional expectation of A on the block lists equals B. It equals $B_L$. Taking square roots and using the triangle inequality proves the first result.

## Price without independence

Write $b_-=\min_j b_j$, $b_+=\max_j b_j$, $\theta_\times=E_{P^\times} f$ and $a_0=a\sqrt{\pi/n}$. We give intermediate inequalities to track the leading constant.

**Exponent and conditional variance.** Since $M\le (b_+-1)\sqrt V$, an exponent $x_*=\log n+O(\log\log n)$ suffices uniformly for the chosen block size and η. To see this, divide the squared expression by $V+c^2$ and apply Cauchy–Schwarz. It is bounded by $1+(\sqrt{2(x+1)}+(b_+-1)\sqrt{x^2+2x+2}/3)^2$. Taking $x_*=\log n+7\log\log n$ works for all sufficiently large n. Double-centering is an orthogonal projection, so

$$
EV\le \frac{a^2\pi}{n^2}\sum_j \frac{b_j^2}{b_j-1}
\le a_0^2\,\frac{b_-}{b_--1}.
$$

Here the diagonal entries use the joint moment, the others the product moment. Also $M\le2ab_+/n$. Thus for any deterministic sufficient upper exponent $x_*$,

$$
\|q(x)\|_2\le
a_0\sqrt{2x_*b_-/(b_--1)}+2ab_+x_*/(3n).
$$

**Accounting for the diagonal.** Under dependence $EA=\theta$, $EB=\theta_\times+(\theta-\theta_\times)/n$ and $EB_L=\theta_\times+(m/n)(\theta-\theta_\times)$. Comparing $A-B$ with D directly would leave a potentially large bias. Let $\gamma=(n-1)/(n-m)$. Then

$$
R=(A-B)-\gamma(A-B_L)
$$

is centered under **every** joint law. This identity corrects the diagonal effect for uneven blocks as well. It is needed in the proof, not for computation.

For any block of size b, the variance of its product mean is at most $3a^2\pi/b$. For proof, the off-diagonal average is the average over permutations of a sum of $\lfloor b/2\rfloor$ disjoint ordered-pair values divided by the number of such pairs. Each of these disjoint averages has variance at most $a^2\pi/\lfloor b/2\rfloor$. Apply Jensen to the centered average, then convexity to its mixture with the diagonal mean of variance at most $a^2\pi/b$. This does not require the kernel to be symmetric. Applying the result to the whole sample and separately to independent blocks gives $\operatorname{Var}(B),\operatorname{Var}(B_L)\le3 a_0^2$. Consequently $\|R\|_2\le[(\gamma-1)+\sqrt3(1+\gamma)]a_0$.

**Putting the bounds together.** On acceptance $|T-A|=|A-B|\le\gamma q(x)+|R|$. On rejection it vanishes. Hence a finite bound is

$$
\sqrt{R_P(T)}\le [\gamma+\sqrt3(1+\gamma)]a_0+
\gamma\left[a_0\sqrt{2x_*b_-/(b_--1)}+2ab_+x_*/(3n)\right].
$$

Here $x_*$ can be obtained by the preceding sufficient-exponent inequality even in a finite sample. Since $\gamma\to1$, $b_-\to\infty$, $b_+=O(\log n)$ and $n\pi/(\log n)^3\to\infty$, only the square-root term contributes at order $a_0\sqrt{\log n}$. This gives the upper constant 2. The product risk guarantee eventually lies within every fixed $C>1$.

## Matching lower constant

Use the signed high-gain submodel in [P148](pairing-guard.md). For a general a rescale the label levels to $7+aU$, threshold $7-a$, reference 7 and alternative $7+aX$. Here $X=\pm1$ and $Z\in\{-1,0,1\}$ are independent under $P_0$, each nonzero sign of Z having probability $\pi/2$. Put $U=Z$ except that zero becomes −2. The gain f is $aXZ$ and $P_\rho$ has likelihood ratio $1+\rho XZ$ against $P_0$ on one pair. Both marginals remain unchanged. The target is $\theta_\rho=a\pi\rho$, the high probability is π throughout and $R_0(B)=a^2\pi/n^2$.

Fix $0<\delta<1$ and put $\rho=\sqrt{2(1-\delta)\log n/(n\pi)}\to0$. The n-sample log likelihood ratio L under $P_\rho$ has

$$
E_\rho L=n\pi[(1+\rho)\log(1+\rho)+(1-\rho)\log(1-\rho)]/2
=(1-\delta+o(1))\log n
$$

and variance $O(n\pi\rho^2)=O(\log n)$, by independence and $|\log(1\pm\rho)|\le2|\rho|$ eventually. Thus $P_\rho(L>(1-\delta/2)\log n)\to0$. For any estimator with the required null risk and fixed $0<\epsilon<1$, Markov gives

$$
P_0(|T|>\epsilon\theta_\rho)\le
\frac{C}{2\epsilon^2(1-\delta)n\log n}.
$$

Changing measure below the likelihood cutoff multiplies this probability by at most $n^{1-\delta/2}$. Above it use the vanishing exceptional probability. Under $P_\rho$, therefore, $|T|\le\epsilon\theta_\rho$ with probability tending to one. Its risk is at least $(1-o(1))(1-\epsilon)^2 2(1-\delta)a_0^2\log n$. Let ε and δ decrease to zero after taking the limit. This argument is uniform in the estimator. It establishes the minimax lower constant. The likelihood cutoff is what improves the elementary Cauchy–Schwarz bound.

## Interpretation and prior art

The result is about an estimation problem with an **efficiency requirement under independence**. There is no logarithmic term needed if one is satisfied with A. Neither theorem claims that the unconstrained minimax risk is logarithmically larger than $a^2\pi/n$. The lower bound is for a high-gain numerator, not for the conditional high MAE of a fitted neural predictor. Accuracy of these estimates is only one part of the actual decision.

The ideas of [block thresholding in estimation](https://faculty.wharton.upenn.edu/wp-content/uploads/2013/07/Cai_2012_Minimax_and_Adaptive_4.pdf), [adaptation to misspecification](https://arxiv.org/abs/2305.14265), [product averages](https://arxiv.org/abs/2102.11575), [permutation concentration](https://arxiv.org/abs/1805.03579) and [constrained risk](https://proceedings.mlr.press/v130/duchi21a.html) all predate this study. Our proposed contribution is the particular paired-product estimation problem, a local pairing test calibrated to the **global squared deviation** with a finite product guarantee, and a matching sharp constant for bounded rare contrasts. These are proposed proofs subject to independent review. The search so far does not establish priority.
## What the finite examples say

The [conditional enumeration](../results/block_guard/conditional.csv) covers 190 small cases and the [independence enumeration](../results/block_guard/null.csv) includes 48 settings. Neither violated its budget. Neither produced even a single rejection. The direct tests of the inequality on these samples are therefore weak evidence about power.

The [simulation](../results/block_guard/simulation.csv) uses 8,192 draws per condition from the signed high-gain example above, with a = 1. The entries below divide mean squared error by π/n, with π = .125. The two block estimators use η equal to one or $1/\log n$ respectively. The product reuses all pairs. The soft rule is P148. Small discrepancies from the earlier simulation are due to fresh random draws.

| n | ρ | Observed | Product | Soft | Blocks, η = 1 | Blocks, smaller η |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | .75 | .937 | 8.871 | 8.871 | 8.871 | 8.871 |
| 2,048 | .25 | .975 | 15.984 | 15.963 | 15.984 | 15.984 |
| 2,048 | .75 | .918 | 143.849 | 39.228 | 1.085 | 52.533 |
| 32,768 | 0 | .997 | .00003 | .00003 | .00003 | .00003 |
| 32,768 | .071251 | 1.004 | 20.794 | 20.776 | 20.780 | 20.794 |
| 32,768 | .25 | .985 | 255.983 | 50.694 | .985 | .985 |
| 32,768 | .75 | .912 | 2303.858 | 50.938 | .912 | .912 |

At n = 32,768 and ρ = .75 both block rules rejected every time. The simulation standard error is .014 for either block rule and .144 for the soft rule. At n = 2,048 and the same ρ the smaller η rejected only 63.84% of the time. Its scaled risk has simulation standard error .759. With η = 1 the rejection rate increased to 99.88% and the scaled risk has standard error .057. Plain observed data still did better here. The result near .071251 illustrates why the worst case is a local alternative. Its theoretical leading scale is $2\log n=20.794$. Finite experiments do not prove that a particular row maximizes risk.

Run `python -m experiments.block_checks` to reproduce. This study improves on the persistent bias of soft thresholding in the strong-dependence limit. It leaves a serious finite-sample problem for sparse observations.
