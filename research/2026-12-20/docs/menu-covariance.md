# Estimating an entire menu of decisions when pairings may matter

[Design](protocol-150.md) · [Core estimator](../experiments/menu_covariance.py) · [Sorted integration](../experiments/menu_gains.py) · [Numerical checks](../experiments/menu_checks.py) · [Scalar result](block-guard.md)

When deciding which forecast to use, it matters whether **differences** between forecasts are estimated well. An estimator can have accurate individual gains and noisy differences. The same earthquake informs every comparison. Their errors can be strongly correlated.

Consider using the uncertainty of each forecast to replace its residual by one drawn from another context. Complete recombination is very efficient under independence. It can be arbitrarily biased under dependence. The [earlier test](block-guard.md) tended to ignore the observed pairing when the sample was small. Here we compute a matrix that retains as much pairing information as two covariance limits allow. We also keep a separate response to strong evidence of dependence.

**Proposed contribution.** For a fixed vector of gains, the new estimator is unbiased under independence. Its mean squared error matrix is simultaneously bounded by that of the observed mean and twice that of the full product. This protects every fixed linear contrast, including each pairwise gain difference. Under arbitrary dependence it matches the sharp leading constant for the corresponding constrained estimation problem. These claims concern gain estimation. There is no universal guarantee about the test error of the decision chosen using the estimates. The theory and priority assessment are open to independent review.

## Setup and result

Let $(X_i,U_i)$, $i=1,\ldots,n$, be independent draws from a common law P, $n\ge2$. Let $f$ be a fixed measurable function taking values in $\mathbb R^p$. Use

$$
G_{ij}=f(X_i,U_j), \quad A=\frac1n\sum_i G_{ii},\quad
B=\frac1{n^2}\sum_{ij}G_{ij},\quad D=A-B,\quad \theta=E_P f.
$$

Write $P^\times=P_X\otimes P_U$ and $\mathcal R_P(L)=E_P[(L-\theta)(L-\theta)^\top]$, including any auxiliary randomization. All matrix inequalities use the positive semidefinite order. The initial claim requires only a finite second moment at the product law.

**Theorem 1.** Suppose $P=P^\times$. With the construction below, $\beta\ge0$ and $0<\eta\le1$,

$$
E_P T=\theta,\quad
\mathcal R_P(T)\preceq\mathcal R_P(A),\qquad
\mathcal R_P(T)\preceq[1+(\beta+2\sqrt2\eta)^2]\mathcal R_P(B).
$$

In particular $\beta=3/4,\ \eta=1/(8\sqrt2)$ give the factor two. The two bounds apply together. The claim includes rank-deficient menus.

**Theorem 2.** Let $\mathcal F_n$ consist of $(f,P)$ with $\|f\|_2\le a$ everywhere and both $E_P\|f\|_2^2$ and $E_{P^\times}\|f\|_2^2$ at most $a^2\pi$, where $\pi=\pi_n\in(0,1]$. For fixed p it suffices that $n\pi/(\log n)^3\to\infty$. More generally allow $\log p=o(\log n)$ and $n\pi/[p(\log n)^3]\to\infty$. For **any fixed** $C_0>1$, among estimators knowing f that satisfy both matrix bounds with factor $C_0$ on all product laws in this class,

$$
\inf_L\sup_{\mathcal F_n}\operatorname{tr}\mathcal R_P(L)
=(2+o(1))\,a^2\pi\log n/n.
$$

Choose any fixed positive tuning constants satisfying Theorem 1 with the desired factor. Both can also tend to zero provided $\log(1/\eta)=o(\log n)$. Neither a nor π is used by the estimator. The bound concerns the Euclidean norm of the whole vector. If a is a bound on one coordinate alone it may need to be multiplied by $\sqrt p$ for the theorem to apply. A prevalence bound on actual high magnitudes alone is insufficient.

## A covariance common to two constraints

Condition on the ordered recipient list and the unordered multiset of donors, retaining multiplicities. Call this information $\mathcal L$. Under the product law the actual assignment is uniform. For the matrix calculations use each scalar observation as a column vector. Write $r_i$ and $c_j$ for averages along rows and columns, and $H_{ij}=G_{ij}-r_i-c_j+B$. Define

$$
K=\frac{\sum_{ij}H_{ij}H_{ij}^\top}{n^2(n-1)},\qquad
W=\frac{\sum_i(r_i-B)(r_i-B)^\top+\sum_j(c_j-B)(c_j-B)^\top}{2n(n-1)}.
$$

K is the conditional covariance of the average under uniform pairing, by applying the scalar permutation identity to every projection. W estimates a contribution to the risk of B. Both are determined by $\mathcal L$. The proposed covariance Q solves

$$
\max_{0\preceq Q\preceq K,\ Q\preceq\beta^2W}
\operatorname{tr}[(K+\beta^2 W)^\dagger Q].
$$

The dagger denotes a Moore–Penrose inverse. Let $S=K+\beta^2 W$. Work on its range and diagonalize $S^{-1/2}KS^{-1/2}=V\operatorname{diag}(t_i)V^\top$. The other constraint becomes diagonal with entries $1-t_i$. The unique optimum is

$$
Q=S^{1/2}V\operatorname{diag}(\min(t_i,1-t_i))V^\top S^{1/2}.
$$

For proof, each diagonal entry of the transformed variable is bounded by the corresponding minimum. All these bounds can be attained at once. At equality one of the two positive semidefinite slack matrices has a zero diagonal at each index and must vanish along that row. Thus off-diagonal entries vanish in the transformed coordinates. The kernel of S contributes nothing. There need not be a greatest lower bound in the matrix order. The chosen trace objective matters.

Use the symmetric transport on the range of K, extending by zero on its kernel,

$$
C=K^{-1/2}(K^{1/2}QK^{1/2})^{1/2}K^{-1/2}.
$$

It satisfies $CKC=Q$. Since $0\preceq Q\preceq K$, monotonicity of the matrix square root gives $0\preceq C\preceq I$. The **symmetry and Euclidean contraction** will matter even away from independence. Simply multiplying by a nonsymmetric change of coordinates need not provide this contraction.

## A second estimate for departures from independence

Choose an ordered orthonormal eigenbasis of K by a rule measurable with respect to $\mathcal L$. For each direction j of positive eigenvalue $k_j$ run the [local pairing test](block-guard.md#construction) on the projected entries using its prescribed partition and budget parameter $\eta/\sqrt p$. Set $Z_j=D_j$ on rejection and zero on acceptance, with both coordinates expressed in that basis. Put zero on null directions. Transform back to the original coordinates. Use one **fresh uniform permutation of all donors**, including the possibility of fixed points, and recompute Z as $Z'$ with the same ordered recipients and basis. This includes recomputing each block's product, variance, offset and rejection decision.

Put

$$
Y=Z-Z',\qquad d=\sqrt{2/n}\,\eta,\qquad s=\frac{1-d}{1+d},
\qquad T=B+sCD+(I-sC)Y .
$$

The independent copy centers the nonlinear correction conditionally, even when positive and negative departures have different permutation distributions. This is what lets us compare the full error matrices to the observed and product estimators. When all projections reject on the actual data and none on the independent permutation, T returns A. With no rejections T uses the linear correction with factor s. The theoretical definition uses fresh randomization. Seeded experiments fix a reproducible realization.

## Proof of Theorem 1

Given $\mathcal L$ under independence, $ED=0$ and $E DD^\top=K$. Conditional on the finer marginal lists within blocks, the scalar [integrated Bernstein bound](block-guard.md#why-the-product-guarantee-holds) applies to each projection. The basis is fixed under every such reassignment. After averaging these bounds back to $\mathcal L$ we get $E[Z_j^2\mid\mathcal L]\le\eta^2 k_j/(np)$. This uses the full discrepancy including the difference between local and global products. By Cauchy–Schwarz for the sum over at most p coordinates,

$$
E[ZZ^\top\mid\mathcal L]\preceq \eta^2K/n.
$$

The companion assignment is uniform and independent of the actual assignment conditionally on $\mathcal L$. Consequently $E[Y\mid\mathcal L]=0$ and $E[YY^\top\mid\mathcal L]\preceq d^2K$. No independence of D and Y is required.

For a fixed vector v write $\|v\|_K^2=v^\top K v$. Then $\|Cv\|_K^2=v^\top Qv\le\|v\|_K^2$. The conditional root mean square of $v^\top(T-B)$ is at most

$$
s\|Cv\|_K+d\|(I-sC)v\|_K
\le[s+d(1+s)]\|v\|_K=\|v\|_K.
$$

Both T and A have conditional mean B, so averaging and adding $\mathcal R_P(B)$ proves the first comparison and unbiasedness.

For the product comparison decompose $f(X,U)$ into its mean, centered main effects for X and U and the remaining interaction. Let M be the sum of the two main-effect covariances and J the interaction covariance. The interaction is mean zero given either argument. Orthogonality gives

$$
\mathcal R_P(A)=(M+J)/n,\quad \mathcal R_P(B)=M/n+J/n^2,\quad
E K=(n-1)J/n^2,\quad E W=M/(2n)+J/n^2.
$$

For the last formula, condition on the donor list. The recipient rows are independent copies given that list. Their sample covariance estimates the conditional covariance of a row mean, whose expectation is the X main-effect covariance plus $J/n$. For the interaction term, cross-products of two different donor draws vanish after conditioning on X and integrating them out. Transpose for the columns. This also explains the factor two in W.

In particular $EW\preceq\mathcal R_P(B)$ and $EK\preceq(n-1)\mathcal R_P(B)$. The unconditional root mean square of $s v^\top CD$ is bounded by $\beta\|v\|_{\mathcal R_P(B)}$ using the other bound on Q. That of $v^\top(I-sC)Y$ is bounded by $d(1+s)\sqrt{n-1}\|v\|_{\mathcal R_P(B)}\le2\sqrt2\eta\|v\|_{\mathcal R_P(B)}$. Add these root mean squares, square and use the conditional mean of T to add the risk of B. This proves both product requirements.
## Proof of Theorem 2

Let $a_0=a\sqrt{\pi/n}$. Write $\|\cdot\|_{L^2}$ for the root of the expected squared Euclidean norm. The argument does not assume independence of X and U. Use

$$
T-A=(I-sC)\{Z-D-Z'\},\qquad
\|T-A\|_{L^2}\le \|D-Z\|_{L^2}+\|Z'\|_{L^2}.
$$

The key step is the Euclidean contraction of $I-sC$. An arbitrary map satisfying the two covariance bounds may amplify an untested direction. The independent uniform re-pairing gives
$E\|Z'\|^2\le E\operatorname{tr} K\le a^2\pi/(n-1)$.
The second inequality drops the double centering, an orthogonal projection. Every diagonal entry satisfies the joint moment bound and every off-diagonal entry the product moment bound. Although the actual pairing can be highly atypical, its discrepancy D lies in the range of K. Indeed K is the second moment of the discrepancy over the full finite permutation distribution, whose support includes the observed assignment.

Use the same blocks as in [P149](block-guard.md). Let $B_L$ be the size-weighted mean of the within-block products, m the number of blocks and $b_-,b_+$ their extreme sizes. Put $\gamma=(n-1)/(n-m)$ and $R=D-\gamma(A-B_L)$. The proof for [the scalar diagonal correction](block-guard.md#price-without-independence) applies verbatim with squared Euclidean norms. Diagonal fractions are $1/n$ and $m/n$ respectively, so R is centered. For a block of size b, average disjoint ordered pairs over permutations to bound trace variance of its off-diagonal mean by $a^2\pi/\lfloor b/2\rfloor$, then use convexity for the mixture with the diagonal. Hence both product means have trace variance at most $3a_0^2$. It follows that

$$
\|R\|_{L^2}\le[(\gamma-1)+\sqrt3(1+\gamma)]a_0 .
$$

This bound holds in the original coordinates and therefore still controls projections chosen from the data. On any accepted eigen-coordinate the magnitude of $A-B_L$ is bounded by its test radius $q_j$ and on the rejected coordinates $D-Z$ vanishes. At zero test variance the centered block contribution is identically zero. As the basis is orthonormal,

$$
\|D-Z\|_{L^2}\le\|R\|_{L^2}+\gamma\sqrt{E\sum_j q_j^2}.
$$

Write $V_j$ and $M_j$ for the local permutation variance and maximum bound in coordinate j. The sum of the squared entries after block centering over all directions is at most the sum of the squared Euclidean norms of the original vector entries. This is a pointwise inequality, including when eigenvectors depend on the two lists. As in the scalar proof,

$$
E\sum_j V_j\le a_0^2 b_-/(b_--1),\qquad
\sum_j M_j^2\le 4pa^2 b_+^2/n^2 .
$$

A uniform upper bound $x_*$ on the exponents is obtained by satisfying

$$
2e^{-x_*}\left[1+\left(\sqrt{2(x_*+1)}
+\tfrac{b_+-1}{3}\sqrt{x_*^2+2x_*+2}\right)^2\right]\le\eta^2/(np).
$$

For example $x_*=\log(np/\eta^2)+7\log\log n$ suffices eventually under the stated growth assumptions. By the triangle inequality,

$$
\sqrt{E\sum_j q_j^2}\le
a_0\sqrt{2x_* b_-/(b_--1)}+2\sqrt p\,a b_+ x_* /(3n).
$$

The second term is $o(a_0\sqrt{\log n})$. Since $\gamma\to1$ and $x_*/\log n\to1$, adding $\|A-\theta\|_{L^2}\le a_0$ gives the claimed upper bound. All inequalities before the limits yield a finite bound by using any valid $x_*$.

For the lower bound, embed the [signed high-gain experiment](block-guard.md#matching-lower-constant) in one coordinate and set all other coordinates to zero, for instance by repeating the reference forecast. The product constraint in the first coordinate requires null risk at most $C_0 a^2\pi/n^2$. The likelihood truncation argument at $\rho^2=2(1-\delta)\log n/(n\pi)$ forces squared error at least $(2-o(1))a_0^2\log n$ in the worst case after taking $\delta\downarrow0$. This bounds the trace from below. In particular this is a worst-case cost **subject to product efficiency**. The empirical paired mean by itself needs no logarithmic penalty.

## What the risk bounds imply for selection

The squared error bound for every fixed linear combination controls comparisons such as trial j minus trial k without assuming independence of the errors. It does not directly apply to a contrast selected after looking at those errors. A weaker uniform statement does follow. The maximum absolute error over coordinates, or their convex combinations, is at most the Euclidean norm of the vector error. For the difference of two simplex weights the bound is $\sqrt2$ times that norm. For two endpoint vectors take the sum of their trace risks and apply Markov's inequality to their combined squared norm. On the event that this norm is at most e, any randomized combination whose estimated gains both exceed e improves both true risks. The deterministic average of the corresponding point forecasts does at least as well by convexity of absolute loss. See also the [objective regret bound](pairing-guard.md#what-follows-for-decisions). This implication can be weak when the high gain is very small.

The seismic tests use many correlated recordings. A sequence contributes one random representative per draw. Its weight multiplies the recipient gain, so the expected diagonal targets a weighted sequence total before normalization. Averaging such estimates over repeated draws requires no independence of their errors for a Jensen upper bound by their average risks. It does **not** transfer both matrix comparisons to averaging the comparators themselves. The assumptions would also require that the selected residual is independent of the full recipient information, including weights. Data-dependent normalization, fitted forecasts that share samples, changes in the set of stations and time shifts all limit interpretation.

## Implementation and relation to prior work

For a scalar observation y, trial q and reference r the gain is $|y-r|-|y-q|$ above a threshold and zero below it. After sorting the donors by standardized residual, every gain is constant, affine, then constant on a suffix. Compute its row average by prefix moments and its column average by adding slopes and intercepts to ranges. To get the full Gram matrix, note that between a and b,

$$
(|y-a|-|y-b|)^2=(b-a)^2-4(y-a)(b-y)
$$

and outside that interval the squared difference is $(b-a)^2$. Intersect all intervals with the threshold suffix. Each squared difference uses only three prefix moments. By polarization these quantities give every gain cross-product. This uses $O(np^2+np\log n)$ time and $O(np+p^2)$ space with bounded batches. Including the rotated block tests costs $O(np^2\log n+p^3)$ time in the straightforward implementation. No more than two estimated constituents are needed at prediction time after fitting the menu, though computing the input pool still evaluates its neural members.

The [implementation](../experiments/menu_covariance.py) uses double precision. It removes covariance eigenvalues below a relative numerical tolerance of $10^{-12}$ after scaling the matrices, then uses a joint singular value decomposition of their factors with a relative singular-value cutoff of $10^{-10}$. It also omits joint direction weights below $10^{-10}$. The theory uses exact arithmetic. The initial implementation independently truncated the covariance sum. A comparison with nearly identical candidates exceeded the residual limit of $10^{-6}$ on the first regression task. The factorization change lowered the same residual to $1.17$ times $10^{-12}$, keeping the abort limit fixed. The regression study restarted. The [change record](../results/audit/corrections.json) preserves the initial code. A second fix corrected only the units of the design-distribution gain measurement before the Japanese rotation. It preserves every earlier choice.

[Product estimators](https://arxiv.org/abs/2102.11575), [averaging under symmetries](https://arxiv.org/abs/1907.10905), [shrinkage toward a model-dependent estimate](https://pmc.ncbi.nlm.nih.gov/articles/PMC2679507/), [experimental and observational shrinkage](https://academic.oup.com/biometrics/article/79/4/2961/7585568), [maximal lower bounds](https://arxiv.org/abs/1612.05664) and [transport between covariance matrices](https://arxiv.org/abs/1712.01504) are prior art. The normalized matrix choice and transport here are applications of these established ideas. The distinctive proposed result is the combination of two simultaneous matrix limits with a centered test correction and sharp adaptation under arbitrary dependence for this product estimation problem. No claim of bibliographic priority follows from a search.
