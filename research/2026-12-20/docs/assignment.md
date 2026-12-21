# How much information does reassigning observed labels save?

[Method](protocol-159.md) · [Nonseismic test](protocol-160.md) · [Earthquakes](protocol-161.md)

**Question.** Suppose we are comparing many point forecasts of earthquake magnitude and there are almost no large earthquakes in the calibration set. Our model may be wrong about how often large events occur, but it may know which observations are relatively more likely to be large. Can we use just that part of the model? Can we quantify the gain from one more step of computation?

Our estimator averages actual gains over assignments of the **same labels** to the **same inputs**. It starts with the observed assignment and repeatedly considers a random matching of rows. In each pair it chooses which of two assignments to use with the probabilities implied by the model. No hidden test label, prediction made at a later time or extra recording is needed at inference.

The starting point is a [known conditional-permutation transition](https://arxiv.org/abs/1807.05405). Our proposed result concerns estimation with this transition. A calculation on **two records**, independent of panel size, approximates the full covariance of a long-run estimate. The error bound is uniform over the number of averaging steps. The argument only requires a gap for one-record interactions, even though the full assignment process preserves many quantities. The proofs below need independent review.

## 1. Model

Let independent identically distributed observations $Z_i=(X_i,Y_i)$, $1\le i\le n$ with $n\ge2$, have joint law P with density

$$
p(x,y)=a(x)b(y)f(x,y).
$$

Here the reference measure is a fixed product measure, $f>0$ is known, and a and b are unrestricted nuisance factors making p a probability density. Discrete labels and positive mass at ties are allowed. Think of X as the information needed to compute a collection of fixed forecasts and f as their supplied compatibility with each observed label. Positive row and column rescalings of f describe exactly the same model. An unknown change in the frequency of the labels alone fits in b. A model that has the wrong relative odds across inputs can violate the assumption badly.

Let G be a square-integrable vector on one observation. Its mean is the target. An example is the vector of gains in absolute error compared to one reference, followed by those gains multiplied by the indicator $1\{Y\ge u\}$. The latter is an **unconditional numerator**. Pooling over the actual high labels fixes the denominator for any assignment with equal row weights. If none are present the numerator is zero in every state. Assessing a chosen forecast requires a separate test set.

Conditional on the ordered inputs and the unordered multiset of labels, the probability of assigning the label tokens by permutation $\sigma$ is proportional to

$$
\prod_i f(X_i,Y_{\sigma(i)}).
$$

Both marginal factors cancel. Repeated tokens can be distinguished or counted with their equal multiplicities. Writing $A=n^{-1}\sum_i G(Z_i)$, the exact conditional mean C of A given these margins averages over this law. It involves permanents in general. In finite positive tables C is minimum variance among estimators unbiased at every a and b. Indeed, the two marginal count vectors are sufficient and complete. After multiplying by the common normalizer to power n, zero expectation for every positive a,b is a polynomial identity. Each feasible pair of margins gives a different monomial with a positive coefficient times the conditional mean of the statistic. Every such mean must vanish. Symmetrizing over the order of the input rows leaves the same C for an additive sample average.

## 2. One trajectory

Set $Z^{(0)}=Z$. At each step choose a new uniform matching of $\lfloor n/2\rfloor$ disjoint pairs. An odd row left over is uniform. For a pair $z=(x,y),w=(u,v)$ let $z'=(x,v),w'=(u,y)$. Swap their labels with probability

$$
s(z,w)=\frac{f(x,v)f(u,y)}{f(x,y)f(u,v)+f(x,v)f(u,y)}.
$$

Make these choices independently across pairs conditional on the matching and the current state. Record $A_j=A(Z^{(j)})$. For a budget of L states, return $B_L=L^{-1}\sum_{j=0}^{L-1}A_j$. The observed assignment is a draw from exactly the conditional law needed for stationarity under the model. Discarding the first part of the trajectory does not improve stationarity.

For each fixed matching, the transition operator is conditional expectation given all inputs, the unordered labels within each pair and the leftover row. This is an orthogonal projection in $L^2(P^n)$. Hence the average transition M is a positive self-adjoint contraction. Positivity here means nonnegative quadratic form. Products of different projections need not share this property. We use fresh independent matchings and the average operator at every step.

**Theorem 1.** For every finite L, $B_L$ is unbiased and its error covariance decreases in positive semidefinite order with L, from that of A to that of C. The matrix

$$
W_L=\frac1L\sum_{j=0}^{L-1}(A_j-B_L)(A_j-B_L)^\top
$$

has expectation $\operatorname{Cov}(A)-\operatorname{Cov}(B_L)$. These statements hold conditionally on the margins as well, with conditional target C. They also hold for independent rows with fixed inputs and recipient weights when the label assignment has the displayed conditional law. This conditional version requires only stationarity for the given margins.

**Proof.** For any centered scalar contrast of A, stationarity gives lag-j covariance $\langle A,M^j A\rangle$. Integrate the polynomial

$$
\psi_L(t)=\frac{L+2\sum_{j=1}^{L-1}(L-j)t^j}{L^2}
$$

against its spectral measure on $[0,1]$ to obtain the variance of the average. This polynomial is $E t^{|U-V|}$ for independent uniforms on $1,\dots,L$. For fixed positive d the survival probability of this distance is $(L-d)_+(L-d+1)_+/L^2$, nondecreasing with L. Thus $\psi_L$ decreases to the indicator of $t=1$. With positive compatibilities, all transpositions have positive probability while other pairs keep their labels. The only invariants on a given orbit are constants. This identifies the limiting covariance. The formula for $E W_L$ follows by expanding the sum of squares and using stationarity of each $A_j$. It holds even with dependent successive states. This is an unbiased diagnostic under the model and can be very misleading under misspecification.

For every convex loss of the estimated vector, Jensen's inequality also bounds its expectation by the corresponding expected loss for A. This argument does not compare the quality of the decisions selected from two noisy tables by a nonlinear search.

## 3. A two-record calculation for every sample size

We now use the iid model and equal weights on rows. Work with an arbitrary scalar linear contrast g of G, centered by its population mean. Write $g=g_++g_-$ by orthogonal projection onto the closed span of functions of X plus functions of Y. Thus $E(g_-\mid X)=E(g_-\mid Y)=0$. Additive components are invariant under reassignment. In finite tables the additive subspace is exactly the tangent space for changes in the two nuisance factors. The projection gives the ordinary information bound for estimating the mean in that model. The argument below also gives a direct lower bound by orthogonality without relying on asymptotic regularity theory.

Let $J_n g=n^{-1/2}\sum_i g(Z_i)$, an isometry on centered functions. Define

$$
\Delta g(z,w)=g(z)+g(w)-g(z')-g(w'),\quad
D_g=s(z,w)\Delta g(z,w),\quad
Hg(z)=E[D_g(z,W)\mid z]
$$

where W is one independent record. Only two records are involved. For n=2, $H=J_2^*(I-M_2)J_2$. This follows by expanding the inner product and using symmetry of the pair. Consequently $0\preceq H\preceq I$, it vanishes on the additive subspace and preserves its orthogonal complement. Write $\beta=2\lfloor n/2\rfloor/n$ and $K=I-\beta H$.

For the uniform bound, assume $\langle v,Hv\rangle\ge\gamma\|v\|^2$ on the interaction subspace for some $\gamma>0$. No dimension or minimum cell probability appears in the calculation once this condition is given. A small gap makes the bound weak.

**Theorem 2.** For every n and L as above,

$$
\left| n\operatorname{Var}(B_L(g))-\|g_+\|^2-
\langle g_-,\psi_L(K)g_-\rangle\right|
\le \frac{\|g_-\|^2}{\gamma(n-1)}.
$$

In particular, simultaneously for every contrast,

$$
0\le n\operatorname{Var}(B_L(g))-\|g_+\|^2
\le
\min\left(1,\frac{2}{\beta\gamma L}+\frac1{\gamma(n-1)}\right)\|g_-\|^2 .
$$

The whole-panel Markov chain can have a complicated spectrum. The approximation uses a one-record operator and does not require a mixing-time assertion for that chain.


### Proof of Theorem 2

**Projection of one step.** For each pair let $R_g(z,w)=D_g(z,w)-Hg(z)-Hg(w)$. The mean of D is zero by the swap identity, so the conditional mean of R given either argument is zero. The probability of any one pair being matched is $\beta/(n-1)$. With $J=J_n$,

$$
M J g=J K g+E g,\qquad
E g=-\frac{\beta}{\sqrt n(n-1)}\sum_{i<j}R_g(Z_i,Z_j).
$$

Here E is a linear operator, orthogonal in its range to every one-record sum. In particular $J^*E=0$. Distinct summands involving R are uncorrelated, including two pairs that share an index. This uses the zero conditional means and independent observations.

Since the transition for two records is an orthogonal projection,

$$
E_P[D_g^2]=2\langle g,Hg\rangle,\qquad
\|E g\|^2=\frac{\beta^2}{n-1}\langle g,H(I-H)g\rangle .
$$

In the first formula the expectation is over two independent observations. The second formula subtracts the two first-order projections of D and counts pairs. In particular

$$
\|E g\|^2\le\frac{\beta}{n-1}\langle g,(I-K)g\rangle.
$$

**Accumulated error over all lags.** On the interaction subspace $0\preceq K\preceq\rho I$ with $\rho=1-\beta\gamma<1$. For v in that subspace, Cauchy–Schwarz gives

$$
\begin{aligned}
\left(\sum_{a\ge0}\|E K^a v\|\right)^2
&\le \frac{\beta}{(n-1)(1-\rho)}
  \sum_{a\ge0}\rho^{-a}\langle K^a v,(I-K)K^a v\rangle\\
&\le \frac{\|v\|^2}{\gamma(n-1)} .
\end{aligned}
$$

Indeed on each spectral value $x\le\rho$ the last sum has multiplier $(1-x)/(1-x^2/\rho)\le1$. For $\rho=0$ only the first term is needed.

To see why this error is of order $1/n$ instead of $1/\sqrt n$, expand the coupling twice. Put $F_j=J^*M^jJ-K^j$. Then $F_0=F_1=0$ and

$$
 F_j=\sum_{a,b\ge0,\ a+b\le j-2}
 K^a E^* M^{j-2-a-b}E K^b.
$$

For example expand $M^jJ=JK^j+\sum_{b<j} M^{j-1-b} E K^b$, multiply by $J^*$ and expand the adjoint factor once more. Terms with $J^*E$ vanish. Contractivity of M and the accumulated bound imply $|\langle v,F_jv\rangle|\le\|v\|^2/[\gamma(n-1)]$ **for every j**. The coefficients of $\psi_L$ are nonnegative and sum to one. Taking their weighted average gives the first inequality of Theorem 2. On the additive component the calculation is exact, with zero cross terms by self-adjointness.

For the second inequality use $\psi_L(x)\le 2/[L(1-x)]$ on $[0,1)$ and also $\psi_L(x)\le1$. Nonnegativity follows from orthogonality to the invariant additive part. This completes the proof.

### A sufficient overlap condition

Let $\mu,\nu$ be the two marginals of P. Suppose the density $r=dP/d(\mu\otimes\nu)$ lies between $0<c\le C_0<\infty$. Then one can take

$$
\gamma=c^2/(2C_0).
$$

To verify, the swap probability uses the same ratios for r as for f. With $a=r(x,y)r(u,v)$ and $b=r(x,v)r(u,y)$, $as=ab/(a+b)\ge c^2/2$. For reference product expectation over two pairs write $E_0$. Symmetry of swapping gives

$$
\langle g,Hg\rangle
=\tfrac14 E_P[s(\Delta g)^2]
\ge\tfrac{c^2}{8}E_0[(\Delta g)^2]
=\tfrac{c^2}{2}\inf_{u,v} E_{\mu\otimes\nu}(g-u(X)-v(Y))^2 .
$$

The last equality is the rectangular-difference identity after removing the row and column means. The infimum is at least the corresponding P distance divided by $C_0$. This proves the assertion. For a product law $H$ equals one half times the projection onto interactions, so the constant is attained there.

### What this guarantees and what it costs

* Taking $L\to\infty$ in Theorem 2 shows that the normalized variance of the exact conditional expectation C differs from the additive projection bound by at most $\|g_-\|^2/[\gamma(n-1)]$. In finite tables its unbiased optimality is exact at each n. For finite positive supports, varying the two factors along bounded additive scores also proves that every unbiased finite-variance estimator has variance at least $\|g_+\|^2/n$. Differentiate its expectation along each such score and apply Cauchy–Schwarz in the direction of $g_+$.
* By conditional unbiasedness, $E(B_L-C)^2$ is the difference of variances. At a fixed positive gap the bound implies mean-square first-order equivalence to C when $L\to\infty$ as $n\to\infty$. Taking $L=\lceil\log n\rceil$ uses $O(n\log n)$ compatibility lookups and the same order of gain evaluations at fixed output dimension. A constant L leaves a generally nonzero term. Even in a product population the one-row interaction mode has value $1-\beta/2$.
* For small overlap, using the exact spectrum of the two-record operator can be much more informative than the worst gap. If a nonadditive direction has an eigenvalue of H near zero, a short trajectory can remove almost no noise in that direction. Structural zeros can split the conditional distribution into disconnected components. Positivity was used to identify the limit.
* No minimum appearance rate of a high label enters the **absolute** variance inequality. A contrast whose variance vanishes may also have vanishing useful signal. This result by itself provides no relative accuracy guarantee for a tiny conditional effect.

## 4. If the supplied compatibilities are wrong

There is a bias guarantee that does not grow with L. Let P now denote any actual iid law and Q any law satisfying the model for f, with $D_{\rm KL}(P\|Q)<\infty$. For a fixed additive approximation write $h=g-u(X)-v(Y)$ and suppose its range has length d on the support of Q. Then

$$
|E_P B_L(g)-E_P g|\le d\sqrt{2D_{\rm KL}(P\|Q)}.
$$

The additive part cancels on every path. For h under Q, each state average centered at its expectation has log moment generating function at most $\lambda^2d^2/(8n)$ by the bounded-variable inequality. Jensen gives the same bound for the average of the states. Changing the law of the starting sample costs KL divergence $nD_{\rm KL}(P\|Q)$ because the subsequent transition is the same. The entropy inequality in both directions and optimization over $\lambda$ give a mean shift at most $d\sqrt{D_{\rm KL}(P\|Q)/2}$, both for the trajectory average and the observed mean. Add these bounds. One can minimize the right side over the two nuisance factors and the additive approximation.

The direction of bias can matter more than its absolute scale. With X and Y uniform signs marginally, $E XY=\delta>0$ and $f=1$, consider $g=XY$. The limiting conditional average is $\bar X\bar Y$. Its expectation is $\delta/n$ and the bias relative to the target is $-(1-1/n)\delta$. In a long run it can appear very stable and be wrong. In contrast, if $f(x,y)\propto1+\delta xy$, changing either marginal by multiplication alone preserves the model.


## 5. What happens if there is no large event?

No method based only on rearranging labels can manufacture a high-label observation. For the main test, with a zero table of high gains, the original selector uses its ordinary-gain fallback. The additional comparison asks a narrower question. **Where would a single inserted high label be assigned, if we held the inputs fixed?**

Index tokens j by their original labels $y_j$. Let Z be the sum of the unnormalized weights of all token permutations, and $Z_j(e)$ the corresponding sum after replacing token j by a hypothetical e. Let $C_j(e)$ be the expected gain of the recipient of that replaced token under the new assignment law. Include any fixed recipient weights in its gain. At a visited assignment put

$$
d_j(e)=\left(\sum_k f(X_k,e)/f(X_k,y_j)\right)^{-1},\quad
v_{ij}(e)=d_j(e) f(X_i,e)/f(X_i,y_j).
$$

Use $v_{ij}$ only for the row i currently holding token j. For any fixed e, multiplying the unnormalized probability of a permutation by this ratio replaces the single factor for that token. Consequently, conditional on the original margins,

$$
E\left[\sum_i v_{i,\sigma(i)}(e)\,G(X_i,e)\right]
= \sum_j d_j(e)\frac{Z_j(e)}{Z} C_j(e).
$$

The weights are nonnegative and independent of the candidate action. Each ratio is bounded by one after normalization and unchanged by a row or column rescaling of f. The target is proportional to a mixture of conditional assignments with **one** replacement. The common scale cancels from the product criterion for choosing a decision. The estimate uses an average along the original stationary path. It can be noisy at a short length. No assertion of accuracy for other magnitudes, or for the unknown number of future high labels, follows.

If positive density at a chosen point has no physical interpretation, the insertion must be read as a stress test. With a continuous label, pointwise densities require a specified version. We use a fixed histogram lookup and the exact requested value of the inserted label. A distribution over unseen extremes is not identified from a calibration set with no observations of them.

## 6. Scope in the application

The first result applies to fixed observations conditional on their margins with the stated assignment probabilities. The spectral approximation adds identical sampling and a common gain function per observation. It can include a recipient weight as a function of the input if that function is fixed before drawing the rows. Normalizing a random sum of such weights, selecting records, changing calibration policy and refitting the candidates can change these conclusions.

For an earthquake sequence containing many strongly dependent recordings, a randomly chosen representative keeps dependence within that recording and removes duplicate evidence from the same sequence in one assignment. When chosen with probability proportional to its fixed weight, giving the representative the total weight in its sequence recovers the initial gain table **in expectation**. The assignments for two different draws can be correlated. A separate covariance improvement for each draw need not imply the same improvement for their average relative to a table using all the rows. We report the two comparisons separately.

Even if each fixed contrast is estimated more accurately, its error after selection, high-label forecast loss, false threshold crossings and population drift require separate evaluation. The bound does not certify a decision chosen after searching the menu. All labels are used for fitting or retrospective measurement only. Each evaluated forecast is a function of one available station prefix.

## 7. Prior art and the narrow claim to check

[Factorizable joint shift](https://arxiv.org/abs/2203.02902) and [Tasche's analysis](https://arxiv.org/abs/2207.14514) already study changes affecting the two marginal factors. The key statistical assumption is an odds-ratio model. The cancellation of the marginal factors is elementary. Identifying the new joint distribution from **unlabeled** data is a different problem. We have the observed labels.

[Berrett, Wang, Barber and Samworth](https://arxiv.org/abs/1807.05405) give the random-pair conditional permutation algorithm. [Chen, Dobriban and Lee](https://arxiv.org/abs/1907.10905) analyze orbit averaging and variance reduction under invariance. [Berg, Zhu and Clayton](https://arxiv.org/abs/1912.06926) and [Robert and Roberts](https://arxiv.org/abs/2101.01011) discuss improved MCMC estimates and conditioning. We make no originality claim about these transitions, averaging, sufficiency, the spectral formula for the variance of a stationary mean or the Jensen argument.

[Harchaoui, Liu and Pal](https://arxiv.org/abs/2011.08963) study a permanent-based assignment and asymptotics via chaos expansions in the discrete Schrödinger bridge problem. The sampling model for the two sets there differs from the paired sample here. [Gonzalez-Sanz, Loubes and Niles-Weed](https://arxiv.org/abs/2207.07427) study fluctuations of entropy-regularized transport including the plan. The exact distribution of permutations and the matrix obtained by scaling rows and columns do not agree in general. For two rows with diagonal entries 3 and off-diagonal 1, a given token stays on the diagonal with probability 9/10 under the assignment law and 3/4 in the scaled plan. We compare both.

[Caputo](https://arxiv.org/abs/0807.3415) analyzes spectral gaps for binary collision processes. [Mischler and Mouhot](https://arxiv.org/abs/1001.2994) develop bounds uniform in time for propagation of chaos. The question to check against this literature is the explicit, uniform-in-L, finite-n covariance approximation of Theorem 2 for a stationary **parallel random matching** and a general positive compatibility. It uses the pair compression, the exact norm of its component outside additive sample sums and a second expansion. We have not established priority. The proposed [protection against incorrect odds](protocol-162.md) is a separate contribution.
