# Can the observations tell us when to stop trusting a model?

[Design](protocol-170.md) · [Smoother version](protocol-172.md) · [Regression test](protocol-173.md) · [Earthquake test](protocol-174.md)

In an earthquake calibration set, a high-magnitude comparison is often zero. A model can supply its expectation, but may badly misjudge the number of large earthquakes. We seek a rule that needs neither that number nor a joint distribution for all stations. Here is a proposed solution. It compares many options at once. The guarantee concerns measuring differences in risk on fixed candidates. It does not assert that the selected forecast improves both errors on a test set.

**Two ideas.** Track the amount by which we have moved away from the direct measurement. Pause a correction if the movement is too large. Continue accumulating the sizes of the actual measurements, including while paused. A pause can therefore end. Then randomize the order of the independent groups. Every group, including a rare one with a completely different covariance, gets an opportunity to be evaluated after many others. The order is part of the statistical guarantee.

## 1. Problem and procedure

Take independent vectors $Y_i$ with possibly different distributions in a common finite-dimensional Euclidean space. They are **gains**, not earthquake magnitudes. They can be whole sequences containing any number of dependent recordings. Write $H_i$ for a supplied estimate of each mean. Condition on the supplied summaries and any fixed design. The null hypothesis is just $E Y_i=H_i$ for each group. Use a positive a with $\max(\|Y_i\|,\|H_i\|)\le a$ almost surely. Put
$$
 A=n^{-1}\sum_i Y_i,\quad \theta=EA,\quad
 m_i=E\|Y_i/a\|^2,\quad m=\sum_i m_i.
$$
Under a wrong model m is defined using the **actual** outcomes. It can be much smaller than the value predicted by the model. The procedure does not know m. When the gains all have zero envelope return zero.

At group i in a random order, with a vector Z and scalar S initially zero, use the following three instructions.

1. If $\|Z\|\le r(S)$, add $(Y_i-H_i)/a$ to Z. Otherwise leave Z alone.
2. Increase S by $\|Y_i/a\|^2$ in either case.
3. At the end report $T=A-aZ/n$. Average the reports from one or more permutations chosen independently of the measurements.

Everything used in the decision to update is known **before** seeing $Y_i$. With no skips the report is the model mean. The radius is defined through a continuous increasing upper estimate of a second moment. Use $0<\eta\le1$ and choose one of two functions,
$$
 h_{\rm fixed}(v)=\log(3/\eta),\qquad
 h_{\rm adaptive}(v)=\log(12/\eta)+\log(1+v)+2\log(1+\log(1+v)).
$$
Let
$$
 u(s)=\max\{v\in[0,n]:v-\sqrt{2vh(v)}\le s\},\qquad
 r(s)=\sqrt{2u(s)h(u(s))}+\tfrac23 h(u(s)).
\tag{1}
$$
The feasible set is a closed interval containing zero. In fact h is positive, increasing in the weak sense and concave. The geometric mean of v and h is concave, so the constraint is convex. For fixed h the upper endpoint before capping at n is $s+h+\sqrt{h^2+2hs}$. Both radii are nondecreasing.

## 2. An adaptive covariance guarantee

**Theorem 1.** For any bounded sequence, even a dependent one with arbitrary model error,
$$
 \|T-A\|\le (a/n)(r(S_n)+2).
\tag{2}
$$
At the independent null, $ET=\theta$. Write $R(L)=E[(L-\theta)(L-\theta)^\top]$. For the fixed rule, even for a fixed order,
$$
 R(T)\preceq \eta R(A).
\tag{3}
$$
For the adaptive rule with a uniformly random order,
$$
 R(T)\preceq \frac{\eta}{1+m} R(A).
\tag{4}
$$
The inequality is simultaneous for every fixed linear contrast. It covers singular covariance. It continues to hold for averages of orders, without requiring independent estimates. In (4) risk includes the random order. The claim for a single random permutation is not conditional on the permutation drawn.

**Proof of movement and the covariance reduction.** The final addition to Z follows a successful check. Its norm is at most two. If no update is made, Z is zero. This proves (2) by monotonicity.

Allow a more general predictable observed share $w_i\in[0,1]$, so that Z increments by $(1-w_i)(Y_i-H_i)/a$. The hard rule above uses $w_i=1$ on a skip and zero elsewhere. Conditional on a fixed order at the null, all these increments are martingale differences. So are the terms of the error $n^{-1}\sum_i w_i(Y_i-H_i)$. Conditioning cross terms on the past before their later index, and using independence on diagonal terms, gives unbiasedness and
$$
 R(T)=n^{-2}\sum_i E[w_i^2]\operatorname{Cov}(Y_i).
\tag{5}
$$
The right side uses the *original* group identities. Averaging over orders preserves the formula for the randomized procedure. Jensen's inequality gives the upper bound for the mean of multiple reports by applying the scalar inequality in every fixed direction.

### A check at one prefix

Fix an order and a position. Let v be the sum of the $m_j$ strictly before that position. Only in this proof do we use v. Under the null, the conditional second moment of a previous Z increment is at most $m_j$, since $1-w_j$ is predictable and bounded by one. Its norm is at most two. For every $x>0$,
$$
 \Pr(\|Z\|>\sqrt{2vx}+2x/3)\le 2e^{-x},\qquad
 \Pr(S<v-\sqrt{2vx})\le e^{-x}.
\tag{6}
$$
For the first inequality use the hyperbolic cosine bound in [the earlier proof](predictable.md#3-ensuring-recovery-from-a-bad-model). Its conditional argument works with martingale differences and deterministic bounds on conditional second moments. With $0<\lambda<3/2$, the expected cosh is at most $\exp(\lambda^2v/[2(1-2\lambda/3)])$. Set $\lambda=1/(\sqrt{v/(2x)}+2/3)$ when v is positive. The second inequality follows from the lower Chernoff bound for a sum of independent terms in $[0,1]$. For example the log moment generating function of $v-S$ at $\lambda\ge0$ is at most $v(\lambda+e^{-\lambda}-1)\le v\lambda^2/2$. Both conclusions are immediate at v zero.

On the complement of the two exceptional events, setting $x=h(v)$ gives $u(S)\ge v$ and $\|Z\|\le r(S)$. Thus the probability of a skip is at most $3e^{-h(v)}$ at **this position**. There is no union over n positions and no use of a confidence bound simultaneously valid at every time. What matters in (5) is the second moment of each weight separately. The fixed case follows.

### Randomizing who comes first

For the adaptive case put
$$
 f(t)=\frac1{(1+t)(1+\log(1+t))^2}.
$$
The conditional skip probability is at most $\eta f(v)/4$. The decreasing function f is convex, for instance by differentiation, and $\int_0^\infty f(t)\,dt=1$. For each original i, let $v_i$ be the total moment preceding i in a uniform random permutation. We claim
$$
 E f(v_i)\le 4/(1+m).
\tag{7}
$$

To see this, independently mark every other group j with probability $m_j\le1$. Given the order, the number of marked groups before i has expectation $v_i$. Jensen bounds $f(v_i)$ by the expected f of this count. Conditional on the marks, among the $N$ marked groups and i the position of i is uniform. Therefore
$$
 E f(v_i)\le E\frac{\sum_{k=0}^{N} f(k)}{1+N}
 \le2E\frac1{1+N},\qquad
 E\frac1{1+N}=\int_0^1\prod_{j\ne i}(1-m_j(1-t))\,dt .
$$
For $m>3$ the integral is at most $1/(m-m_i)\le1/(m-1)$. Twice this is no more than $4/(1+m)$. For $m\le3$ use $f\le1$. This proves (7), hence (4) by (5). The proof tolerates a tiny variance concentrated in just one direction, regardless of which groups contribute to it.

### Why a fixed order can fail

For fixed $\eta$, put k independent fair unit signs in one direction first. Choose a fixed k large enough that $k>r(k)$ even if the cap n in (1) is removed. Such k exists by sublinear growth. On the all-positive path, if the check has not yet skipped, Z grows by one at each step. At some deterministic first j at or before k additions, $j>r(j)$. Choose just that many initial signs. Give the next group a fair unit sign in an orthogonal direction. Fill all later positions with deterministic unit gains predicted exactly. At the null the exceptional group contributes all the variance in its direction. Its observed share is one with probability at least $2^{-j}$. The directional variance ratio therefore stays bounded away from zero although m equals n and can grow without bound. This defeats (4) for that fixed order. It is not a lower bound for all fixed-order estimators.

## 3. How much does imperfect information cost?

**Theorem 2.** Let n and $m\le n$ grow with $m\to\infty$, and use the adaptive rule with $\log(1/\eta)=o(m)$. Put $b_m=\log((1+m)/\eta)$. At independent observations with total actual second moment at most m in normalized units, and arbitrary bounded mean predictions,
$$
 E\|T-\theta\|^2\le(2+o(1))a^2m b_m/n^2 .
\tag{8}
$$
The leading constant is necessary if the class includes the two-action signed examples below and requires (4) at every null. Even requiring only its trace version is enough for the lower bound. For fixed $\eta$ the null squared risk is at most $\eta a^2/n^2$ and the worst-case price in (8) has leading term $2a^2m\log m/n^2$.

**Proof of the upper bound.** Let $U=u(S_n)$, $x_0=\log(12/\eta)$. We have $E S_n\le m$, $E S_n^2\le m^2+m$ and $U\le S_n+\sqrt{2U h(U)}\le S_n+U/2+h(U)$. Since $h(U)\le x_0+3\log(1+U)\le x_0+C+U/4$ for an absolute C, $E U^2=O(m^2)$ and $E U=O(m)$. Concavity gives $E h(U)=O(b_m)$, so Cauchy–Schwarz in the first inequality gives $E U\le m+O(\sqrt{m b_m})$. By the derivative of h and monotonicity,
$$
 h(U)\le h(m)+3U/(1+m).
$$
Consequently $E[U h(U)]\le (1+o(1))m b_m$ and $E h(U)^2=O(b_m^2)$. Use (2), (1) and the triangle inequality in mean square with $E\|A-\theta\|^2\le a^2m/n^2$. Since $b_m\to\infty$ and $b_m=o(m)$, the leading term is (8).

**Lower bound.** In scalar units a, take one fixed baseline forecast of 7, a candidate of $7+a$ and a cutoff of 6. Conditional on a high label, place equal mass at 7 and $7+a$ under the null. A lower label has zero high gain. The high probability is $m/n$. The signed gain divided by a takes values −1, 0, 1. The supplied mean is zero. Under the alternative retain the high probability but multiply probabilities of the two signs by $1\pm\rho$, respectively favoring the positive sign, where
$$
 \rho=\sqrt{2(1-\delta)b_m/m},\qquad 0<\delta<1.
$$
For any estimator satisfying the null risk requirement, the normalized estimate $W=nT/a$ has $E_0 W^2\le \eta m/(1+m)$ and hence $\Pr_0(|W|>\epsilon m\rho)=O(\eta/(m b_m))$ at fixed $\epsilon>0$. Under the alternative the log likelihood ratio has expectation $m(\rho^2/2+O(\rho^4))$ and variance $O(m\rho^2)$ by the two logarithms $\log(1\pm\rho)$. It is at most $(1-\delta/2)b_m$ with probability tending to one. Changing measure on this event shows $\Pr_1(|W|>\epsilon m\rho)\to0$. The alternative target is $m\rho$ in these units. Taking $\epsilon,\delta$ arbitrarily small gives the lower constant. For a centered two-action vector take forecast separation $\sqrt2 a$ and project on the signed unit contrast. This construction is statistical. It does not model the physical distribution of earthquake magnitudes.

## 4. A smooth alternative

For [the practical rule](protocol-172.md) assume additionally that $V_t$ bounds the sum of normalized squared deviations $E\|(Y_j-H_j)/a\|^2$ up to each t under the null. The sequence of bounds is fixed conditional on the design and order. Use $\eta/2$ in the fixed radius. If the guard fires set $w_i=1$. Otherwise set
$$
 w_i=\min(1,\|Z\|\sqrt{\eta/(2V_{i-1})}).
$$
At zero variance use zero for Z zero and one otherwise. From predictable orthogonality $E\|Z\|^2\le V_{i-1}$. The probability of the guard is at most $\eta/2$ from (6). The other part contributes at most $\eta/2$ to $E w_i^2$. Hence (3) holds. Just before any addition, $\|Z\|\le\min(r(S),\sqrt{2V_{i-1}/\eta})$. Thus even for a wrong model the right side of (2) can use the minimum of the two final radii, with V nondecreasing. If the additional variance bound is estimated incorrectly, the deterministic movement result still holds, though the null covariance statement can fail.

This version can respond to small discrepancies even when the conservative rule always uses the model. A group envelope $b_i\ge\|Y_i\|$ yields the normalized bound $(b_i^2-\|H_i\|^2)/a^2$ if $\|H_i\|\le b_i$. A tighter bound can use the structure of absolute-error gains. The comparison of [the two bounds](protocol-172.md) is essential for attributing any improvement.

## 5. Interpretation

If the supplied summaries are random, condition on them. Independent pairs with $E(Y_i\mid H_i)=H_i$ satisfy the null conditional on the vector of summaries. With other covariates in the conditioning information require the corresponding conditional version. For an unconditional target, the risk matrix is the covariance of the average H plus the expected conditional risk at this null. Only the latter term contracts. This permits disagreement between stations. It does not validate all model-based bounds derived from individual station distributions.

The proof uses established ideas. [Martinez-Taboada and Ramdas](https://arxiv.org/abs/2409.06060) and [Chugg and Ramdas](https://arxiv.org/abs/2508.06483) give substantially broader concentration results. The [previous predictable calculation](predictable.md) uses a fixed model variance and a sequential test. [Constrained-risk inequalities](https://proceedings.mlr.press/v130/duchi21a.html) motivate the lower bound. The proposed distinction is the combination of **reactivation based on measured energy, random ordering to obtain covariance contraction in every contrast according to an unknown moment, and the matching leading price** without any moment envelope from the supplied model. The novelty of that combination needs further checking.
