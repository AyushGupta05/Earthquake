# Near-optimal switching and recovery from a wrong model

[Question](protocol-190.md) · [Exact covariance price](resolvent.md) · [Recovery bound without a test](power-recovery.md)

**The exact optimum can be dangerous.** If we insist on the earliest possible full switch at a fixed covariance budget, a correctly specified binary experiment forces almost zero use of the data when *all* measurements contradict the model in the opposite direction. That is true of every optimum in the stated class. Allowing a vanishing relative increase in the required evidence removes this obstruction. We propose a single estimator attaining both leading constants, and show why simply combining our two earlier rules can fail.

The results concern an estimated mean vector. For the earthquake study its entries are differences of forecast losses, before using the estimates to select a forecast. They do not imply lower error for that selected forecast.

## 1. A sharp tradeoff with a discontinuity

Use the [independent-group experiment](resolvent.md#1-result) with n groups, $k=n-1\ge1$, and one local nonnegative test factor $L_i$ per group. The supplied mean vectors $H_i$ are fixed. We observe $Y_i$ with a **fixed**, known envelope $b>0$ on $\|Y_i-H_i\|$. Write
$$
 X_i=(Y_i-H_i)/b,\quad D=\sum_i X_i,\quad R=\sum_i\|X_i\|^2,\quad
 A=n^{-1}\sum_iY_i,\quad \theta=EA.
$$
All randomness within a group can be dependent. For an estimator $T=n^{-1}\sum_i[H_i+W_i(Y_i-H_i)]$, weights in $[0,1]$ may use the data from other groups but must omit their own. A full switch at level B requires $W_i=1$ whenever $\prod_{j\ne i} L_j\ge B$.

A correct model means $EY_i=H_i$ and $EL_i\le1$ for each i. Insist on unbiasedness and
$$
 \operatorname{Cov}(T)\preceq\eta\operatorname{Cov}(A)
 \tag{1}
$$
at every correct model. We use $0<\eta<1$, $l=\log(1/\eta)$, and denote by $B_k(\eta)$ the smallest feasible B. By [P186](resolvent.md), $F_k(B_k(\eta))=1/\eta$ where
$$
 F_k(z)=(k+1)^{-1}\sum_{s=0}^k z^{s/k}.
$$

**Proposed result.** In the regime $l\to\infty,\ l=o(M),\ M\le n$:

* Exact full switching at $B_k(\eta)$ forces a worst-case squared error of at least $(1-o(1))b^2$ among wrong models with $ER\le n$.
* For **any** slack sequence $0<\delta<1$ tending to zero with $\log(1/\delta)=o(l)$, the procedure below satisfies (1) and switches fully at $B_k((1-\delta)\eta)\le B_k(\eta)/(1-\delta)^2$. Without knowing M, under arbitrary means and arbitrary test factors it achieves
$$
 \sup_{ER\le M} E\|T-\theta\|^2
 \le (2+o(1))\,b^2Ml/n^2.
 \tag{2}
$$
The supremum allows independent groups with the envelope but no validity assumptions on the supplied means or tests. Both the switching ratio one in the limit and the risk constant two are best possible. For example $\delta=1/(1+l)$ works. We do not claim this is the smallest possible slack rate.

To check the threshold ratio, the derivative of $\log F_k(e^t)$ is a tilted average of $s/k$ and belongs to $[1/2,1]$ for $t\ge0$. The lower bound for (2) is the [masked-sign change of measure](power-recovery.md#matching-lower-bound) at $\beta=0$, with uninformative factors one. It applies even without a switching requirement.

### What exact optimality forces

For fixed $B>1$ use the binary lower example of P186 with $p=B^{-1/k}$, $Y_i=bY_i'$ for independent Bernoulli variables $Y_i'$ with mean p, $H_i=bp$ and $L_i=Y_i'/p$. Average any rule over permutations and its randomization. Write f for the resulting symmetric weight on k other bits. With $C=1/F_k(B)$ and $f_*$ the optimal weight, the [Dirichlet inner product](resolvent.md#3-why-no-other-omitted-group-weight-can-switch-sooner) gives
$$
 \mathcal E(f)=C+\mathcal E(f-f_*).
$$
Indeed the mixed term is proportional to $(f-f_*)(\mathbf 1)=0$. At the all-failure input $f_*(\mathbf 0)=C/(k+1)$. More sharply, on the experiment of **n** bits the variance ratio for the difference of estimators, $\mathcal E(f-f_*)$, includes the nonnegative term $np(1-p)^{n-1}(f(\mathbf 0)-C/n)^2$ from all failures. Thus if (1) holds,
$$
 f(\mathbf0)\le C/n+\sqrt{\frac{\eta-C}{np(1-p)^{n-1}}}.
 \tag{3}
$$
Under the deterministic wrong model with the same inputs and all bits zero, the original estimator's expected value is $bp(1-f(\mathbf0))$. This follows directly by averaging its weights at zero. Its squared risk is at least the square of that expectation. At the exact level $C=\eta$, $p\to1$ since $\log B_k(\eta)\le2l=o(n)$. This proves the first claim, including for randomized asymmetric rules. The target is the mean under the alternative, with the same supplied model and observable maps. The estimator cannot be given an oracle saying whether the model is correct.

## 2. A modification at large intermediate products

Set $\gamma=(1-\delta)\eta$, $B=B_k(\gamma)$, $t=\log B$. For a finite list of factors define
$$
 P(u)=\prod_j(1-u+uL_j),\qquad
 h(x)=\begin{cases}x&0\le x\le B,\\B(1+\log(x/B))&x>B,\end{cases}
 \quad V=\int_0^1h(P(u))\,du,\quad W=\min(1,\gamma V).
 \tag{4}
$$
Subscript $-i$ means recomputation after omission of i. Use the same B for lists of length n and $n-1$. The full list is only an analytical device.

**Exact allocated price.** On a deleted list, this modification satisfies $\mathcal E(W_{-i})\le\gamma$ and still switches at B. For the switch, Jensen gives $P(u)\ge(1-u+u B^{1/k})^k$ whenever $P(1)\ge B$. This lower bound stays at or below B, where h is unchanged. Thus $V\ge F_k(B)=1/\gamma$.

For the variance argument put $G=\int_0^1P(u)\,du$. On replacing any single group, the changes of V and G have the same sign and $|\Delta V|\le|\Delta G|$. This uses **one test** and monotonicity in its one changed factor for every u. Also $0\le V\le G$. Therefore for factors with mean one the [same energy argument](resolvent.md#2-why-the-formula-protects-covariance) gives
$$
 \mathcal E(W)\le\gamma\mathcal D(W,G)=\gamma E[W P(1)]\le\gamma
$$
on a list of k factors. The bounded-weight approximation of P186 handles means below one. The binary lower example achieves equality because no intermediate product ever exceeds B.

## 3. A deterministic deletion inequality

The main difficulty is that removing a group changes the weight on that group's measurement. A bound on the magnitude of the common weight alone would miss this effect.

For any finite list of nonnegative factors, even if they are unrelated to the measurements, let $r_i=V_{-i}/V$. Then
$$
 \boxed{\displaystyle \sum_i d(r_i)\le 1+\max\{1,\log B\}=:a,\qquad
 d(r)=\frac{(1-r)^2}{2\max(1,r)}.}
 \tag{5}
$$
The denominator V is positive because $P(0)=1$. The bound is independent of list length and factor range. The same inequality holds for the ratios of clipped weights. Clipping moves each ratio towards one.

**Proof.** The function d is convex, with minimum zero at one. For $x,z>0$ put $\nu(x)=xh'(x)/h(x)$ and $\phi(r)=r-1-\log r$. We claim
$$
 d\left(\frac{h(x/z)}{h(x)}\right)\le \nu(x)\phi(1/z).
 \tag{6}
$$
If $x\le B$, the ratio is between one and $1/z$, and $d\le\phi$ by integration of $\phi'$. Otherwise write $q=\log(x/B)>0$, $s=\log z$, so $\nu=1/(1+q)$. For $s\le q$ the ratio is $1-s/(1+q)$. For $s\le0$ use $e^{-s}-1+s\ge s^2/2$. For $0\le s\le q$ use $e^{-s}-1+s\ge s^2/[2(1+s)]$, obtained by integrating $1-e^{-v}\ge v/(1+v)$. For $s>q$ the ratio is $r=e^{q-s}/(1+q)$. At $s=q$ the inequality already holds. The derivative of $(1+q)d(r)$ with respect to s is $(1-r)e^{q-s}\le 1-e^{-s}$ because $r\ge e^{-s}$. This proves (6).

Average (6) with density $h(P(u))/V$, using $x=P(u)$ and $z=1-u+u L_i$. This averages the input of d to $r_i$. The identity
$$
 \sum_i\phi(1/z_i)=\log P(u)-u P'(u)/P(u)
$$
holds in the interior. Jensen and integration by parts give
$$
 \sum_i d(r_i)
 \le \frac{\int_0^1 P h'(P)\log P\,du-\int_0^1 u (h(P))'\,du}{V}
 \le \max\{1,\log B\}+1-\frac{h(P(1))}{V}.
$$
Here $\nu(P)\log P\le\max\{1,\log B\}$, also for $P>B$ by the logarithmic continuation. A zero at the right endpoint is harmless since $P\log P$ has a continuous limit and $h(P)$ is continuously differentiable. This proves (5).

A useful consequence, for arbitrary $\|X_i\|\le1$, is
$$
 \sum_i\|X_i\||W_{-i}-W|
 \le W\left(\sqrt{2aR}+2a\right).
 \tag{7}
$$
Indeed take the clipped ratios in (5) and write $J=\sum_i\|X_i\||1-r_i|$. Cauchy–Schwarz gives $J^2\le 2a\sum_i\|X_i\|^2\max(1,r_i)\le2a(R+J)$. Solve the quadratic inequality. Retaining the factor W in (7) matters for the leading constant.
## 4. Adding a test of the actual discrepancy

Let $\xi=\delta\eta$. Apply the [P182 guard](power-recovery.md#the-rule) with that budget, $\beta=0$ and no smooth share. Explicitly, put
$$
 h_0=\log(2048/\xi),\quad g(v)=h_0+\log(1+v),
 \quad U(s)-\sqrt{2U(s)g(U(s))}=s,
$$
using the largest nonnegative root. Write
$$
 r(s)=\sqrt{2U(s)h_0}+2h_0/3,\qquad
 p(d,s)=\left[\frac{\|d\|-r(s)-2}{\sqrt{U(s)}}\right]_0^1,\qquad
 W_i=\max\{W_{-i},p(D-X_i,R-\|X_i\|^2)\}.
$$
Here $W_{-i}$ is the response in (4). The estimate uses $W_i$ on the residual of group i. One may implement all deleted quantities from sums on either side of that group.

**Correct model.** By the [guard calculation](power-recovery.md#correct-means) the second moment plus sum of conditional variances of the guard on each deleted list is at most $\xi$. The maximum of two scalars contracts Euclidean distance between input pairs and its square is at most the sum of their squares. Adding $\gamma+\xi=\eta$ proves (1) by the [product-space lemma](leave-out.md). Omission gives unbiasedness. The test can always force a full switch as before.

**Arbitrary misspecification.** For comparison only put $V_0=\max\{W,p(D,R)\}$, and write $U=U(R)$. We have
$$
 \frac n b\|T-A\|
 \le (1-V_0)\|D\|+\sum_i\|X_i\|\,|W_i-V_0|.
$$
If $\|D\|>r(R)+2+\sqrt U$, the first term vanishes. In all cases it is at most $(1-W)(r(R)+2+\sqrt U)$. For the second, apply (7) and the [guard movement bound](power-recovery.md#movement-under-arbitrary-errors). Consequently
$$
 \boxed{\displaystyle
 \frac n b\|T-A\|\le
 \max\left\{r(R)+2+\sqrt U,\ \sqrt{2aR}+2a\right\}
 +5R/\sqrt{U-3}.}
 \tag{8}
$$
In particular the two possible leading square roots enter a **maximum**. Adding both at full size could double the leading bound for the norm.

For the asymptotic claim, $l\le t\le l+\log(1/(1-\delta))+O(\log(2+l))$ follows from $F_k(e^t)\ge(e^t-1)/t$ and the initial bound $t\le 2\log(1/\gamma)$. Hence $a=(1+o(1))l$ and $h_0=(1+o(1))l$. The [same upper-root argument](power-recovery.md#movement-under-arbitrary-errors) gives $EU\le(1+o(1))M$ uniformly. Since $U\ge R$ and $U\ge2h_0$, (8) is at most $\sqrt{2U\max(a,h_0)}+O(l+\sqrt U)$ for large l. The expectation of its square is at most $(2+o(1))Ml$. The direct measurement has mean square error at most $b^2M/n^2$. The triangle inequality in mean square proves (2). The deterministic statement (8) does not need independence.

## 5. Why modifying intermediate products matters

Consider the seemingly simpler rule that combines the same guard with $\min(1,\gamma G_{-i})$, using **unmodified** products. This also satisfies (1) and the same full-switch condition. Here is a sequence for which it fails (2) by an arbitrarily large factor. The factors stay between one half and three halves.

Use $l=\sqrt{\log n}$ and $\delta=1/(1+l)$. Choose signs $\sigma_i$ with average d nearest to the positive solution of
$$
 \gamma\,2\sqrt{2\pi/n}\ e^{nd^2/2}=1/2.
$$
Thus $nd^2\sim\log n$ and rounding to feasible counts changes the expression by $1+o(1)$. Fix the design constants $\sigma_i,d$. Observe signs $Z_i$ with $X_i=Z_i(1-\sigma_i d)/(1+d)$ and $L_i=1+Z_i/2$. Set $b=1,H_i=0$. Independent fair signs define a valid null. For the wrong model take $Z_i=\sigma_i$ deterministically. This preserves independence and the envelope, and gives $D=\theta=0$, $R=n(1-d)/(1+d)$. Every omitted discrepancy guard is zero.

For the full panel, with $v=u/2$, the log product per observation is
$$
 f(v)=\frac{1+d}{2}\log(1+v)+\frac{1-d}{2}\log(1-v),
 \qquad f'(v)=\frac{d-v}{1-v^2},\qquad 0\le v\le 1/2.
$$
It peaks at d. There $f(d)=d^2/2+O(d^4)$ with $nd^4=o(1)$. Integrating the derivative gives $f(v)-f(d)\le-(v-d)^2/2$. In coordinates $z=\sqrt n(v-d)$ the interval tends to the real line, the normalized integrand converges to $e^{-z^2/2}$, and the same Gaussian dominates it and controls its moments. Thus $\gamma G\to1/2$. Under the normalized integrand $E|v-d|=O(n^{-1/2})=o(d)$. For either sign the ratio $G_{-i}/G$ is the expectation of $1/(1+\sigma_i v)$, or $1-\sigma_i d+o(d)$. There is no clipping for large n.

Multiplying by $X_i=(\sigma_i-d)/(1+d)$ and summing shows $T=-(1/2+o(1))d$. The squared error is asymptotic to $\log n/(4n)$, exceeding the target $2l/n$ by an unbounded factor. The direct mean is exactly right on these alternatives. The data can be misleading through the **weights alone** despite zero total residual. The logarithmic continuation in (4) removes the extra $\log n$ term from the deterministic bound.

## 6. Several tests and practical limitations

One way to combine many tests is to use a fixed probability mixture of the **clipped weights** in (4), with each test given the same $\gamma$. Jensen bounds the combined energy by the same budget. Bound (7) still holds, with W the corresponding mixture of full-panel weights, by the triangle inequality and linearity in W. A fixed integral over tests works by the same proof under measurability. The result for full switching applies when almost every test passes its own threshold. An individual test can have little influence when its prior mass is small.

A second option is to form a fixed convex combination of tests within each group and treat the result as one local factor. The sharp switching level then concerns the product of those local averages. This is a different trigger. For a common average of **products** followed by a nonlinear transformation, a change of group j can affect two tests in opposite ways. Using the single-factor sign argument for this quantity would require further proof. The linear integrand of P186 does not face that obstacle.

The finite bound may be loose. With 32 groups and $\eta=1/4$, the guard can remain entirely dormant. Null validity requires fixed predictions, envelopes and local tests and independent groups after conditioning on design. A high record count cannot compensate for a small number of independent large events. These results alone cannot certify a tail gain on future earthquakes.
