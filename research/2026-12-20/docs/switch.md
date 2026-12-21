# The lowest evidence threshold for switching fully to measurements

[Question](protocol-183.md) · [Earlier product rule](evidence-products.md) · [Variance lemma](leave-out.md#1-what-goes-wrong-when-every-group-uses-every-other-group)

Suppose an external forecast supplies a value for the expected improvement of each candidate. We want to use all our measured improvements when the forecast is clearly wrong. While it is correct we require a reduction in variance, say to at most one quarter of direct measurement. How much evidence of error does a full switch require?

Here is a proposed exact solution for a class of rules. Every independent group supplies a nonnegative test factor. Each group receives a weight from the product of **all the other** factors. At 32 groups and a quarter budget, an evidence product of **11.77** suffices for full weight. No common response to that product can switch sooner while meeting the same universal covariance constraint. If the rule must assign zero weight to measurements at zero evidence, the smallest product rises to **14.16**. A test with a threshold of four, suggested by Markov's inequality for one product of mean one, would be too liberal for this job.

The surprising feature of the minimizing rule is a **positive floor**. Raising the weight where evidence is weakest costs some variance for each observation. It also makes the weights less sensitive to the other observations. The second saving can be larger than the first cost.

## 1. Setup and solution

There are $n=k+1$ independent groups with $k\ge1$. Conditional on any fixed external design, group i supplies a random vector $Y_i$ with finite second moment and a factor $L_i\ge0$. The model supplies a fixed mean $H_i$. Under the model assume
$$
 E Y_i=H_i,\qquad E L_i\le1.
$$
No joint distributional assumptions are imposed within a group. In particular the test can use the same data as the measurement. Write
$$
 Z_{-i}=\prod_{j\ne i}L_j,\qquad
 A=\frac1n\sum_iY_i,\qquad
 T=\frac1n\sum_i\{H_i+w(Z_{-i})(Y_i-H_i)\}.
$$

For a fixed $t>0$ consider all common measurable responses $w:[0,\infty)\to[0,1]$ with $w(z)=1$ for $z\ge e^t$. Our loss is the smallest B for which
$$
 \operatorname{Cov}(T)\preceq B\,\operatorname{Cov}(A)
\tag{1}
$$
for **all** such laws and every direction simultaneously. All these estimators are unbiased under the model. The comparison includes singular covariance matrices. The same response must be used across laws. It can depend on k and t. We do not allow it to consult the individual factors once their product is known.

Write
$$
 q=e^{-t},\quad p=e^{-t/k},\quad d=k(1-p),\quad
 a=\frac{qd}{1-q},\qquad b=\frac a{1+a}.
$$

**Theorem 1.** The exact minimum of B is
$$
 B_k(t)=q\left(1+\frac d{1+a}\right).
\tag{2}
$$
One minimizing response is
$$
 w(z)=b+(1-b)\min(1,\sqrt{qz}).
\tag{3}
$$
Every minimizing response must have $w(0)=b$. This is a statement about the supplied means being correct. The estimator always switches at the specified product, but a wrong model can escape detection.

**Theorem 2.** Requiring $w(0)=0$ makes the exact minimum $B_k^0(t)=q(1+d)$. A minimizing response is
$$
 w_0(z)=\min(1,(qz)^{\alpha_*}),\qquad
 \alpha_*=\tfrac12\left(1-\frac p{1+d}\right).
\tag{4}
$$
Every power $\alpha<\alpha_*$ in the same positive power family fails to meet that minimum. For $t\ge k\log((k+2)/(k+1))$ **every** power from $\alpha_*$ to $1/2$ attains it. This includes $t\ge1$. We do not need a claim for larger powers or an assertion about the clipped square root for smaller t with zero floor.

Both prices decrease continuously from one to zero as t runs from zero to infinity. In fact for fixed floor $r\in[0,1)$ the expression
$$
 G(r,t)=q+(1-q)r^2+qd(1-r)^2
\tag{5}
$$
has derivative $q[-1+r^2+(p-d)(1-r)^2]<0$. The two prices are $G(b,t)=\min_r G(r,t)$ and $G(0,t)$. This proves strict decrease. To meet any specified fraction $0<\eta<1$, solve the respective one-dimensional equation $B=\eta$. At budget one take full measurement. If the floor must be zero use the indicator of a positive product. Its energy is $s(1+\sum_j(1-s_j))\le s(1-\log s)\le1$ for positive-factor probabilities $s_j$ with product $s>0$, and zero otherwise. A single observation has no other factors to consult and can use a fixed share $\sqrt\eta$.

| k other groups | Minimum product with zero floor | Minimum with free floor | Optimal floor | Share at product one, free floor |
|---:|---:|---:|---:|---:|
| 1 | 7.4641 | 7.0000 | .1250 | .4557 |
| 4 | 11.2669 | 9.8122 | .1649 | .4315 |
| 31 | 14.1615 | 11.7704 | .1804 | .4193 |
| 127 | 14.6160 | 12.0672 | .1822 | .4176 |
| Limit | 14.7705 | 12.1676 | .1828 | .4171 |

These numbers use $\eta=1/4$. At fixed t the limiting formulas replace d by t. This also gives the price without an upper bound on the number of groups, since d increases to t and (5) is increasing in d. Under the limiting response (3), the proof below works with $D(y)=y$ and the lower bound follows by taking k large.

## 2. Sharp lower bound on actual estimation risk

Use independent identically distributed Bernoulli measurements with success probability p, $H_i=p$ and $L_i=Y_i/p$. Then the product on the other k observations is $e^t$ with probability q and zero otherwise. If $w(0)=r$, the second moment of the weight equals $q+(1-q)r^2$. For each factor its expected conditional variance is $q(1-p)(1-r)^2$.

For a scalar random variable W on k independent inputs write
$$
 \mathcal E(W)=E W^2+\sum_{j=1}^k E\operatorname{Var}_j(W),
$$
where $\operatorname{Var}_j$ varies just input j. The [product-space bound](leave-out.md#1-what-goes-wrong-when-every-group-uses-every-other-group) shows that a uniform bound on this quantity for each omitted product implies (1). For identically distributed binary inputs and symmetric weights the inequality is equality. Indeed, conditioning on all but two coordinates, each weight is affine in the one remaining binary coordinate it uses, with the same slope for both weights. Thus the **actual** variance ratio here is (5). The minimizer over r is uniquely b. This proves both lower bounds, including against responses that are nonmonotone or discontinuous.

## 3. Why the clipped square root works

Take any k factors. Set $h_j=E\sqrt{L_j}$ and $y=-2\sum_j\log h_j$. If a factor vanishes almost surely the response is constant b, with second moment $b^2\le G(b,t)$. Otherwise $y\ge0$. Define
$$
 V=\min(1,\sqrt{qZ}),\qquad
 D(y)=k(1-e^{-y/k}).
$$
We will use just three bounds,
$$
 EV\le \sqrt q\,e^{-y/2},\qquad
 EV^2\le\min(q,\sqrt q\,e^{-y/2}),\qquad
 \mathcal E(V)\le EV^2[1+D(y)] .
\tag{6}
$$
The first two follow from independence, $V^2\le qZ$ and $V^2\le V$. For the third, condition on all inputs except j. Truncating a nonnegative variable U from above cannot decrease $(EU)^2/EU^2$. For $U_s=\min(s,U)$ the derivative of that ratio has the sign of
$E U_s^2-s E U_s\le0$ wherever the derivative is defined and the tail is nonzero. Absolute continuity away from a zero denominator and passage to the limit justify the comparison including atoms. Apply this to a scaled $\sqrt{L_j}$. Its untruncated ratio is $h_j^2/E L_j\ge h_j^2$. Consequently $\operatorname{Var}_j(V)\le(1-h_j^2) E_j V^2$, also if the fixed multiplier vanishes. Sum and use the arithmetic–geometric mean inequality.

For $w=b+(1-b)V$, subtract $b^2$ from $\mathcal E(w)$ and divide by $(1-b)^2$. By (6) the result is at most
$$
 F(y)=2a\sqrt q\,e^{-y/2}+
       [1+D(y)]\min(q,\sqrt q\,e^{-y/2}).
$$
We show this is largest at $y=t$.

* For $y\ge t$ its derivative has the sign of $2e^{-y/k}-1-D(y)-2a$. At t this is nonpositive, since $d\ge1-q$ gives $d+2a\ge1+q$. The expression only decreases thereafter.
* For $y\le t$ the sign is that of $e^{(1/2-1/k)y}-a e^{t/2}$. When $k\ge2$ any interior turn can only be from decreasing to increasing, so compare endpoints. We have $F(t)-F(0)=q[d-2a(e^{t/2}-1)]\ge0$ since $2a(e^{t/2}-1)=2d/(1+e^{t/2})$. For $k=1$ the sign is nonnegative on the whole interval because $a=p$.

At t the bound on the original energy is exactly $G(b,t)$. The same argument with $a=b=0$ proves the zero-floor square-root result when $2p\le1+d$, equivalent to the stated condition on t.

## 4. The range of powers

Let $W=\min(1,(qZ)^\alpha)$ and $0<\alpha\le1/2$. For $\alpha<1/2$ put
$$
 R_j=\frac{(E L_j^\alpha)^2}{E L_j^{2\alpha}},\qquad
 y=-\sum_j\log R_j .
$$
A zero denominator is trivial for W. Just as above, $\mathcal E(W)\le E W^2[1+D(y)]$. Interpolation between moments $\alpha$ and one gives $E L_j^{2\alpha}\le R_j^{1-2\alpha}$. Hence
$$
 \mathcal E(W)\le \exp[-2\alpha t-(1-2\alpha)y]\,(1+D(y)).
\tag{7}
$$
At $\alpha=\alpha_*$ this is maximized at $y=t$, since $D'(y)/(1+D(y))$ decreases strictly to zero. Equality holds in the lower example. At a smaller positive power the derivative there is negative. Use the binary example with success probability $e^{-y/k}$ for y just **below** t. There is then no clipping, (7) is attained, and the prescribed price fails.

To extend this to every $\alpha\in[\alpha_*,1/2]$ in the stated range of t, now take $y=-2\sum_j\log h_j$ as in (6). The ratio of squared first moment to second moment for $L_j^\alpha$ is nonincreasing in $\alpha$, by convexity of the log moment function. Thus the bound $\mathcal E(W)\le E W^2[1+D(y)]$ still holds with this new y. When $2p\le1+d$, $r=2\alpha_*$ belongs to $[1/2,1)$. Then
$$
 E W^2\le q^r E Z^r\le q^r \left(\prod_j h_j\right)^{2(1-r)}
     =q^r e^{-(1-r)y}.
$$
The second inequality is interpolation between one half and one. This reproduces (7) at the optimal power. Clipping is essential. Without it, the [unbounded price at power one half](evidence-products.md) applies.

The bounds concern a product of independent factors. Combining products requires care even when every individual product is a valid test.
## 5. What averaging evidence can cost

Consider a fixed prior $\pi_\ell>0$ summing to one on finitely many tests. Each test has a nonnegative mean-at-most-one factor per group, with arbitrary dependence between tests **within** a group. They may be adversarially correlated. The mean of the mixture $Z=\sum_\ell\pi_\ell Z_\ell$ of their products is still at most one. But (3) with the single-product price need not be valid for the mixture.

Here are two valid ways to proceed.

* Apply (3) to each product at budget $\eta\pi_\ell$, using its own t and b. Take the Euclidean norm of the resulting weights and clip at one. The [product-space lemma](leave-out.md#1-what-goes-wrong-when-every-group-uses-every-other-group) bounds the resulting cost by $\sum_\ell\eta\pi_\ell=\eta$ via Lipschitz contraction. The measured share reaches one as soon as any test reaches its own threshold. Other combinations such as the largest weight have the same bound. This does not assert that the individual allocations are jointly optimal.
* For $t\ge1$ and a zero floor, consider $V=\min(1,\sqrt{qZ})$. Equivalently clip each $\sqrt{q\pi_\ell Z_\ell}$ at one first, take the Euclidean norm and clip again. Theorem 2 and the same contraction give
$$
 \mathcal E(V)\ \le\sum_\ell q\pi_\ell
 [1+D(t+\log(1/\pi_\ell))]\ \le
 q[1+t+\mathcal H(\pi)],
\qquad
 \mathcal H(\pi)=-\sum_\ell\pi_\ell\log\pi_\ell .
\tag{8}
$$
The first upper bound can be written $q[1+k-k e^{-t/k}\sum_\ell\pi_\ell^{1+1/k}]$. This is at most $q(1+k)$. Splitting a duplicate test across two names can increase this bound without changing V. Combine known duplicates first.

**An obstruction proportional to the log of the number of tests.** Take k other fair bits. For each even-parity binary word of length k, form a product with factors two on a match at the corresponding position and zero otherwise. Mix the $2^{k-1}$ products uniformly. In every deleted panel label positions in the same order after removing i. The resulting product mixture is two if parity is even and zero otherwise. The response is symmetric. The binary equality case again applies to its actual variance ratio.

For $q\le1/2$ the zero-floor clipped square root gives
$$
 \mathcal E(V)=q(1+k/2).
$$
The second moment is q. Varying any one bit contributes conditional variance $q/2$. Thus no single-product price independent of the number of tests can suffice for averaging products and applying this response. The excess in units of q grows as $\log(\#\mathrm{tests})/(2\log2)$. The example also breaks the positive-floor version for sufficiently large k, since multiplication of the variance term by $(1-b)^2$ leaves linear growth. The factors are generated for each deletion separately. Equivalently fix a bank on k+1 bits by using every test for each possible omitted index, and give weight to its respective slice when assigning the share for that index.

**The same obstruction with one bank shared by all deletions.** Take $n=k+1\equiv 2 \pmod 4$ and $n\ge6$. Keep exactly the length-n words with number of ones a multiple of four. There are $2^{n-2}$ such words by the binomial theorem at $1,-1,\mathrm i,-\mathrm i$. Use a uniform prior and factors twice the indicators that the corresponding bits match. In a panel omitting one bit, there is exactly one completion of the observed bits if their sum is zero or three modulo four, and no completions otherwise. The mixture is two in the first case, zero in the second. This is again a symmetric function of the other k bits. The first case has probability one half because the mixture has mean one. Flipping another bit changes membership exactly when the sum of the remaining $k-1$ bits is even. That has probability one half. For $q\le1/2$ the actual variance ratio for V is therefore $q(1+k/4)$. The bank, all its factors and its prior are fixed before choosing any deletion. This gives growth of order log bank size under the stricter convention as well.

Even a **single** sequence of adaptively chosen factors can compute the parity example. Take one on the first $k-1$ bits, and use twice the indicator of even parity on the last bit. Conditional on previous bits the final factor has mean one. Validity as test evidence follows. Independence of the factors follows trivially here too, because the first ones are constant. What fails is that the last factor uses data from **other** groups. The conditional variances for (1) must vary an entire group, including every effect it has on the other factors. Product factors must be local to their independent groups.

## 6. Scope

The result optimizes a complete switch at a fixed evidence level under a covariance constraint. It says nothing about how informative the factors are, how quickly they grow under a wrong model, or whether a full switch is a good idea. The [different guarantee under arbitrary mean errors](power-recovery.md) gives a reason to study a separate safeguard. Neither proof certifies the selected forecasts. In particular the group assumptions can fail on earthquake data or after using the same panel to design the tests.
## 7. Closest questions in earlier work

[Combining e-values](https://arxiv.org/abs/1912.06116) gives existing theory for products and mixtures as tests. [Csillag, Struchiner and Goedert](https://arxiv.org/abs/2502.04294) use predictions to build e-values. Here the evidence sets weights in an estimator. [Li and Ignatiadis](https://arxiv.org/abs/2502.14166) study shrinkage for many parallel estimation problems and [Su, Zhou and Huang](https://arxiv.org/abs/2611.30976) study regression with calibrated pseudo-labels. The product-space identity used to bound the covariance belongs to [Decreusefond and Halconruy](https://arxiv.org/abs/1707.07915). The overlap $E\min(1,Z)$ for likelihood ratios is one minus total variation, a related quantity studied for product distributions by [Avital et al.](https://arxiv.org/abs/2609.21049). The proposed contribution is the exact finite price including the conditional variances, the optimal positive floor and the obstruction for combining tests. This comparison does not establish priority. The proposed proofs need independent review.
