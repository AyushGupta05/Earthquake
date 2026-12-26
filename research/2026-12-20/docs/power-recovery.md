# How much accuracy must we risk if a trusted model is wrong?

[Question](protocol-182.md) · [Sharp normalization](power-bounds.md) · [Bounding the sensitivity of weights](leave-guard.md)

We have a set of measurements, each with a proposed mean. A model that is exactly right should make the estimator more precise. A model that is badly wrong should lose its influence. The two simplest choices illustrate the difficulty. Always reporting the supplied means gives zero variance around those means, but ignores actual evidence of bias. Always reporting the data alone gives up any chance to reduce variance if the model is reliable. Here is one way to interpolate with a quantified price.

## Statement

Let $Y_i$ be independent Euclidean measurements with fixed supplied means $H_i$, and $b>0$ a deterministic common bound on $\|Y_i-H_i\|$. Put
$$
 X_i=(Y_i-H_i)/b,\quad D=\sum_i X_i,\quad R=\sum_i\|X_i\|^2,\quad v=ER,
 \quad A=n^{-1}\sum_i Y_i,\quad\theta=EA.
$$
The value v is unknown. The bound b must hold for possible observations, rather than just the sample on hand. An envelope derived from the forecast candidates and the fixed H is allowed. With b zero the two estimates are identical. Fix $0<\eta\le1$ and $\beta\ge0$.

**Proposed result.** One estimator T obeys, at every correct-mean model,
$$
 ET=\theta,\qquad
 \operatorname{Cov}(T)\preceq\frac{\eta}{(1+v)^\beta}\operatorname{Cov}(A).
\tag{1}
$$
For arbitrary mean errors the same estimate has, uniformly over independent observations with $v\le M\le n$,
$$
 \sup E\|T-\theta\|^2
 \le(2+o(1))\frac{b^2}{n^2}M L_M,\qquad
 L_M=\log(1/\eta)+\beta\log(1+M),
\tag{2}
$$
whenever $M\to\infty$, $L_M\to\infty$, $L_M=o(M)$ and β is bounded. The leading constant two is necessary for any procedure satisfying (1) in a class containing sparse signed observations. Even a requirement on the trace would suffice. Parameters may change between problems, including $\beta\to0$, provided they are fixed before the data and the stated limits hold. The constant in (2) need not apply to a fixed positive budget with β equal to zero.

Neither (1) nor (2) requires identical distributions or invertible covariance. Dependence between stations is allowed when the entire sequence is one measurement. Dependence **between** observations can invalidate the claims. Even at the null an unmodeled common shock can give a large discrepancy and a large weight.

## The rule

Take $a=(1+\beta)/2$, $c=13a/4+1/2+\beta/a$ and $\xi=\eta/2$. Given a discrepancy vector d and a sum of squares s, set
$$
 f(d,s)=\min\{1,\sqrt{\xi/2}\ \|d\|/(c+s)^a\}.
$$
For a second weight let
$$
 h_0=\log(2048/\xi)+4(\beta-1)_+,\quad
 h(t)=h_0+\beta\log(1+t),\quad g(t)=h(t)+\log(1+t).
$$
Let U be the largest nonnegative solution of $U-\sqrt{2Ug(U)}=s$, without a sample-size cap. Use
$$
 r(s)=\sqrt{2Uh(U)}+2h(U)/3,\qquad
 p(d,s)=\left[\frac{\|d\|-r(s)-2}{\sqrt U}\right]_0^1 .
$$
For each i evaluate both at $d=D-X_i$, $s=R-\|X_i\|^2$. The measured share is $w_i=\max(f,p)$. Report
$$
 T=\frac1n\sum_i [H_i+w_i(Y_i-H_i)].
$$
No current observation is used to decide its own weight. Exclusive prefix and suffix sums implement these expressions even when deleting a dominant observation would lose numerical precision. No other group is omitted.

## Proof

### Correct means

By the [power result](power-bounds.md#corollary-for-estimation), the sum of the second moment and the expected conditional variances of the first share is bounded at every i by $\xi/(1+v)^\beta$. We obtain the same bound for the second share as follows.

Apply the [deletion proof for the observed scale](leave-guard.md) with observations X and model zero. The root satisfies $U\ge2g(U)>15$. On its increasing branch,
$$
 0<U'\le[1/2-(\beta+1)/(2h_0)]^{-1}\le3,
 \qquad
 r'\le3[(1+\beta/h_0)/2+\beta/(3h_0)]\le17/8.
$$
Here $(\beta+1)/h_0\le1/3$ and $\beta/h_0\le1/4$. On its active part the second ramp still has absolute derivative with respect to s bounded by $4/\sqrt{U}$. For any single update j its change is at most
$(\|X_j\|+4\|X_j\|^2)/\sqrt U$.

Excluding i alone, or both i and j, let w denote the total expected squared norm on the remaining set. The event consisting of $U<w$ or $\|d\|>\sqrt{2wh(w)}+2h(w)/3$ has probability at most
$e^{-g(w)}+2e^{-h(w)}\le3e^{-h_0}/(1+w)^\beta$.
This is the same [one-sample bound](restart.md#a-check-at-one-prefix). Outside the event the ramp is zero, including after any one update. The expected reciprocal U on the event, with zero off the event, is bounded by $5e^{-h_0}/(1+w)^{\beta+1}$ by splitting off $U<w$.

Thus the second moment at i is at most $3\cdot2^\beta e^{-h_0}/(1+v)^\beta$. To bound the variance with respect to j, use the square of the change and independence after deleting both. Since $\|X_j\|\le1$, the squared numerator is at most $25\|X_j\|^2$. Summing over j and using $1+v\le3(1+w)$ gives an additional cost at most $125\cdot3^{\beta+1}e^{-h_0}v/(1+v)^{\beta+1}$. Together these are bounded by $\xi/(1+v)^\beta$ by the choice of $h_0$, including for $\beta>1$.

The maximum contracts in the Euclidean metric. The two costs therefore add by the [product-space lemma](leave-out.md#1-what-goes-wrong-when-every-group-uses-every-other-group), which gives (1). Conditional unbiasedness follows directly from independence.

### Movement under arbitrary errors

Write $U=U(R)$, $B=R+c$, $k=\sqrt{\xi/2}$ and use the common full-sample maximum for comparison. Its retained discrepancy is at most $r(R)+2+\sqrt U$, by the second ramp. For the change in that ramp under omission, the sum of changes weighted by $\|X_i\|$ is at most $5R/\sqrt{U-3}$. The corresponding bound for f is
$$
 kR/B^a+\max(1,a)R/B.
$$
To see this, first change the numerator with denominator fixed. Then change the denominator with the numerator fixed and maximize over its nonnegative values. The difference at i is at most $1-(1-\|X_i\|^2/B)^a\le\max(1,a)\|X_i\|^2/B$. Multiplication by $\|X_i\|\le1$ and summation give the claim. Taking a maximum costs no more than adding the two absolute changes. Combining the inequalities gives the deterministic bound
$$
 \frac{n}{b}\|T-A\|\le r(R)+2+\sqrt U+
 5R/\sqrt{U-3}+ kR/B^a+\max(1,a)R/B.
\tag{3}
$$
This part applies to dependent samples and to severely biased H.

As in [the earlier argument](leave-guard.md#movement-and-wrong-model-risk), $ER^2\le M^2+M$ and $U\le R+U/2+g(U)$. For bounded β, $g(U)\le h_0+C+U/4$ with a constant depending only on the upper bound on β. Hence $EU^2=O(M^2)$ and $Eg(U)=O(1+L_M+\log(1+M))=o(M)$ by Jensen. The defining equation gives $EU\le(1+o(1))M$. We have
$$
 h(U)\le h(M)+\beta U/(1+M),\qquad h(M)=L_M+O(1).
$$
Consequently $E[U h(U)]\le(1+o(1))M L_M$ and $Eh(U)^2=O(L_M^2)$. All terms on the right of (3) except the leading square root in r are negligible in root mean square at scale $\sqrt{M L_M}$. The error of the direct mean has second moment at most $b^2 M/n^2$. The triangle inequality in mean square proves (2).

### Matching lower bound

Let $H_i=0$ and $Y_i=bX_i$, where $X_i$ is zero except with probability $M/n$, and then a fair sign. Under the null, $Z=nT/b$ satisfies $E_0Z^2\le M e^{-L_M}$. Change the conditional probabilities of the signs to $(1\pm\rho)/2$ for $\rho=\sqrt{2(1-\delta)L_M/M}$ with $0<\delta<1$. The target for Z becomes $M\rho$ while the total second moment remains M. Under this alternative the log likelihood ratio has mean $(1-\delta+o(1))L_M$ and variance $O(L_M)$. With probability tending to one it is at most $(1-\delta/2)L_M$. For every fixed $\epsilon>0$,
$$
 \Pr_1(|Z|>\epsilon M\rho)
 \le o(1)+e^{(1-\delta/2)L_M}\frac{M e^{-L_M}}{\epsilon^2 M^2\rho^2}
 \longrightarrow0 .
$$
The squared error on the complementary event is at least $(1-\epsilon)^2 M^2\rho^2$. Take $\epsilon,\delta$ arbitrarily small to prove the leading constant. The same example can represent a masked absolute-error gain between two scalar forecasts, by assigning equal mass to their two high labels at the null and using a low label for zero.

## What this does and does not establish

The ramp alone can obtain both rates with all the budget. The value of the other component, if any, lies in how it responds to much smaller discrepancies. Conversely the smooth component alone cannot give the sharp wrong-model guarantee for all powers. Take every residual equal to the same unit vector. When $1/2<a<1$, a sufficiently strong drift eventually drives the smooth weight to one, but a drift of order $n^a$ can still escape. For example take independent signs of mean $\lambda n^{a-1}$ for a small fixed $\lambda>0$. Then $D/n^a$ converges in probability to $\lambda$, each omitted ratio differs from the common ratio by $O(n^{-a})$, and the total weighted change due to omission is $O(n^{1-a})=o(n^a)$. Thus the scaled estimate has a persistent fractional bias on a signal of size $n^a$. For $a\ge1$ even deterministic identical residuals suffice. The smooth share is then bounded away from one. The sensitivity of an estimator to a large model error must be addressed separately from covariance under a correct model.

The lower bound concerns the whole class. It gives no guarantee about the price at n equal to 32, and no theorem for the winner of a fitted optimization. That distinction is particularly important when interpreting the [earthquake comparisons](leave-results.md).
