# Using observed energy without choosing an order

[Question and rule](protocol-176.md) · [Variance lemma](leave-out.md) · [Randomly ordered procedure](restart.md) · [Product tests](evidence-products.md)

One difficulty with using the measured discrepancy between a model and the data is that even its **variance** can be misleading. Suppose an estimated high-magnitude probability is large, but the calibration set has no large earthquakes. A scale calculated from the residuals includes all those model errors. A scale calculated from actual high gains can be zero. Here we bound movement using the second scale. We do not assume a model-based variance bound.

## Rule and proposed result

Use independent groups with fixed means supplied by an external model. Normalize by a positive bound a on the norms of both measured gains and supplied means. In this note $Y_i,H_i$ denote these **normalized** quantities, $X_i=Y_i-H_i$, $m_i=E\|Y_i\|^2$, and $m=\sum m_i$. The raw estimates are $A=(a/n)\sum Y_i$ and $T=(a/n)\sum(H_i+w_i X_i)$. Put
$$
 D=\sum X_i,\quad q_i=\|Y_i\|^2,\quad S=\sum q_i,\quad B=\sum\|H_i\|^2.
$$
For $0<\eta\le 1$ let $h_0=\log(2048/\eta)$, $h(v)=h_0+\log(1+v)$, $g(v)=h_0+2\log(1+v)$. Take the largest root $U(s)$ of $U-\sqrt{2U g(U)}=s$ without truncating at the number of groups, and let $r(s)=\sqrt{2U(s)h(U(s))}+2h(U(s))/3$. Define
$$
 w(d,s)=\left[\max\left\{
 \frac{\|d\|-r(s)-2}{\sqrt{U(s)}}, \frac{B-2-U(s)}{U(s)}
 \right\}\right]_0^1,\qquad
 w_i=w(D-X_i,S-q_i).
$$
The model moment B is **fixed and includes i**. It protects the estimate if model errors in different directions cancel out.

**Proposition.** At every independent null $E Y_i=H_i$ we have $ET=EA$ and
$$
 \operatorname{Cov}(T)\preceq \frac{\eta}{1+m}\operatorname{Cov}(A).
\tag{1}
$$
For arbitrary bounded observations and supplied means, including dependent observations, we have
$$
 \|T-A\|\le (a/n)\,[r(S)+2+18\sqrt{U(S)}].
\tag{2}
$$
Over independent distributions with total actual normalized second moment at most M, as $M\to\infty$, $M\le n$ and $\log(1/\eta)=o(M)$,
$$
 \sup E\|T-EA\|^2\le (2+o(1))\frac{a^2}{n^2}M\log((1+M)/\eta).
\tag{3}
$$
The leading constant two is best possible under (1) in a class that includes signed two-action comparisons. The constants 2048 and 18 are sufficient bounds. They can be conservative in practice.

### A derivative bound

There is a unique positive root for $s\ge0$ on the branch $U\ge2g(U)$. The constraint is convex in U as in [the prefix calculation](restart.md), and tends to infinity. At the root $U\ge2h_0>15$, and
$$
 1/U'=1-\frac{g(U)+Ug'(U)}{\sqrt{2Ug(U)}}\ge 1/2-1/g(U)>1/3 .
$$
Thus $0<U'\le3$. The derivative of r is at most
$3[(1+1/h(U))/2+2/(3(1+U))]<2$.
The clipped first ramp in w changes by at most $1/\sqrt U$ per unit of d, and by at most $2/\sqrt U+3/(2U)$ per unit of s. On its active interval the clipped second ramp changes at rate at most $6/U$. Both bounds in s are below $4/\sqrt U$. Use the larger slope at any intersection. Consequently the change when adding one group j to a state $(d,s)$ is bounded by
$$
 |w(d+X_j,s+q_j)-w(d,s)|\le(\|X_j\|+4q_j)/\sqrt{U(s)}.
\tag{4}
$$

### Proof under correct means

Use any set of groups excluding either i, or i and j. Let v be its total $m_k$, d its sum of $X_k$ and s its sum of $q_k$. Jensen gives $B\le m\le v+2$. Define
$$
 E=\{U(s)<v\}\ \cup\ \{\|d\|>\sqrt{2vh(v)}+2h(v)/3\}.
$$
The two events have probabilities at most $e^{-g(v)}$ and $2e^{-h(v)}$, respectively, by [equation (6) for a fixed prefix](restart.md#a-check-at-one-prefix). The first event requires $s<v-\sqrt{2vg(v)}$. Outside E, w is zero, and it stays zero after adding any one group. Indeed U and r do not decrease, while d can grow in norm by at most two. In particular
$$
 \Pr(E)\le 3e^{-h_0}/(1+v),\qquad
 E_{\rm law}[\mathbf 1_E/U(s)]\le 5e^{-h_0}/(1+v)^2 .
$$
For the second bound use $1/U\le1$ on the first event and $1/U\le2/(1+v)$ on its complement.

Excluding i gives $E_{\rm law} w_i^2\le6e^{-h_0}/(1+m)$. For j different from i, compare $w_i$ with its value after also deleting j. The expected conditional variance with respect to j is bounded by this mean squared change. Use (4) with the indicator of E on the sample excluding both, independent of j. We have
$E_{\rm law}(\|X_j\|+4q_j)^2\le2m_j+32m_j=34m_j$.
Since $1+m\le3(1+v)$, summing over j gives a bound $34\cdot5\cdot9\,e^{-h_0}m/(1+m)^2$. The cost including the second moment of $w_i$ is at most $1536e^{-h_0}/(1+m)\le\eta/(1+m)$. Now apply the [product-space variance lemma](leave-out.md#1-what-goes-wrong-when-every-group-uses-every-other-group). No independent-order assumption or nonsingularity is needed.

### Movement and wrong-model risk

Let $U=U(S)$ and $w=w(D,S)$. The part of the movement due to the common weight is bounded by $(1-w)\|D\|\le r(S)+2+\sqrt U$. If $B\ge2+2U$, all weights equal one and there is no movement. Otherwise
$$
 \sum_i\|X_i\|^2\le2(S+B)\le6U+4,\qquad
 \sum_i q_i\|X_i\|\le2S.
$$
Even if $D=0$, the weights computed after deleting one observation can differ. By (4) and $U(S-q_i)\ge U-3$ their contribution is at most
$$
 \sum_i\|X_i\||w_i-w|\le\frac{14U+4}{\sqrt{U-3}}\le17\sqrt U .
$$
Combining the two estimates proves (2).

Write $b_M=\log((1+M)/\eta)$. As $g(U)\le h_0+C+U/4$ for a numerical C and $U\le S+U/2+g(U)$, we obtain $E U^2=O(M^2)$ using $E S^2\le M^2+M$. Concavity gives $E g(U)=O(b_M)$, so $E U\le M+O(\sqrt{M b_M})$. Also $h(U)\le h(M)+U/(1+M)$, $h(M)=b_M+O(1)$. This gives $E[U h(U)]\le(1+o(1))M b_M$ and $E h(U)^2=O(b_M^2)$. Apply the triangle inequality in mean square to (2), adding the direct estimate's root mean square error at most $a\sqrt M/n$. Only the square root term in r contributes to first order. This proves (3). The [two-point likelihood argument](restart.md#3-how-much-does-imperfect-information-cost) applies unchanged since it uses only the null bound, which is identical.

## A combined estimate

Use the maximum of this weight and the [self-normalized weight](leave-out.md#application), each at half the budget. Under correct means the variance lemma guarantees a covariance ratio at most $\eta/2+\eta/(2(1+m))$. This is a **fixed** budget result. The faster rate (1) applies to the guarded rule alone.

The combined rule still satisfies (3). To see why, use the maximum of the two corresponding full-sample weights for the common term. The additional cost of the differences in deleted weights is bounded by the sum of the two costs. Where $B\ge2+2U$, every weight already equals one. Else the sum of squared residual norms is at most $6U+4$. With a residual envelope of two, the additional cost in the units of (2) is $O(\sqrt U+1)$ by [the deletion bound](leave-out.md#3-how-far-can-the-estimate-move). There is no claim that the leading constant is necessary for this weaker budget.

The two guarantees address estimating expected comparisons on fixed candidates. The candidate that wins a noisy comparison can still lose on unseen earthquakes. The [numerical experiment](protocol-178.md) and [forecast evaluation](protocol-179.md) test different consequences of the construction.
