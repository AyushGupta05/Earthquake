# An optimal switch that keeps the individual tests

[Question](protocol-186.md) · [Best response to a product alone](switch.md) · [Variance bound](leave-out.md#1-what-goes-wrong-when-every-group-uses-every-other-group)

How much information does a single product of evidence throw away? For switching between a forecast model and measured errors, it can matter even when the switch condition itself depends only on the product.

Suppose 32 independent groups provide evidence about the model. We measure its errors on each group with a weight determined by the other 31. Under a correct model, insist on at most a quarter of the covariance of direct measurement. P183 found that a common function of the product needs a level of at least **11.7704** to switch entirely to measurements. If the individual factors are retained, the exact level falls to **10.1468**. The bound here allows a separate rule for each observation, dependence on all the other groups' data and external randomization. It includes knowledge of the entire null law. The attaining procedure needs only the test factors.

This result is about **estimation**. Whether the estimates lead to a better choice of forecast is a separate question.

## 1. Result

Use [the same model as before](switch.md#1-setup-and-solution). There are $n=k+1$ independent groups. At group i we observe a vector $Y_i$ with a proposed mean $H_i$ and a nonnegative test factor $L_i$. The null requires $EY_i=H_i$, $E\|Y_i\|^2<\infty$ and $EL_i\le1$. Condition on a fixed design and training from outside the independent groups. A factor may use any data in its own group. We estimate the average by
$$
 T=\frac1n\sum_i [H_i+W_i(Y_i-H_i)],\qquad
 A=\frac1n\sum_iY_i .
$$
Weights take values in $[0,1]$. They can use independent randomization but no observation from group i in $W_i$. They are required to **switch fully** under the following sufficient condition, for a fixed $t>0$,
$$
 \prod_{j\ne i}L_j\ge e^t\quad\Longrightarrow\quad W_i=1.
\tag{1}
$$
Switching on other inputs is allowed.

**Proposed theorem.** The smallest B for which one can satisfy (1) and $\operatorname{Cov}(T)\preceq B\operatorname{Cov}(A)$ at every null, with $k\ge1$, is
$$
 \boxed{C_k(t)=\frac{(k+1)(1-e^{-t/k})}{e^t-e^{-t/k}}.}
\tag{2}
$$
The rule achieving it is
$$
 G_{-i}=\int_0^1\prod_{j\ne i}(1-u+uL_j)\,du,\qquad
 W_i=\min(1,\eta G_{-i}),\qquad \eta=C_k(t).
\tag{3}
$$
For **any** fixed $0<\eta\le1$, formula (3) gives unbiasedness and the covariance guarantee with $B=\eta$. It uses no unknown expectations. A separate output can use a different bank or budget, with the bound applying within each output's vector of gains. When a joint bound across outputs is needed, use the same scalar weight on every coordinate.

For arbitrary factors the integral in (3) is the average of the k+1 elementary symmetric means, including the constant one. To see this expand over subsets of factors and integrate $u^s(1-u)^{k-s}$, with $s$ the subset size. Equivalently average over a common bet fraction u, investing only that fraction of the current capital in each next test. This integral itself is established prior art. What matters here is the exact covariance price and the equality case.

When all the other factors equal one, the measured share is exactly $\eta$. When all equal zero it is $\eta/(k+1)$. A single zero need not make it nearly zero. This last distinction explains the strict improvement over a product alone.

## 2. Why the formula protects covariance

For the k groups other than a given i, use $E_j$ to mean conditional averaging over one whole group j alone. Define
$$
 N=\sum_{j=1}^k(I-E_j),\qquad
 \mathcal D(f,g)=E[f(I+N)g].
$$
Its quadratic form is $\mathcal E(f)=Ef^2+\sum_j E\operatorname{Var}_j(f)$, the exact expression in the [product-space bound](leave-out.md#1-what-goes-wrong-when-every-group-uses-every-other-group). Bounded f and integrable g suffice for the mixed form. Each summand besides $Efg$ is half the expected product of changes of f and g when group j is independently replaced.

Suppose first that every factor has mean one. Write $P(u)=\prod_j(1-u+uL_j)$ and $Z=P(1)$. Then $NP(u)=u P'(u)$. Hence for $G=\int_0^1 P(u)\,du$,
$$
 (I+N)G=\int_0^1(uP(u))'\,du=Z .
\tag{4}
$$
This explains the uniform average. Each subset degree s after expansion in **centered** factors is multiplied by $1/(s+1)$, the inverse of the multiplier $1+s$ in the covariance calculation.

Let $W=\min(1,\eta G)$. For any two inputs a and b the change in W has the sign of the change in G and at most $\eta$ times its size. Also $W^2\le\eta WG$. Thus
$$
 \mathcal E(W)\le\eta\mathcal D(W,G)=\eta E[W Z]\le\eta .
\tag{5}
$$
The inequality holds for integrable factors with no second moment requirement on them. Only the bounded weight and its quadratic form need second moments.

For means below one, on each coordinate independently replace $L_j$ with probability $\epsilon$ by the constant
$[1-(1-\epsilon)EL_j]/\epsilon$.
Every new factor has mean one. Couple original and changed factors, and use the same coupling on the independent replacements computing conditional variances. For fixed k the probability of any change tends to zero with $\epsilon$. Since the weights are bounded, (5) passes to the limit. We need only the conclusion $\mathcal E(W)\le\eta$ in this case. Applying the product-space bound and using independence of $Y_i$ and $W_i$ proves the covariance and mean claims.

For (1), a product at least $e^t$ has no zero factor. For each u the function $x\mapsto\log(1-u+u e^x)$ is convex and increasing. Thus
$$
 G\ge F_k(e^t),\qquad
 F_k(z)=\int_0^1(1-u+uz^{1/k})^k\,du
       =\frac1{k+1}\sum_{s=0}^k z^{s/k}.
\tag{6}
$$
The reciprocal of $F_k(e^t)$ is (2). Equality of (6) holds when every factor equals $e^{t/k}$. The reciprocal decreases continuously from one to zero on $t\ge0$. This also gives an unambiguous way to invert the price.

## 3. Why no other omitted-group weight can switch sooner

Consider the single scalar experiment with $Y_i$ independent Bernoulli with probability $p=e^{-t/k}$, $H_i=p$ and $L_i=Y_i/p$. At this law the constraint is simply full measurement at the all-success input of the other k groups.

Any set of procedures can be averaged over their external randomization and over all permutations of the group labels. Perform the permutation on inputs, apply the procedure, undo the labels and average weights. The result still omits each group's own data, still meets (1), and by convexity and the identical distributions cannot have greater variance of the estimate. Every symmetric rule on this experiment is one common function f of the other k bits that is invariant under their permutations. By the [binary equality case](leave-out.md#1-what-goes-wrong-when-every-group-uses-every-other-group) its actual scalar variance ratio is exactly $\mathcal E(f)$.

In this finite space, Z in (4) is the indicator of all successes divided by its probability. Thus $\mathcal D(f,G)=E[f Z]=1$ for every feasible f, and $\mathcal E(G)=G(\mathbf1)=F_k(e^t)$. Here $\mathbf1$ denotes the all-success input. Cauchy–Schwarz in the positive definite inner product $\mathcal D$ yields
$$
 \mathcal E(f)\ge\frac{1}{\mathcal E(G)}=C_k(t).
$$
Equality requires $f=G/G(\mathbf1)$. This function is nonnegative and at most one because G is coordinatewise increasing. It is exactly (3) on this law. This establishes the lower bound on the **estimator**, allowing any choice of weights with the stated omissions, and the unique symmetric minimizer on this example.

If $k\ge2$, the optimal weight strictly distinguishes zero successes from one success although both have zero product. Every common function of the product must therefore pay strictly more. At $k=1$ the free-floor rule of [P183](switch.md) is also optimal in the larger class. A threshold requirement imposed only on the final average would be a different problem.

| Other groups | Required product if weight vanishes at zero product and uses only the product | Best using product alone | Best with all factors |
|---:|---:|---:|---:|
| 1 | 7.4641 | 7.0000 | 7.0000 |
| 4 | 11.2669 | 9.8122 | 9.0436 |
| 31 | 14.1615 | 11.7704 | 10.1468 |
| 127 | 14.6160 | 12.0672 | 10.2968 |
| Limit | 14.7705 | 12.1676 | 10.3467 |

All three columns use a quarter budget. With many groups $C_k(t)$ tends to $t/(e^t-1)$, since (6) becomes a Riemann sum. In fact this limiting price suffices for every k. The trapezoidal mean of the convex exponential bounds the integral from above, and the mean including both endpoints at equal weight is at least the trapezoidal mean by convexity. The limiting positive-floor product price is strictly above this value for $t>0$ because $1-e^{-t}>t^2/(e^t-1)$, equivalent to $2\sinh(t/2)>t$.

## 4. Using several tests

Take a fixed probability vector over tests, $\pi_\ell$. Each group supplies all its own factors. They may be arbitrarily dependent inside a group. Use
$$
 W=\min(1,\eta \sum_\ell\pi_\ell G_\ell)
$$
on each deleted panel. This uses **the full covariance fraction** as the multiplier of the averaged integral. Equations (4) and (5) apply by linearity to the mixture of the products. Fill in all the factors at once in the argument for means below one, normalizing each of their means. There is no entropy penalty in the covariance bound. Duplicating a test and splitting its prior mass leaves the rule unchanged.

This does **not** give (1) at its original threshold for the mixture of unaveraged products. A single test $\ell$ with positive prior mass triggers a full switch if
$$
 \eta\left[\pi_\ell F_k(Z_\ell)+(1-\pi_\ell)/(k+1)\right]\ge1.
$$
More generally at a given $z=\sum_\ell\pi_\ell Z_\ell$, the smallest possible averaged G is at least
$$
 \min_{\ell:\pi_\ell>0}
 \left[\pi_\ell F_k(z/\pi_\ell)+(1-\pi_\ell)/(k+1)\right].
\tag{7}
$$
Indeed each function in (6) is concave in z. The minimum under the constraint on the sum is attained at a vertex. Zero products contribute at least $1/(k+1)$ even if some factors are positive. Constant factors within each test make these pointwise inequalities sharp. This is a sufficient threshold for the displayed estimator. We have not proved its optimality over mixture responses.

## 5. General evidence

For any nonnegative integrable statistic Z of k independent groups with $EZ\le1$, let $T_u Z$ be its conditional average after independently retaining each group with probability u and redrawing the others from the correct law. Then
$$
 G=\int_0^1T_u Z\,du,\qquad (I+N)G=Z.
$$
One can expand $\prod_j[E_j+u(I-E_j)]$ to see the identity. The same argument bounds $\mathcal E(\min(1,\eta G))$. For a product of mean-one local tests the factors drawn afresh contribute one in expectation, and the distribution-free calculation (3) results. For a general adaptive test one must know the requisite conditional integrals. Treating realized factors as if they were functions of their own group alone can be wrong. An approximation learned on the test panel need not have the bound.

For example in the [parity obstruction](switch.md#5-what-averaging-evidence-can-cost), Z is one plus a product of k independent fair signs. Then $G=1+(Z-1)/(k+1)$. At $\eta=1/4$ there is no clipping. The resulting variance ratio in the symmetric binary example is exactly $\eta^2(1+1/(k+1))$. Using a single raw mixture without the correction can give a ratio growing linearly in k.

## 6. Connections and limits

The average of constant betting fractions has the same structure as [Cover's universal portfolio](https://doi.org/10.1111/j.1467-9965.1991.tb00002.x) with one cash asset. [Orabona and Jun](https://arxiv.org/abs/2110.14099) develop statistical guarantees using related mixtures. [Vovk and Wang](https://arxiv.org/pdf/2007.06382#page=10) describe merging via averages over subsets of tests. [Decreusefond and Halconruy](https://arxiv.org/pdf/1707.07915#page=8) give the product-space averaging operator. Minimizing a Dirichlet form under a boundary constraint is classical. The proposed contribution is the exact distribution-free covariance tradeoff for a full switch, its attainment without knowing the data law and the cost of retaining only the product.

Repeated measurements inside an earthquake group need conditional justification of the supplied means and test factors. In particular, weights obtained after fitting the correction on an overlapping set of sequences cannot be justified by declaring those sequences independent of the fit. Use group separation in each application of the formula. The covariance result applies to a fixed block with an external fit. It does not automatically extend to a cross-fitted collection of blocks or to the forecast selected by optimizing the estimated gains.
