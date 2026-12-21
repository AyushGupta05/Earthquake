# A sharp family of regularizers for self-normalized vector sums

[Research question](protocol-181.md) · [First case and application](leave-out.md) · [Proof checks](../experiments/power_checks.py)

Suppose we want to measure which forecast is better on rare outcomes. We have data from different earthquake sequences and a proposed value for each sequence's expected contribution. If the proposed values are correct, we would like to reduce estimation noise. We can choose how much to use each sequence's data based on all the **other** sequences. That makes the contributions correlated. The exact amount of regularization needed to control that correlation differs from the amount needed to control the size of a single weight.

This note proposes a dimension-independent inequality for **every power from one half upwards**, extending the [first result](leave-out.md). The numerical constants come from skewed binary examples with extremely small probabilities of success. The upper bounds allow independent, nonidentically distributed vectors. No symmetry, density, lower variance bound or identical covariance assumption is required.

## 1. Statement

Let $X_1,\ldots,X_n$ be independent, mean-zero Euclidean vectors with $\|X_i\|\le1$. Write
$$
 q_i=\|X_i\|^2,\quad D=\sum_i X_i,\quad R=\sum_i q_i,\quad v=ER,\quad
 F=\frac{D}{(c+R)^a}.
$$
For square integrable W define
$$
 \mathcal E(W)=E\|W\|^2+\sum_i E\|W-E_i W\|^2
$$
where $E_i$ averages over $X_i$ alone. Set $a\ge1/2$, $\beta=2a-1$, $u\ge\max(1-a,0)$ and $u+v>0$. Define
$$
 c_0=3a+\frac12+\frac{\beta u}{2a},\qquad
 c_1=\frac{13a}4+\frac12+\frac{\beta u}{2a}.
$$

**Theorem.** The following two inequalities hold uniformly in the number, dimensions and distributions of the vectors, respectively,
$$
 E\|F\|^2\le (u+v)^{-\beta}\quad(c\ge c_0),\qquad
 \mathcal E(F)\le 2(u+v)^{-\beta}\quad(c\ge c_1).
\tag{1}
$$
The same holds for the scalar $\|F\|$. For each fixed a and admissible u the constants 1 and 2 are best possible for any fixed finite admissible ridge, and the two thresholds on positive c are best possible. Zero total variance needs no regularization in an estimator since every vector is zero almost surely.

| Power a | Decay exponent β | Minimum c for the second moment | Minimum c including sensitivity |
|---:|---:|---:|---:|
| 1/2 | 0 | 2 | 17/8 |
| 3/4 | 1/2 | 11/4 + u/3 | 47/16 + u/3 |
| 1 | 1 | 7/2 + u/2 | 15/4 + u/2 |
| 3/2 | 2 | 5 + 2u/3 | 43/8 + 2u/3 |

The difference between the two thresholds is exactly $a/4$. The guarantee on the scalar norm is important because this is the weight used in the statistical application.

### Corollary for estimation

Use the notation and [variance lemma](leave-out.md#1-what-goes-wrong-when-every-group-uses-every-other-group) for measurements $Y_i$ and fixed supplied means $H_i$. At the null $EY_i=H_i$. Set $X_i=(Y_i-H_i)/b$ with a common positive norm bound b on the residuals. For $0<\eta\le1$ use
$$
 w_i=\min\left\{1,\sqrt{\eta/2}\ \frac{\|D-X_i\|}{(c_1+R-q_i)^a}\right\},
 \qquad
 T=\frac1n\sum_i (H_i+w_i(Y_i-H_i)).
\tag{2}
$$
The estimate is unbiased at the null. With $A=\sum_iY_i/n$ its covariance satisfies
$$
 \operatorname{Cov}(T)\preceq \frac{\eta}{(1+v)^\beta}\operatorname{Cov}(A)
 \quad\text{using } u=2.
$$
Indeed the moment left after removing any one observation is at least $v-1$. More generally use $u=1+d$ if $E q_i\le d\le1$ is known for every i. With $u=1$ alone one may use $\max(1,v)$ in place of $1+v$. This last distinction is a cost of deletion in the argument. At positive β, for a uniform version of (2) targeting $1+v$, the threshold $c_1(a,1)$ is necessary by the binary equality case below. We do not assert that the larger sufficient value $c_1(a,2)$ is necessary for that particular corollary.

This is an exact null statement for fixed candidate contrasts. For $a>1$, a persistent error in H can make the share tend to zero even under strong disagreement. A separate protection is needed against a wrong model.

## 2. An inverse-moment fact

For any $0\le q_i\le1$ independent, where $R=\sum_i q_i$ and $v=ER$,
$$
 E(R+a+u)^{-\beta}\le(v+u)^{-\beta}.
\tag{3}
$$
The case $\beta=0$ is immediate. For $\beta>0$ use the gamma integral and $E e^{-tR}\le\exp[-v(1-e^{-t})]$, from convexity and independence. On substituting $s=1-e^{-t}$, the resulting integral for the left side times $\Gamma(\beta)$ is bounded by the integral of
$$
 s^{\beta-1}e^{-vs}\,(t/s)^{\beta-1}e^{-(a+u-1)t},\qquad 0<s<1.
$$
The last two factors are at most $e^{-us}$. For $a\ge1$ use $t/s\le e^{t/2}$, equivalent to $t\le2\sinh(t/2)$. For $a<1$ use $\log(t/s)\ge s/2$ by Jensen applied to $t/s=\int_0^1(1-sx)^{-1}dx$ and $-\log(1-sx)\ge sx$. The condition $a+u\ge1$ finishes this case. Extend the remaining integral to infinity to obtain (3).

## 3. Centering and deletion inequalities

Write $B=c+R$, $p=2a+2$ and
$$
 I_j(k,B)=\int_{[0,1]^j}(B-z_1-\cdots-z_j)^{-k}\,dz,\qquad
 J_j(k,B)=B^{k-2}I_j(k,B).
$$
Use these integrals only for $B>j$. For $B=2,R=0$ take every off-diagonal term to be zero.

When a coefficient $f(B)$ multiplies $X_i\cdot X_j$ for $i\ne j$, independence and centering let us replace it inside the expectation by
$$
 f(B)-f(B-q_i)-f(B-q_j)+f(B-q_i-q_j).
$$
This difference is the integral of the second derivative over the rectangle of sides $q_i,q_j$. For $f(B)=B^{-2a}$ the integrand is increasing in both integration variables. The average over the rectangle is at most the average over the unit square. Bound $|X_i\cdot X_j|$ by one and the sum of $q_iq_j$ by $R^2$. Adding the diagonal gives
$$
 E\|F\|^2\le E\left[B^{-2a}
 \left\{R+2a(2a+1)R^2J_2(p,B)\right\}\right].
\tag{4}
$$

For sensitivity, the expected conditional variance at i is at most the expected squared change on deleting i. With $h_q=B^{-a}[(B-q)^{-a}-B^{-a}]$ and $g_q=[(B-q)^{-a}-B^{-a}]^2$, the sum of squared changes is
$$
 R B^{-2a}-2\sum_i h_{q_i}\, X_i\cdot(D-X_i)
 +\sum_i g_{q_i}\|D-X_i\|^2.
$$
For the middle sum use $h_q=a\int_0^q B^{-a}(B-z)^{-a-1}\,dz$. Subtract $h_{q_i}(B-q_j)$ in each term containing $X_j$. The magnitude of the derivative of the integrand, including a, is bounded by $a(2a+1)(B-z)^{-p}$. As in (4), this gives a second off-diagonal bound identical to the first.

For the last sum, write $g_q$ as the double integral on $[0,q]^2$ of
$a^2(B-z)^{-a-1}(B-w)^{-a-1}$. Replacing the two independent integration variables by a single uniform variable increases their average product because the functions are increasing. This holds for the second derivative in B as well, term by term. The diagonal terms therefore cost at most $a^2R^2 I_1(p,B)$ in expectation. On each off-diagonal $X_j\cdot X_k$ with i,j,k distinct subtract the four values as in (4). Within the original integral the denominator is at least $B-q_i-q_j-q_k\ge c$. Alternatively if $B>3$, enlarge the three intervals in the average to obtain $I_3(p+2,B)$. This yields a bound proportional to $q_i^2 q_j q_k$, whose sum is at most $R^3$. The choice of bound is made **after** centering, without introducing any data-dependent indicator in a centering identity.

Combining these estimates gives
$$
 \mathcal E(F)\le E\left[B^{-2a}(2R+L)\right],
\tag{5}
$$
where
$$
 L=R^2\{4a(2a+1)J_2(p,B)+a^2 J_1(p,B)\}
   +a^2p(p+1)R^3 K,\qquad
 K=B^{2a}I_3(p+2,B)
$$
with permission to use $K=B^{2a}c^{-p-2}$ instead, including whenever $B\le3$. The same argument bounds the energy of the scalar norm by contraction, or directly by differences with independent replacements.

## 4. Proving the pointwise bounds

Write $d=c-a-u$. Since $B/(R+a+u)=1/(1-d/B)$, convexity gives
$$
 B(1-d/B)^{-\beta}\ge B+\beta d.
\tag{6}
$$
With $c=c_0$ this is $R+2a(2a+1)$. With $c=c_1$ twice this expression is $2R+9a^2+4a$. For larger c the right sides only increase. Division by $B^{2a}$ on the left of (6) gives exactly the inverse power in (3).

### Second moment

It suffices that $R^2 J_2(p,B)\le1$. For $p\le4$, replace p by four since $B/(B-z)\ge1$, and use $c\ge2$. Direct integration gives
$$
 (B-2)^2J_2(4,B)=1-\frac1{3(B-1)^2}.
$$
For $p\ge4$, use $(1-z/B)^{-p}\le(1-pz/(4B))^{-4}$ for $0\le z\le2$. This follows from Bernoulli's inequality since $B>p/2=a+1$ here. Substitute $4B/p$ in the preceding integral to get $J_2(p,B)\le(B-p/2)^{-2}$. Now use $c\ge3a+1/2\ge p/2$, (4), (6) and (3).

### Sensitivity included, powers from 1/2 to 2

In this range a sufficient inequality is
$$
 L\le V,\qquad V=9a^2+4a .
\tag{7}
$$
Here is a finite, rational certificate valid for **every real power** in the interval. It uses convexity in the exponent before clearing denominators. The [companion check](../experiments/power_checks.py) reproduces it.

Let $2a=j+t$ for $j=1,2,3$ and $0\le t\le1$. In L reduce c to $(13(j+t)+4)/8$ and B accordingly. This can only increase the bound since both $B^{-2}(1-z/B)^{-p}$ and $B^{-4}(1-z/B)^{-p-2}$ decrease in B, and $B^{2a}c^{-p-2}=c^{-4}(1+R/c)^{2a}$ decreases in c. With this common B fixed, replace each $B^{2a} I_l(2a+k,B)$ by its chord
$$
 (1-t)B^j I_l(j+k,B)+t B^{j+1} I_l(j+k+1,B).
$$
The integrand is an exponential of an affine function of the exponent. Apply the same replacement to $B^{2a}c^{-2a-4}$ in the small-R case. This is the **only** term for which the latter form of K is used. The integers allow direct evaluation by
$$
 I_l(k,B)=\frac{\sum_{i=0}^l(-1)^{l-i}{l\choose i}(B-i)^{l-k}}
 {(k-1)\cdots(k-l)}.
$$

With these replacements take the numerator of V minus the upper bound for L over the positive denominators. To test all values substitute $t=y/(1+y)$ and R as below and clear the factors $(1+y)^{\deg_t}$ and, when applicable, $(1+x)^{\deg_R}$. Every coefficient in the resulting polynomial in nonnegative x and y is positive.

| j | R before substitution | R in certificate | K | Degrees in x,y | Coefficients |
|---:|---|---|---|---:|---:|
| 1 | 0 through 9/5 | $(9/5)x/(1+x)$ | Small-R form | 11,14 | 180 |
| 1 | At least 9/5 | $9/5+x$ | Integral | 9,12 | 130 |
| 2 | All | $x$ | Integral | 12,15 | 208 |
| 3 | All | $x$ | Integral | 15,18 | 304 |

The cases with an integral have $B>3$ throughout. The endpoints at infinity of a substitution follow by continuity or by the positive leading coefficients. The certificate and equations (3), (5), (6) give the result in this range.

### Powers at least 2

Here no polynomial certificate is needed. The preceding bound on $J_2$ also bounds $J_1$. Put $z=(a+2)/B$ and note $c/(a+2)\ge7/4$. Reducing exponent $2a+4\ge8$ to six as in the second-moment proof, and using the largest possible sum of the three unit integration variables, gives
$$
 R^3 K\le \frac1B\frac{(1-7z/4)^3}{(1-z)^6}
 \le\frac{(49/48)^3}{B}.
$$
Indeed the maximum of $(1-7z/4)/(1-z)^2$ for $0\le z\le4/7$ occurs at $z=1/7$. Denote $(49/48)^3$ by h. We have
$$
 L\le V\left(\frac R{B-a-1}\right)^2+\frac{h a^2(2a+2)(2a+3)}B.
$$

If $u\ge a^2$, then $c-a-1\ge a^2+3a/2$. The slack in the first term relative to V is at least $V(c-a-1)/B$, which covers the last term since
$(9+4/a)(1+3/(2a))\ge h(2+2/a)(2+3/a)$ for $a\ge2$. Thus (7) holds.

If $u\le a^2$, then $d\ge7a/4+1/2$. Use the extra term $\beta(\beta+1)d^2/B$ in **twice** the bound (6), valid by Taylor's formula at nonnegative $d/B<1$. It covers the last term because
$$
 (4-2/a)(7/4+1/(2a))^2\ge12
 > h(2+2/a)(2+3/a),\qquad a\ge2.
$$
The first inequality follows by minimizing the cubic on $0\le1/a\le1/2$. The minimum is at an endpoint. This proves (1).

## 5. Sharpness at every power

Use n centered Bernoulli variables of common probability $\mu/n$, with $\mu$ a positive integer. First send n to infinity. If K is Poisson of mean $\mu$ and $f(k)=(k-\mu)/(c+k)^a$, the second moment and the sum of sensitivities converge, respectively, to
$$
 E[f(K)^2],\qquad \mu E[(f(K+1)-f(K))^2].
$$
This includes the norm statistic since a one-step change cannot cross strictly over an integer mean. The binomial conditional variance formula and convergence argument are as in the [half-power case](leave-out.md#sharpness).

With $z=K-\mu$, Taylor expansion gives
$$
 \mu^a(f(K+1)-f(K))=1-\frac{a(2z+c+1)}{\mu}
 +\frac{a(a+1)[3z^2+(4c+3)z+(c+1)^2]}{2\mu^2}
 +O_{a,c}\left(\frac{(1+|z|)^3}{\mu^3}\right)
$$
on $|z|\le\mu/2$. Integrate the derivative over one step for this remainder. Square and use the Poisson central moments. For the first moment calculation expand $(1+(z+c)/\mu)^{-2a}$ through the quadratic term and use the second through fourth central moments $\mu,\mu,3\mu^2+\mu$. In both cases the omitted region has exponentially small probability and the remainders are integrable with contribution $o(1/\mu)$ after scaling. This gives
$$
 \mu^\beta E[f(K)^2]=1+\frac{6a^2+a-2ac}{\mu}+o(1/\mu),
$$
$$
 \mu^{\beta+1} E[(f(K+1)-f(K))^2]
 =1+\frac{7a^2+a-2ac}{\mu}+o(1/\mu).
$$
Compare with $(1+u/\mu)^{-\beta}=1-\beta u/\mu+o(1/\mu)$. In the first inequality the difference in the first-order coefficients is $2a(c_0-c)$. For their sum the difference is $4a(c_1-c)$. Each smaller c therefore fails for a finite system. The leading terms give sharpness of the constants. For the estimator, add one independent binary group and take $\eta$ small enough to avoid clipping. By [the equality case](leave-out.md#1-what-goes-wrong-when-every-group-uses-every-other-group) the energy ratio is then an actual variance ratio after scaling. Taking the number of groups to infinity first makes the omitted group's moment negligible.

This is a proposed theorem, with a finite algebra check for one part. It still needs independent mathematical review.
## 6. Numerical checks and related work

The [coefficient table](../results/power_checks/certificate.csv) contains 822 positive numerator coefficients and 697 positive denominator coefficients. Each row stores rational numerator and denominator separately. [Direct enumeration](../results/power_checks/finite.csv) sums probabilities and conditional variances over 704 designs, including nonidentical vector laws at fractional powers. [The count examples](../results/power_checks/rare.csv) include all outcomes in the finite binomial calculation. The infinite Poisson checks truncate above the mean plus 16 standard deviations and 200 counts. They are numerical evidence only.

For example, take 250,000 groups with success probability 128/250,000 and measure the two terms of the theorem at the **smaller** ridge $c_0$. Multiply them by $(u+v)^\beta$.

| a | u | Scaled second moment | Scaled moment plus sensitivity |
|---:|---:|---:|---:|
| .5 | 1 | .999724 | 2.001464 |
| .75 | 1 | .999046 | 2.002618 |
| 1 | 1 | .997819 | 2.003677 |
| 1 | 2 | .997525 | 2.003018 |
| 1.25 | .5 | .996058 | 2.004729 |
| 1.5 | 0 | .993504 | 2.005250 |

This is a finite gap in the wrong direction when measuring the sensitivity using the smaller ridge. The independent check sums the actual variance over a binomial count with one additional observation. It agrees with the last column. The distributions are intentionally artificial. Run the check with the pinned SymPy version and

~~~sh
python -m experiments.power_checks
~~~

[Pinelis](https://arxiv.org/abs/math/0602556) and [Walther](https://arxiv.org/abs/2109.06371) offer important prior work on self-normalization. [Decreusefond and Halconruy](https://arxiv.org/abs/1707.07915) give the underlying product-space identity. [Chen, Zhang and Ye](https://arxiv.org/abs/2109.10522) and [Yao and Yin](https://arxiv.org/abs/2612.21641) study the adaptation problem for borrowing information when observations from another source can be biased. Our question here is the smallest additive constant needed in a bounded-vector normalization to control **both** a moment and the cost of letting each group's weight use every other group. The [next question](protocol-182.md) concerns the wrong-model behavior of an estimator using that result.
