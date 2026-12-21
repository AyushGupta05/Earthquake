# How to adapt to an imperfect forecast with every other observation

[Product tests](protocol-175.md) · [Unknown rarity](protocol-176.md) · [Self-normalization](protocol-177.md) · [Numerical test](protocol-178.md) · [Earthquakes](protocol-179.md)

A group could be a sequence of earthquakes. We have measurements comparing several predictions on that group. We also have estimates of those comparisons from a model. We would like to rely more on the measurements when they consistently disagree with the model. One option is to learn when to switch by looking at **all the other groups**. That avoids using an observation in its own weight. It does not make the weighted measurements independent.

Here are proposed finite-sample results. The main one gives **an exact regularizer, 17/8**, for a function of the residual sum and the sum of squared residuals. With this regularizer the same small formula works for nonidentical groups, multivariate residuals, very skewed distributions and singular covariance. We also derive a rule using products of evidence and a rule with a sharp leading cost when the model is wrong. The results concern estimating a vector of risk differences before deciding which prediction to issue.

## 1. What goes wrong when every group uses every other group?

Let independent groups have vector contributions $Y_i$ to an average and fixed supplied means $H_i$. Condition on outside training and a fixed design. At the null, $E Y_i=H_i$ and second moments are finite. For a real weight $w_i$ measurable from all groups **except i**, let
$$
 A=\frac1n\sum_iY_i,\qquad
 T=\frac1n\sum_i[H_i+w_i(Y_i-H_i)].
$$
All components use the same weight within group i. Any square-integrable such weights make T unbiased under the null. For independent inputs write
$$
 \mathcal E(F)=E\|F\|^2+\sum_j E\|F-E_jF\|^2 ,
$$
where $E_j$ integrates out just group j. For $F=w_i$ the term at j=i vanishes.

**Lemma (product-space variance bound).**
$$
 \operatorname{Cov}(T)\preceq n^{-2}\sum_i
 \mathcal E(w_i)\operatorname{Cov}(Y_i).
\tag{1}
$$
The inequality applies even if different groups supply all the variance in different directions. A 1-Lipschitz map vanishing at zero cannot increase $\mathcal E$. In particular this holds for a norm, a projection onto an interval containing zero, and the maximum of two nonnegative numbers with a Euclidean input metric. The cost of the maximum is at most the sum of the two costs.

**Proof.** Fix a contrast and write $x_i$ for that contrast of $Y_i-H_i$ and $v_i=Ex_i^2$. The diagonal contribution at i is $v_i Ew_i^2$. Holding every group except i and j fixed, $E_{ij} x_i w_i x_j w_j=(E_i x_i w_j)(E_j x_j w_i)$. Subtract the respective conditional means of the weights inside each factor. Cauchy–Schwarz and twice the geometric mean bounded by the sum give
$$
 2|E_{ij}x_i w_i x_j w_j|
 \le v_i\operatorname{Var}_j(w_i)+v_j\operatorname{Var}_i(w_j).
$$
Sum over pairs and remove conditioning. Lipschitz contraction follows by representing each conditional variance by half the expected squared difference with an independent replacement.

The underlying identity is known. For instance [Decreusefond and Halconruy, Theorem 2.9](https://arxiv.org/pdf/1707.07915#page=7) give the corresponding formula for the divergence on independent probability spaces. Take their vector field with coordinates $x_iw_i$ and bound the trace by squared entries. The extra terms in (1) are essential. Two independent fair signs with $w_i$ the indicator that the other sign is positive give a variance ratio of $3/4$, even though each weight has second moment $1/2$.

**An equality case.** For independent, identically distributed, nondegenerate binary scalars and the same symmetric weight function of the other $n-1$ variables, the ratio of variances is **exactly** the common $\mathcal E(w_i)$. Given the other $n-2$ variables, a centered function of one binary input is proportional to that centered input. The two slopes are identical. Thus both inequalities in the proof are equalities. This fact lets one transfer a lower bound on the energy to a lower bound on actual estimation risk.

## 2. A sharp self-normalization result

Let $X_1,\ldots,X_l$ be independent mean-zero Euclidean vectors with $\|X_i\|\le1$. Let $q_i=\|X_i\|^2$, $D=\sum X_i$, $R=\sum q_i$, $B=c+R$ and $F=D/\sqrt B$. No symmetry is needed.

**Theorem 1.** For every finite dimension, every l and every such collection of laws,
$$
 E\|F\|^2\le1\quad(c\ge2),\qquad
 \mathcal E(F)\le2\quad(c\ge17/8).
\tag{2}
$$
Both lower cutoffs on positive c are best possible. Both upper bounds are sharp for any fixed finite admissible c. The same statements hold with $\|F\|$ in place of F.

### Application

Use a bound $b>0$ on the norms of $Y_i-H_i$ and form $X_i=(Y_i-H_i)/b$. At zero bound just use A. With $0<\eta\le1$, take
$$
 w_i=\min\left(1,\sqrt{\frac{\eta}{2}}\,
 \frac{\|D-X_i\|}{\sqrt{R-q_i+17/8}}\right).
\tag{3}
$$
Equations (1) and (2) imply $\operatorname{Cov}(T)\preceq\eta\operatorname{Cov}(A)$ at the null. All weights cost linear time in the size of the inputs after computing the two sums. The coefficient 2 and the regularizer are needed for the guarantee over the full class, including arbitrarily small budgets. They are not claimed optimal for one fixed budget or for a restricted family of laws.

**If variance is supplied.** For comparison, if $V\ge\sum E\|X_i\|^2$ is fixed, replace $R-q_i+17/8$ by V. The same covariance conclusion follows since both terms in $\mathcal E(D-X_i)$ are at most V. If V vanishes the null forces all residuals to be zero. The practical control uses share zero at zero numerator, one otherwise. Compare this estimate with (3) using the [menu variance](menu-geometry.md). Equation (3) needs only the bounded differences and correct group means.

### Proof of sufficiency

For a decreasing convex twice differentiable f the off-diagonal terms in $E f(B)\|D\|^2$ can be bounded by a **second difference**. In the term with $X_i\cdot X_j$ subtract the evaluations at $B-q_i,B-q_j$ and add the one at $B-q_i-q_j$. This leaves the expectation unchanged because each subtracted term lacks at least one independent centered variable in its coefficient. The resulting coefficient is the integral of $f''(B-u-v)$ over $0\le u\le q_i,0\le v\le q_j$. For $f(B)=1/B$, this is bounded by $q_iq_j$ times the integral over the unit square, since the integrand increases in each coordinate and $q_i,q_j\le1$. Also $|X_i\cdot X_j|\le1$. Thus
$$
 E\|F\|^2\le E\left[\frac R B+\frac{2R^2}{B(B-1)(B-2)}\right]
 \le E\left[\frac{R+2}{B}\right].
\tag{4}
$$
At $B=2,R=0$ use zero for the second term. The first inequality of (2) follows.

For the sensitivity term bound conditional variance by the error relative to the statistic with the observation deleted. Expand its square exactly. With
$$
 h_q(B)=\frac1{\sqrt{B(B-q)}}-\frac1B,\qquad
 g_q(B)=\left(\frac1{\sqrt{B-q}}-\frac1{\sqrt B}\right)^2
$$
the sum of deletion errors is
$$
 \frac R B-2\sum_i h_{q_i}(B)\, X_i\cdot(D-X_i)
       +\sum_i g_{q_i}(B)\|D-X_i\|^2.
\tag{5}
$$
It suffices to treat $c=17/8$. For larger c rescale every $X_i$ by $\sqrt{(17/8)/c}$.

* For the middle term, expand $D-X_i$ and subtract the coefficient at $B-q_j$ for each remaining j. In expectation this costs zero. Use
$$
 h_q(B)=\tfrac12\int_0^q B^{-1/2}(B-u)^{-3/2}\,du .
$$
The negative B derivative of the integrand, including the half, is at most $(B-u)^{-3}$. Average this bound over the two intervals of lengths $q_i,q_j$, enlarging to the unit square. Sum to bound the expected middle term in (5) above by $E[2R^2/(B(B-1)(B-2))]$.

* For the final term represent $g_q$ by the double integral of $\tfrac14(B-u)^{-3/2}(B-v)^{-3/2}$ on $[0,q]^2$. An average over independent u and v is at most the average using the same variable twice, by the nonnegative covariance of increasing functions. This remains true for the second B derivative by the product rule. Consequently
$$
 g_q(B)\le q^2 G(B),\qquad g_q''(B)\le q^2 G''(B),\qquad
 G(B)=\tfrac14\int_0^1(B-u)^{-3}\,du=\frac{2B-1}{8B^2(B-1)^2}
$$
whenever $B>1$ and $0\le q\le1$. The diagonal contribution from $\|D-X_i\|^2$ is at most $R^2G(B)$ after summing i. For the off-diagonal contribution write $X_j\cdot X_k$ with i,j,k all distinct. Apply the same double subtraction as in (4), now to $g_{q_i}$. For $R\ge9/5$, $B-2>1$ and $G''$ is decreasing. Enlarging the rectangle within this pointwise bound gives at most $q_i^2 q_jq_k[G(B-2)-2G(B-1)+G(B)]$. For smaller R use the integral on the **original** rectangle. Every denominator before taking powers is at least $B-q_j-q_k-q_i\ge c$. The differentiated integral bounds this term by $3q_i^2 q_jq_k/c^5$. These cases are applied after subtracting inside expectations, so no indicator of R is used in a centering identity.

Let $K(B)$ be $3/c^5$ for $R\le9/5$ and the second difference of G otherwise. Adding (4) and the bounds on (5) gives the expected value of an expression bounded pointwise by two,
$$
 \frac{2R}B+\frac{4R^2}{B(B-1)(B-2)}+R^2G(B)+R^3K(B)\le2.
\tag{6}
$$
For a direct rational check subtract the left side from two, substitute $R=(9/5)/(1+t)$ in the first case and $R=9/5+t$ in the second. Clear the positive denominators. The numerators have degrees eight and six, respectively, with every coefficient positive. At R zero the original inequality is immediate.

### Sharpness

Use l independent Bernoulli observations with probability $\mu/l$, centered by subtracting that probability. Take l to infinity first with positive integer $\mu$ fixed. If K is Poisson with mean $\mu$, the resulting two terms are
$$
 E f(K)^2,\qquad \mu E\left[(f(K+1)-f(K))^2\right],\qquad
 f(k)=\frac{k-\mu}{\sqrt{c+k}} .
$$
The square in the second expression is **inside** the expectation. For finite l the corresponding variance sum is $l p(1-p)$ times the mean squared one-count difference under a binomial $(l-1,p)$ count. The denominator before the limit uses $c+k(1-2p)+lp^2$. The passage to the limit follows from convergence of the binomial counts and uniformly bounded moments at every fixed order for fixed $\mu$. Replacing f by its absolute value preserves both expressions because an integer step cannot cross strictly from one side of the integer mean to the other.

As $\mu\to\infty$, respectively, the two terms are
$$
 1+(2-c)/\mu+o(1/\mu),\qquad
 1+(9/4-c)/\mu+o(1/\mu).
\tag{7}
$$
For the first expansion use the centered second, third and fourth Poisson moments $\mu,\mu,3\mu^2+\mu$ in the expansion of the denominator. For the second, with $d=K-\mu$,
$$
 \sqrt\mu(f(K+1)-f(K))
 =1-\frac{2d+c+1}{2\mu}
  +\frac{3(3d^2+(4c+3)d+(c+1)^2)}{8\mu^2}
  +O_c((1+|d|)^3/\mu^3).
$$
Use Taylor's formula for the *difference* on $|d|\le\mu/2$, or expand the derivative and integrate it over one step. After squaring the remainder contributes $o(1/\mu)$ in expectation by Poisson moment bounds. Outside this interval the Poisson probability is exponentially small and the expressions have at most polynomial growth for fixed positive c. This gives (7).

The coefficient of $1/\mu$ in their sum is $17/4-2c$. Hence every smaller regularizer fails on some finite system. To obtain a counterexample for the covariance of (3), take one additional iid group so each leave-out sample has size l. Take $\eta$ small enough to avoid clipping on this finite support and use the equality case of (1). For any fixed c the limiting energy is two, so the divisor two is also sharp. These lower bounds concern the formula as specified.

## 3. How far can the estimate move?

This bound is deterministic even under an arbitrarily wrong model. Put $k=\sqrt{\eta/2}$, and compare (3) to $w=\min(1,k\|D\|/\sqrt B)$. The common term $(1-w)\|D\|$ is at most $\sqrt B/(4k)$. The leave-out term is at most
$$
 \sum_i\|X_i\||w_i-w|
 \le \sum_i \|X_i\|
 \left(\frac{k\|X_i\|}{\sqrt B}+1-\sqrt{1-q_i/B}\right)
 \le \frac{kR}{\sqrt B}+\frac R B .
$$
The first difference changes the numerator with denominator fixed. The second follows by maximizing the difference of the two capped linear functions over a common nonnegative numerator. Thus $\|T-A\|\le (b/n)[\sqrt B/(4k)+kR/\sqrt B+R/B]$. R measures the **residual** energy. A large error in H can make it large even when all observed gains are zero. The [observed-energy rule](protocol-176.md) addresses this problem.

## 4. Limits of the interpretation

The lemma is a specialization of an existing product-space identity. [Pinelis](https://arxiv.org/abs/math/0602556) and [Walther](https://arxiv.org/abs/2109.06371) treat self-normalized or Studentized sums under different assumptions. We are proposing the joint moment and sensitivity inequality at a sharp ridge, and its translation to a sharp covariance guarantee for adaptive shrinkage. These are proposed results. No independent mathematical peer review is implied.

Correct conditional means, independence between the designated groups and fixed candidate forecasts are assumptions of this calculation. There can be many stations within one group. If training or the other folds depend on a group, conditioning on their outputs can invalidate those assumptions. Neither the lemma nor the application gives a guarantee after using the estimated gains to optimize a forecast. Measured test errors and controls remain essential.
