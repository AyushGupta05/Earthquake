# Learning how much to trust each forecast comparison

[Design](protocol-156.md) · [Regression experiment](protocol-157.md) · [Earthquake experiment](protocol-158.md) · [Conditional predecessor](predictable.md)

## Why this problem arises

A sparse calibration set may contain only one earthquake above a chosen cutoff. We can evaluate a proposed change of forecast using the observed gains or by integrating gains under a supplied distribution. The latter may have less noise and more bias. For two competing actions what matters is the error of **their difference**. Even two highly uncertain gain estimates can have a stable difference. The best amount of averaging can be different for every pair.

A second issue concerns the unit of conditioning. Suppose every station for the same event records one common label Y. The conditional distribution of Y given everything the stations saw is unique. The different single-station forecasts therefore cannot all represent it exactly. However, station A may have a correct forecast given its own inputs and station B also given its own. The tower property then gives **agreement in mean** between the measured and integrated gains for each station, provided the actions and weights use information on which its law is conditioned. This implication uses neither identical forecasts nor conditional independence of stations. Random outcome-dependent selection or weights can invalidate it.

The proposed estimator uses one common target for each group of measurements, learns a different degree of trust for each pair and reconciles the comparisons. It tracks the cumulative correction. When that correction is too large to explain as noise, it leaves the next observation uncorrected. It may correct a later observation again. The goal is an oracle comparison in the well-specified case and recovery when the model is wrong. The results below are proposed proofs. No claim is made that the actual networks or their refits meet the hypotheses.

## 1. Statistical experiment

Consider n independent groups. Group i supplies two random vectors $Y_i,H_i$ in a known linear subspace of a finite-dimensional Euclidean space, and $X_i=Y_i-H_i$. Think of Y as measured gains and H as model-based gains. The two vectors within a group can depend arbitrarily on each other. Their distributions may vary across i. Assume fixed coordinate bounds $|Y_{ik}|,|H_{ik}|\le a_k$, let $a^2=\sum_k a_k^2>0$ and $b=2a$. Use P for the orthogonal projection onto the given subspace. For unconstrained vectors take P equal to the identity.

Our target is $\theta=n^{-1}\sum_i E Y_i$. Write $A=n^{-1}\sum_i Y_i$ and $R(T)=E\|T-\theta\|^2$. Under the null

$$
E X_i=0\quad\text{for each group }i .
$$

The null only concerns the gains. We do not require H to be the conditional expectation of Y. The comparison risk under this null is

$$
R_*=\min_{t\in[0,1]^p}R\left(A-\frac1n\sum_i\operatorname{diag}(t)X_i\right).
$$

This is the best fixed coefficient per coordinate, with the true sampling law known. It includes both endpoints and all common scalar blends. The comparator is evaluated before projection. Its risk can be lower than that of any common scalar. We do not claim an oracle bound against all possible matrices, or against the best population coefficients reoptimized taking account of projection.

## 2. Rule

Apply the following procedure in any order independent of the realized observations. In one coordinate, write $y_i,h_i,x_i$ for the respective components. Define

$$
q_i=\sum_{j\le i}x_j^2,\qquad c_i=\sum_{j\le i}y_jx_j,\qquad
m_i=\max_{j\le i}\max(y_j^2,h_j^2)
$$

with all three initially zero. The proposed coefficient of the model for group i is

$$
t_i=\left[\frac{c_{i-1}+m_{i-1}}{q_{i-1}+m_{i-1}}\right]_{[0,1]}.
$$

Use one at zero denominator. For the vector of such coefficients, let $D_i=P\operatorname{diag}(t_i) X_i$. At step i, either keep this correction or discard it. Let $I_i\in\{0,1\}$ indicate keeping it. The decision is made **before** seeing group i. Define the running quantities

$$
S_j=\sum_{i\le j}I_iD_i,\quad Q_j=\sum_{i\le j}\|X_i\|^2,\quad
U_j=\sum_{i\le j}\frac12\left(\|Y_i\|^2/a^2+\|X_i\|^2/b^2\right).
$$

The last two sums take in all observations, even those with discarded corrections. For $k=0,\ldots,\lceil\log^2(4+4\sqrt n)\rceil$ let $r_k=\exp(\sqrt k)/4$ and $p_k=1/[(k+1)(k+2)]$. Keep the correction when $\|S_{i-1}\|\le B(Q_{i-1},U_{i-1})$ where

$$
B(Q,U)=\min_k\left\{ b(1+r_k)\log\left(\frac{2(1+U)}{p_k}\right)+\frac{Q}{2br_k}\right\}.
$$

Return $T=A-S_n/n$. A convex average over several outcome-independent orders inherits the bounds below. If $a=0$ return zero.

## 3. Oracle comparison at mean agreement

**Theorem 1.** At the null, T is unbiased. With $\bar q=E Q_n/a^2$ and $\bar u=E U_n$,

$$
R(T)\le R_*+\frac{a^2}{n^2}
\left(27+4\log(1+\bar q)+4\log(1+\bar u)\right).
$$

In particular this requires no matrix inversion. The allowance concerns the squared norm of the whole vector. The bound $a^2$ is the sum of squared coordinate envelopes, which can grow with dimension.

### Part A. Cost of learning the coefficients

In a single coordinate write $\ell_i(t)=(y_i-t x_i)^2$ and $f_i(t)=\ell_i(t)+(m_i-m_{i-1})(1-t)^2$. Then $t_{i+1}$ minimizes $F_i=\sum_{j\le i}f_j$ over the interval. The usual follow-the-leader induction gives $\sum_i f_i(t_{i+1})\le\min_t F_n(t)$. We record the stability step to handle the adaptive regularizer and a possibly zero denominator.

Let $\delta_i=m_i-m_{i-1}$. For any t in the interval $|f'_i(t)|\le2(\sqrt{m_i}|x_i|+\delta_i)$ by convexity of the range of $y_i-t x_i$. The derivative of $F_i$ has slope $2(q_i+m_i)$. The two interval optimality conditions, at $t_i$ for $F_{i-1}$ and at $t_{i+1}$ for $F_i$, therefore give

$$
|t_i-t_{i+1}|\le
\frac{\sqrt{m_i}|x_i|+\delta_i}{q_i+m_i}.
$$

At zero denominator the two choices coincide and the cost is zero. If d is the bound $a_k$ of the coordinate, it follows that

$$
f_i(t_i)-f_i(t_{i+1})\le
\frac{4m_i x_i^2+4\delta_i^2}{q_i+m_i}
\le\frac{4d^2x_i^2}{q_i+d^2}+4\delta_i .
$$

Drop zero coordinates. Summing and integrating $1/(q+d^2)$ over the increments of q bounds the regret in ordinary squared loss by $5d^2+4d^2\log(1+q_n/d^2)$. Jensen's inequality with weights $d^2/a^2$ bounds the total regret by $5a^2+4a^2\log(1+Q_n/a^2)$.

At the null, the unprojected vector $Y_i-\operatorname{diag}(t_i)X_i$ has conditional mean $E Y_i$ given the past. The centered contributions are martingale differences. Their squared errors therefore add in expectation, with the same centering term $\sum_i\|E Y_i\|^2$ for every fixed competing coefficient. Projection can only decrease the squared distance to $E Y_i$ in the subspace. Thus the deterministic regret inequality, divided by $n^2$ and averaged, gives the desired oracle comparison for the always-accept procedure with the first $5+4\log(1+\bar q)$ units of the allowance. The coefficients use all past data in either procedure.

### Part B. Price of deciding to discard corrections

For $0<\lambda<1/b$, the process

$$
Z_j(\lambda)=\cosh(\lambda\|S_j\|)
\exp\left(-\frac{\lambda^2 Q_j}{2(1-\lambda b)}\right)
$$

is a nonnegative supermartingale at the null. Here $I_i$ and $t_i$ are predictable, so $V_i=I_iD_i$ has conditional mean zero and $\|V_i\|\le\|X_i\|\le b$. We give the one-step justification because the sum of **observed** squared norms is random.

With $z=\lambda\|S_{i-1}\|$, $q=\lambda\|V_i\|$ and c the cosine of the angle between these vectors, convexity of $\cosh\sqrt u$ for $u\ge0$ gives

$$
\frac{\cosh(\lambda\|S_{i-1}+V_i\|)}{\cosh z}
\le\cosh q+c\,\tanh z\,\sinh q .
$$

Indeed $\cosh\sqrt u$ has a power series with nonnegative coefficients and the secant at the angle endpoints bounds its value. Use zero cosine if either vector vanishes. The right-hand side is a convex combination of $e^q$ and $e^{-q}$ with signed weight $c\tanh z$. For $0\le q<1$, $e^{\pm q}\exp(q+\log(1-q))\le1\pm q$ by direct evaluation and $\log((1+q)/(1-q))\ge2q$. Also $-q-\log(1-q)\le q^2/(2(1-q))$. The penalty increment in Z is at least that large. Hence the ratio of successive values of Z is at most $1+q c\tanh z$. The extra term is conditionally mean zero because it is linear in $V_i$ for fixed $S_{i-1}$. This proves the claim.

Take $\lambda_k=1/[b(1+r_k)]$. The sum $Z_j=\sum_k p_k Z_j(\lambda_k)$ has expectation at most one. At a rejection, $\cosh v\ge e^v/2$ gives $Z_{i-1}>1+U_{i-1}$ from the defining radius, using a minimizing k. The process follows the **actual accepted path**, so this step remains valid even though a discarded correction can be followed by an accepted one.

Set $u_j=E U_j$. The increments of U are independent in $[0,1]$. Markov's inequality for Z and the bounded-variable multiplicative Chernoff lower tail give

$$
\Pr(I_i=0)\le 2/(1+u_{i-1})+\exp(-u_{i-1}/8).
$$

To see this, split at $U_{i-1}<u_{i-1}/2$. For the lower tail use $E e^{-s\Delta U}\le \exp[(e^{-s}-1)E\Delta U]$ at $s=\log 2$.

On a rejection replace the projected contribution by $Y_i$. This can add at most its second moment, multiplied by the rejection probability, because the rejection is determined before i. The conditional means agree and the subtracted squared terms are nonnegative. Now $E\|Y_i\|^2\le2a^2(u_i-u_{i-1})$. For a positive decreasing function f, $\sum_i f(u_{i-1})(u_i-u_{i-1})\le \int_0^{u_n}f(s)\,ds+f(0)$ since all increments are at most one. The extra risk is consequently bounded by $a^2[22+4\log(1+\bar u)]/n^2$. Adding the bounds proves Theorem 1.

## 4. What if the mean agreement assumption fails?

**Theorem 2.** Without any assumption on mean agreement, for every data path,

$$
\|T-A\|\le \{B(Q_n,U_n)+b\}/n.
$$

Consider any sequence $0<\pi\le1$ with $m=n\pi\to\infty$. In the class above suppose $\sum_i E\|Y_i\|^2$ and $\sum_i E\|X_i\|^2$ are both at most $a^2m$. Among estimators satisfying the null oracle comparison of Theorem 1, the minimax worst-case squared norm risk is

$$
(2+o(1))\, a^2\pi\log(n\pi)/n .
$$

Here the class includes the scalar case, or the identity projection and arbitrary vectors under the stated coordinate envelopes. The upper bound holds with arbitrary stated subspaces. The lower bound does not assert that a fixed physical network or a given collection of dependent pairs achieves the worst case. Neither $\pi$ nor the variance of the observations is an input to the algorithm. At the null the allowance can be as small as order $\log(1+n\pi)/n^2$ in units of $a^2$.

### Upper bound

At the last accepted correction the preceding norm is at most $B(Q_n,U_n)$ by monotonicity. The increment adds at most b. If no correction is accepted then S is zero. This proves the pathwise comparison.

For every fixed $\epsilon>0$ there is a universal finite $C_\epsilon$ with

$$
B(Q,U)\le(1+\epsilon)\sqrt{2Q\log(e+U)}
+C_\epsilon b\log(e+U)
$$

on every attainable pair $(Q,U)$. To verify, put $L=\log(e+U)$ and $r_*=\sqrt{Q/(2b^2 L)}$. We have $Q/b^2\le 2U$ and $Q/b^2\le n$. The last grid point is at least $1+\sqrt n$. For bounded $r_*$ take the first point and absorb the bound into $C_\epsilon$. As $r_*$ grows, the first grid value $r_k$ at or above $r_*$ satisfies $r_k/r_*\to1$ because $\sqrt{k+1}-\sqrt{k}\to0$. Its index is $O(\log^2(e+U))$, so $\log(2(1+U)/p_k)/L\to1$. These estimates are uniform beyond a sufficiently large $r_*$ determined by $\epsilon$. Substitution into the radius gives the bound.

By independence across groups, writing $U_{-i}$ for the sum excluding i,

$$
E[Q_n\log(e+U_n)]\le
\sum_i E\|X_i\|^2\,E\log(e+1+U_{-i})
\le a^2m\log(e+1+m).
$$

Here $E U_n\le m$ and $0\le U_n-U_{-i}\le1$. Also $E\log^2(e+U_n)\le\log^2(e+m)$ by concavity. Therefore

$$
n\sqrt{R(T)}\le a\sqrt m+b+(1+\epsilon)a\sqrt{2m\log(e+1+m)}
+C_\epsilon b\log(e+m).
$$

This uses the triangle inequality in mean square, the pathwise comparison and $n^2R(A)\le a^2m$. Divide by $a\sqrt{m\log m}$, let m diverge and then decrease $\epsilon$ to zero. The upper constant is two.

### Lower bound

Take $H_i=0$ and $Y_i=aZ_i$ in one dimension. Under the null the independent signs $Z_i$ are each +1 or −1 with probabilities $\pi/2$ each and zero otherwise. The oracle takes $t=1$ and has zero risk. Thus every estimator satisfying the oracle inequality has null risk at most $C a^2\log(e+m)/n^2$ for an absolute C. In a fixed-dimensional identity problem the same construction works along the unit vector of coordinate bounds divided by a.

Change the sign probabilities to $\pi(1\pm\rho)/2$ with $\rho=\sqrt{2(1-\delta)\log m/m}$ for fixed $\delta\in(0,1)$. All the moment constraints are unchanged. The new target is $\theta=a\pi\rho$. As in the [likelihood calculation](predictable.md#4-sharp-leading-constant), the alternative log likelihood ratio has mean $(1-\delta+o(1))\log m$ and variance $O(\log m)$. For fixed $\eta>0$, the null probability of $|T|>\eta\theta$ is $O(1/m)$ by the risk constraint. Below the likelihood cutoff $(1-\delta/2)\log m$ the change of measure amplifies this by at most $m^{1-\delta/2}$. The remaining alternative probability goes to zero by Chebyshev's inequality. Consequently the alternative risk is at least $(1-o(1))(1-\eta)^2\theta^2$. Let $\eta,\delta$ decrease to zero after the limit. This establishes the lower constant.

The cost comes from the **constraint** at well-specified laws. A always has worst risk at most $a^2\pi/n$ in this class and may fail the oracle requirement by a large factor. An estimator with a smaller risk near one alternative can have too much risk at a different law. Sharp asymptotics do not imply a finite-sample win.

## 5. Turning a table of pair differences into consistent gains

For m actions let $B$ map a score vector z to coordinates $(z_j-z_i)/\sqrt m$ over $i<j$. Direct expansion gives $B^\top B=I-\mathbf1\mathbf1^\top/m$. Thus $BB^\top$ is the orthogonal projection onto consistent differences. Given the predicted differences d, the least-squares vector with zero sum is $B^\top d$. Subtract its reference component from every entry to express unnormalized gains relative to that action. A change of reference alone cannot change the implied pair differences. Fitting different mixing coefficients against a single designated reference lacks this symmetry.

The calculation needs no dense edge-by-edge matrix. For each pair, add its contribution to j and subtract it from i, dividing by $\sqrt m$. The norm of this centered score vector equals the norm of the projected differences. The average squared error over ordered pairs, including self comparisons, is twice the variance of the errors in the recovered scores with divisor m. It equals $2/m$ times the squared norm in the projection space. The theorem therefore concerns precisely this loss up to a known factor.

There are two separate learning problems, one for average gains and one for high gains. The learner applies a high indicator to **the observation**, not the forecast. The probability of reaching the cutoff enters when integrating under the supplied law. If the assumed distribution is poor for the rare cases, a small conditional variance estimate is not evidence that borrowing from it is helpful. The method above uses observed cumulative errors to limit large corrections in any direction.

The analysis treats the true target of each fixed candidate as given. It permits dependence inside groups but requires independence across groups and mean agreement within each of them for the oracle comparison. Calibration weights depending on unknown outcomes, shared fitted models across folds, adaptive selection after trying many rules and refitting before evaluation all matter. The individual test predictions use one prefix. A statement about the quality of an estimated comparison does not establish the quality of the chosen action under drift.

## 6. Where prior research comes closest

The estimation problem sits between variance reduction with a valid auxiliary source and adaptation when that source has unknown bias. I searched for versions with learned control variates, misspecification, auxiliary predictions, sequential least squares, matrix-valued risk, constrained adaptation and paired ranking. The [earlier comparison](predictable.md#7-relationship-to-existing-work) covers the conditional case. The following work limits the claims about this extension.

| Closest work | Implication for the claim |
|---|---|
| [Henderson and Simon](https://people.orie.cornell.edu/shane/pubs/HendersonSimon.pdf), [Leluc, Portier and Segers](https://arxiv.org/abs/1906.10920) | Learning a variance-reducing coefficient by regression already has extensive precedent. Here the control is a vector of differences with zero mean only on a specified collection of laws. The analysis also has to account for loss of that property. |
| [Gaillard et al.](https://proceedings.mlr.press/v98/gaillard19a.html) | Online least squares and logarithmic regret are established. The temporal distinction here is important. Reading the current residual before setting its coefficient can introduce bias. A regret bound alone need not protect estimation under misspecification. |
| [Jiang, Lim, Yao and Ye](https://arxiv.org/abs/0811.1067) | Estimating consistent scores by projection of pairwise comparisons is HodgeRank. We use its complete-graph form. The projection and the inconsistency residual are established constructions. |
| [PPI++](https://arxiv.org/abs/2311.01453) and [prediction-powered adaptive shrinkage](https://proceedings.mlr.press/v267/li25ak.html) | Predictions can improve precision, and the amount of borrowing can be learned. Our statistical experiment supplies paired measured and predicted gains, without a second sample of unlabeled features. Misspecification can bias the target directly. |
| [Chen, Zhang and Ye](https://arxiv.org/abs/2109.10522) | Anchored thresholding for combining observational and randomized estimators is a particularly close functional alternative. It adapts to unknown bias and has rate results. A sensible test is whether learning a separate control for each action gains enough over a threshold on the final difference. |
| [Armstrong, Kline and Sun](https://arxiv.org/abs/2305.14265) and [Yao and Yin](https://arxiv.org/abs/2612.21641) | Their efficiency–robustness questions and minimax comparisons substantially overlap the motivation. The present target is a finite additive allowance at agreement with a best fixed blend, followed by the sharp price away from agreement under an aggregate second-moment condition. |
| [Howard et al.](https://arxiv.org/abs/1808.03204) and [Martinez-Taboada and Ramdas](https://arxiv.org/abs/2409.06060) | Time-uniform exponential inequalities and empirical Bernstein bounds for a vector are prior work. The new use proposed here is to bound the **expected cumulative cost of withholding corrections**, while allowing later corrections on the same path. |
| [Brown and Low](https://doi.org/10.1214/aos/1032181166), [Duchi and Ruan](https://proceedings.mlr.press/v130/duchi21a.html) | The local risk constraint and change of measure borrow from constrained-risk theory. Even the logarithmic rate has close analogues in adaptive estimation. |

The candidate contribution is the joint statement in Theorems 1 and 2. It combines a finite-sample, unbiased comparison with all fixed coordinate blends under agreement of group means, a deterministic deviation bound, and sharp adaptation to unknown effective sample size under arbitrary departures from agreement. It would be weak to claim priority for least squares, controls, betting, a projection, or a claim of universality in earthquake early warning. The reading is targeted. It cannot exclude an equivalent recent result.

## 7. Checks

[Exact and numerical results](paired-checks.md) include a shared-label case, a misspecified prior, comparisons with a single reference and a dynamic calculation of the risk for sparse signs. The three [experiment protocols](protocol-156.md) were committed [before this study's evaluations](https://github.com/AyushGupta05/Earthquake/commit/41bffc2eb56df726980b669cc903c84eb2fc68e4). These are development studies on familiar populations.
