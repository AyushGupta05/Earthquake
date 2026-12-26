# When three benchmarks give the same answer as one

[Question](protocol-196.md) · [Three-benchmark frontier](three-benchmarks.md) · [Numerical checks](strata-checks.md)

In the first six smaller retraining comparisons the new optimization left the errors exactly unchanged. A method that can do something a simple average cannot do on a toy design might still reduce to the average on common regression problems. Here is a sharp explanation in terms of how concentrated the information about large labels is.

We keep the notation of [P191](three-benchmarks.md). $L$ and $H$ are vectors of low and high gains, using the same overall normalization. All comparisons, including this one, are relative to a reference in the menu. $E$ denotes an average over the design, with positive row masses. The goal here is to understand the **optimized certificates**. No theorem below says a higher certificate implies a lower realized error on new data.

## 1. A representation that rules out improvement

Fix a positive price $\rho$ on high gain. The common lottery has maximum weighted value
$$
 M_\rho=\max_j [L_j+(1+\rho)H_j] .
$$
For clarity we first allow the two gains to have either sign. Write $V_\rho$ for the supremum of $A+\rho B$ using the three distributions. Suppose all the actions are at or below the cutoff T at every design row. If the high vector has a representation
$$
 H_j=E[\alpha(X)(q_j-r)],\qquad 0\le\alpha(X)\le\frac{1}{2+\rho},
 \tag{1}
$$
then **$V_\rho=M_\rho$**. The constant $1/(2+\rho)$ is the best possible uniform guarantee. The representation, if it exists, need not be the actual conditional probability. For true gains below the cutoff, the conditional probability of a large label is one such representation, before imposing the upper constraint. A low unconditional prevalence alone does not suffice.

**Proof.** Let $x=m_\lambda$, $y=m_\mu$, $h=m_\theta$ denote the three mean forecasts at a row. Let $K$ and $J$ be the ordinary and high charges for the reported forecast z. Because all forecasts are below or at T, the ordinary charge is at least $|z-x|$ and at least $y-z$. The high charge is at least $h-z$ and at least zero. Thus
$$
 y-x\le 2K,\qquad h-x\le K+J,\qquad K,J\ge0.
$$
Using (1), relative to using $\lambda$ in all roles we obtain
$$
 \begin{aligned}
 A+\rho B-[L+(1+\rho)H]\lambda
 &\le E[\alpha(y-x+\rho(h-x))-K-\rho J]\\
 &\le E[((2+\rho)\alpha-1)K-\rho(1-\alpha)J]\le0 .
 \end{aligned}
 \tag{2}
$$
Every common lottery is feasible in the larger class. This proves equality.

With a uniform strict margin in (1), equality requires $K=J=0$ and $z=x$ on every row. Thus an optimal certificate is attained by the point average of a common optimizing distribution. If the maximizing common distribution is not unique, different averages may give different point predictions. The conclusion applies only on the design. It need not hold after changing the distribution of forecasts, even when the same fitted coefficients are retained.

### Consequence for the geometric mean and for approximate fits

Let $(a,b)$ be an optimal strictly positive pair for the common lottery under $U=(a^2 b)^{1/3}$. It also maximizes the tangent with $\rho=a/(2b)$. Indeed any strict improvement of the tangent would improve U along a sufficiently short movement towards that lottery, even if its end had a negative coordinate. Thus (1) at this price implies equality of the best products. The converse also holds with **value equality** $V_\rho=M_\rho$ in place of (1), because the larger certificate region is convex. If two positive pairs have the same optimal product in a convex region then they coincide by strict concavity of $2\log a+\log b$.

For any positive common incumbent, even a rounded optimizer, put $d=M_\rho-a-\rho b\ge0$. If $V_\rho-M_\rho\le e$, concavity gives
$$
 U_{\rm new}-U(a,b)\le \frac{2U(a,b)}{3a}(d+e).
 \tag{3}
$$
So an upper estimate with a nonzero error can also be useful.

## 2. A sharp construction with a positive common optimum

Fix $p>1/(2+\rho)$ up to one, pick $0<\alpha_0\le\min(p,1/4)$, and use T=3 with reference zero. Use the following **unnormalized** masses. Divide all gains by their sum at the end.

| Mass | Label law | A | B | C |
|---:|---|---:|---:|---:|
| 1 | always 1 | 1 | 0 | 0 |
| $\delta$ | 3 with probability p, otherwise 0 | 0 | 2 | 1 |
| $w=1/(1+2(\rho-1)\alpha_0)$ | 3 with probability $\alpha_0$, otherwise 0 | 1 | 1 | 1 |

Let $D=(2+\rho)p-1>0$. With $0<\delta<1/(2D)$, A is the unique maximizing common action at the given price. The second row contributes $2\delta D$ for B and $\delta D$ for C, which cannot compensate the loss of one on the first row. The reference also loses. Action A has strictly positive ordinary and high gains in ratio $2\rho$, because $1+w(2\alpha_0-1)=2\rho w\alpha_0$. Thus it maximizes the product too.

Use A for the low comparison, B for the high part of the ordinary comparison and C for the high comparison. The reported forecast is one everywhere. The first and third rows have no charges. On the second, the ordinary charge is one and the high charge zero. The improvement over A at the given price is $\delta D>0$ before normalization. A short segment from A towards this lower pair therefore strictly improves the product. The largest conditional high probability is p. This proves sharpness at every positive price with a nondegenerate common optimum.

## 3. An exact diagnostic when all forecasts are below T

For the same three means put $d=y-x$, $e=h-x$ and $\gamma=\min(1,\rho)$. By (1)–(3) of P191 the minimum weighted charge is
$$
 C+\gamma D=\tfrac12d_+ +\gamma(e-\tfrac12d_+)_+
 =\max_{u,v\ge0,\ v\le\gamma,\ 2u+v\le1} (ud+ve).
 \tag{4}
$$
The first equality uses $c=x+d_+/2$ and the fact that the upper endpoint of the high interval is at least T. For the last equality choose v first and spend the remaining allowance on u when d is positive.

Write $\bar q$ for the vector $q-r$. On a finite design, allow one feasible pair $(u,v)$ per row and form three vectors
$$
 F=L+E[(u+v)\bar q],\qquad
 G=H-E[u\bar q],\qquad R=\rho H-E[v\bar q].
$$
Then the **exact** supporting value is
$$
 V_\rho=\min_{(u,v)} \left(\max_j F_j+\max_j G_j+\max_j R_j\right).
 \tag{5}
$$
Insert (4) in the criterion and interchange a maximum over three simplices and a minimum over a product of compact polygons. Both sides are affine in each player's variables. Maximizing over each simplex gives (5). The sum $F+G+R$ is $L+(1+\rho)H$. Thus equality with $M_\rho$ holds **if and only if** some feasible allocation gives the three vectors a common maximizing index. Equivalently every maximizing index of the sum maximizes all three at a minimizing allocation with equality. In (1), $u=\alpha$ and $v=\rho\alpha$ work because $G=R=0$. The exact condition need not require either vector to vanish.

In particular, if the two ordinary roles are tied, then $d=0$. To rule out a benefit in this restricted comparison it is enough to have $\rho\alpha\le\min(1,\rho)$. This restriction can stop moving earlier than the unrestricted rule.

## 4. Approximate representation and crossing the cutoff

For any design and any choice $0\le\alpha\le1$, define
$$
 \epsilon_j=H_j-E[\alpha(q_j-r)],\quad
 \Delta=\max_j q_j-\min_j q_j,\quad
 R_+=\max_j(q_j-T)_+,\quad \xi=(2+\rho)\alpha-1 .
$$
A sufficient upper estimate is
$$
 0\le V_\rho-M_\rho\le
 (1+\rho)\big(\max_j\epsilon_j-\min_j\epsilon_j\big)
 + E[\xi_+\Delta+(-\xi)_+ R_+] .
 \tag{6}
$$
The two inequalities about $y-x$ and $h-x$ in (2) still hold because $K$ always dominates $z-x$ and $y-z$. While $K$ can now be negative, it is at least $(l_\lambda-m_\lambda)/2=-\sum\lambda_j(q_j-T)_+$. The P191 solution lies in the range of the forecasts, so $K\le\Delta$ by the reverse triangle inequality. Also $J\ge0$. Apply (2) with these bounds and with the residual vector, whose range controls any difference between two probability averages. This proves (6). The bound can be tightened by retaining the actual maximizing low action inside the calculation.

For exact conditional high probabilities and true gains, the residual has a concrete source. The identity $|q-Y|=Y-q+2(q-Y)_+$ gives
$$
 \epsilon_j=-2E[1_{\{Y\ge T\}}((q_j-Y)_+-(r-Y)_+)].
$$
Thus the residual range is at most $2E[\alpha R_+]$. This can improve on a bound in terms of an unconditional maximum.

### An independent allocation for all menus

This version works across the cutoff. Use reference-centered forecasts $x=q-r$ and the transformed vectors $l=x-2(q-T)_+$ and $u=x+2(T-q)_+$. At each row put weights $a,b,c,d$ on the four affine bounds for the ordinary charge, in the order $z-m_\lambda,l_\lambda-z,m_\mu-z,z-u_\mu$, with z also centered. Put weights $e,f$ on $m_\theta-z,z-u_\theta$ for the high charge. All weights are nonnegative, with
$$
 a+b+c+d=1,\qquad e+f\le\rho,\qquad a+d+f=b+c+e .
$$
For use in (5), the corresponding vectors are
$$
 L+E[ax-bl],\quad H+E[du-cx],\quad \rho H+E[fu-ex] .
$$
Minimize the sum of their maxima as before. The equality of slopes removes the unbounded decision z in the linear-program dual. For any feasible weights the result bounds the primal, and strong linear-program duality gives equality because the primal has a finite maximum. One can restrict z to the range of the forecasts without losing an optimal solution, but here it is simpler to leave it free. The zero lower bound on the high charge accounts for the inequality on $e+f$. In the below-cutoff case the smaller polygon can be embedded with $c$ and $e$ playing the roles of the two coordinates in (4), $d=f=0$, $a=(1+e)/2$ and $b=(1-e)/2-c$.

### Prediction distance

Under (1) with $\xi\le-\tau<0$, the shortfall from the best common value bounds the average movement from the chosen low mixture. For any feasible pair and its reported forecast, (2) gives
$$
 E|z-m_\lambda|\le \frac{M_\rho-A-\rho B}{\tau}.
$$
There is no assurance that the chosen low mixture is close to a particular previous mixture. If a single common vertex j beats every other action in the tangent by at least $\sigma>0$, the same shortfall bounds $1-\lambda_j$ after division by $\sigma$. The distance to that vertex is bounded by adding $\|\Delta\|_\infty(1-\lambda_j)$ to the first estimate.

## 5. Limits

The full probability law at a station may be much more concentrated than catalogue prevalence suggests. In particular, a tiny fraction of records can have strong evidence of a large event. The actual P153 estimates combine observed and fitted information and need not be moments of any common law. Equality of forecasts does not establish (1). The testable direction goes from the geometry of supplied quantities to a restriction on possible changes. The [earlier references on minimax aggregation](three-benchmarks.md#9-prior-work-and-limits-on-novelty) cover the general linear-program minimax technique. The proposed contributions here are the particular polygon, the sharp price-dependent probability threshold and the constructed separation for any larger threshold.
