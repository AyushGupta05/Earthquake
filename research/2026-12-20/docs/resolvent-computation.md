# How many evaluations does the evidence average need?

[Computational question](protocol-187.md) · [Statistical result](resolvent.md)

The switch uses $G=\int_0^1\prod_{j=1}^k(1-u+u L_j)\,du$ on each panel of other groups. We want a **single list of nodes and weights**, independent of the factors. They can be reused for all deletions and all test columns at that k. The question is the number of calls to the product at a scalar u. An algorithm allowed to inspect all the factors and directly compute a different representation is outside this model.

## Statement

Let $k\ge1$ and let the factors be arbitrary finite nonnegative numbers. Among fixed quadrature rules with positive weights summing to one, write $m(k,\epsilon)$ for the minimum node count giving relative error at most $\epsilon$ uniformly over these products.

* Exactness needs and admits $\lceil(k+1)/2\rceil$ nodes. Within the family of probability mixtures of bet fractions, multiplied by the proposed optimal covariance budget and clipped at one, the same count is necessary for exact statistical optimality. One common mixing measure optimal at all k must be uniform.
* **Proposed rate.** For $0<\epsilon\le1/16$,
$$
 m(k,\epsilon)\asymp
 \min\left\{ k,\sqrt{k\log(1/\epsilon)}\right\}.
\tag{1}
$$
The constants are absolute. The lower bound allows signed quadrature weights. The upper bound uses a composite rule in angular coordinates. A simpler single Gauss rule has a slightly weaker certified dependence on k but better constants here.
* A relative bound controls the covariance result after a small explicit adjustment. The numerical examples distinguish mathematical integration error from roundoff in the nodes, weights and products.

## 1. Fixed-degree reduction

Let $B_{s,k}(u)={k\choose s}u^s(1-u)^{k-s}$. Products are nonnegative linear combinations of these k+1 Bernstein basis polynomials. Conversely set s factors to M and the rest to zero, divide the product by $M^s$, and let M tend to infinity. The resulting polynomial is $B_{s,k}/{k\choose s}$. Thus the problem is equivalent to integrating every $B_{s,k}$ to absolute error at most $\epsilon/(k+1)$, since each integral equals $1/(k+1)$. Equivalently, a discrete mixing law for a binomial probability should yield all k+1 counts within a relative factor $\epsilon$ of uniform.

For exactness all polynomials up to degree k must be integrated exactly. An m-point rule fails on the squared monic polynomial vanishing on its nodes if $2m\le k$. Gauss–Legendre quadrature gives the matching upper bound.

Now suppose only that a probability mixture $\nu$ in place of the uniform law in [the optimal response](resolvent.md) attains the same covariance and switching threshold with the same multiplier $C_k(t)$ at one fixed $t>0$. On the binary lower example the unique symmetric minimizer has weight strictly below one on each possible number s of successes less than k. So $\nu$ must agree with the uniform law on the integrals of
$$
 (1-u)^{k-s}(1-u+u/p)^s,\qquad 0\le s<k .
$$
These k polynomials have distinct orders of vanishing at one and span the polynomials of degree at most k vanishing there. Including the constant one therefore forces every required moment. Over all k the density of polynomials in continuous functions on the compact interval identifies the uniform probability measure.

## 2. A useful direct bound for Gauss–Legendre quadrature

Let $Q_m$ be the m-node Gauss–Legendre rule on $[0,1]$. For $2m\le k$ a uniform relative bound is
$$
 \delta_m=\frac{4(k+1)\exp(-2m^2/k)}{1-\exp(-2m/k)} .
\tag{2}
$$
To see this use the ellipse $u=(2+z+z^{-1})/4$ with $|z|=e^h$, where $|u|+|1-u|=\cosh h$. On this ellipse $|B_{s,k}|\le(\cosh h)^k\le\exp(kh^2/2)$. The Laurent coefficients of the polynomial in z of both signs, at order j in absolute value, are bounded by $\exp(kh^2/2-jh)$ by the contour formula and symmetry. Keeping orders up to $2m-1$ gives a polynomial of that degree in u and a uniform remainder at most $2\exp(kh^2/2-2mh)/(1-e^{-h})$. Positive quadrature of unit mass and the integral each contribute at most that error. Multiply by $k+1$ and set $h=2m/k$. At $2m>k$ use exactness.

For the high-precision calculations the target decreases with k. We use the smaller of the count certified by (2) and the exact count. The next two arguments address arbitrary values of the tolerance. Neither is needed to use (2).

## 3. Upper bound in (1) without a logarithm of k

Put $n=k+1$, $u=\cos^2(\theta/2)$ and $0\le\theta\le\pi$. Up to the positive binomial constant, the transformed integrand for index s is
$$
 f(\theta)=\cos^{2s+1}(\theta/2)\sin^{2(k-s)+1}(\theta/2).
$$
The sine and cosine from the differential are included. Let M be the maximum and $\theta_0$ the maximizing point. We need two elementary estimates,
$$
 f(\theta)\le M e^{-n(\theta-\theta_0)^2/4},
 \qquad
 \int_0^\pi f(\theta)\,d\theta\ge e^{-1/2} M/\sqrt n .
\tag{3}
$$
The first follows by twice differentiating $\log f$, whose second derivative is at most $-n/2$. At the mode the squares of cosine and sine are the two exponents divided by $2n$. Thus both functions are at least $1/\sqrt{2n}$ there. Within $1/(2\sqrt n)$ of the mode they remain at least half their modal values, by their derivative bounds. The interval is inside $[0,\pi]$. On it the second derivative of $\log f$ has magnitude at most $4n$. Taylor's theorem gives the second inequality.

Fix an integer $1\le r\le n$. Divide $[0,\pi]$ into $J=\lceil\pi\sqrt{n/r}\rceil$ equal intervals of length h. Use r-point Gauss quadrature on each in the angular coordinate. This constructs **the same u nodes and weights for every s**, using the Jacobian at each node. Initially the weights need not sum to one. We have
$$
 r/2\le n h^2\le r .
$$

Consider a disk of radius h about an interval midpoint c. For $\theta=x+\mathrm i y$ in it,
$$
 |f(\theta)|=(\cosh y)^n f(\theta'),\qquad
 \theta'=\arccos(\cos x/\cosh y).
$$
The folded real angle $\arccos(\cos x)$ is within h of c. Its distance from $\theta'$ is at most $|y|$, since the absolute derivative of $\theta'$ in y is at most one. By (3), on the disk we have
$$
 |f|\le M e^{r/2}
        \exp[-n(|c-\theta_0|-2h)_+^2/4].
$$
Truncate the Taylor series at degree $2r-1$. On the interval, whose radius is h/2, the Cauchy bound gives an error at most $2^{1-2r}$ times this disk bound. The difference between quadrature and integral is at most twice h times the error. The sum of the Gaussian factors over the midpoints is at most $6+2\sum_{j\ge1} e^{-j^2/8}<12$ by grouping centers by distance in multiples of h. Hence by (3) the relative error is at most
$$
 96\sqrt r \exp[-(2\log 2-1/2)r] .
\tag{4}
$$
This also bounds the error in total mass by summing the Bernstein basis. Normalizing the weights changes a relative bound $\delta<1$ to at most $2\delta/(1-\delta)$. Taking r of order $1+\log(1/\epsilon)$ suffices, giving $Jr=O(\sqrt{nr})$ nodes. Whenever r would exceed n use exact quadrature. Taking the cheaper rule proves the upper rate.

## 4. Lower bound

We give details to avoid relying on numerical conditioning near the endpoints. Suppose the rule has m nodes. If $m>k/8$ the order lower bound already holds. Otherwise construct a degree at most $4m$ polynomial Q which vanishes on all the nodes, is nonnegative, and satisfies
$$
 \|Q\|_{L^2[0,1]} \le 6\int_0^1 Q,\qquad \int_0^1 Q>0.
\tag{5}
$$
In the same angular coordinate use the $2m$ functions $\sqrt 2\sin(j\theta)$, $1\le j\le2m$, orthonormal under $d\theta/\pi$. Take an orthonormal basis of coefficient vectors whose linear combinations vanish on the m specified nodes. Its dimension is at least m. Sum the squares of the corresponding combinations to form Q. It is a polynomial in u by the product formula for sines. Its angular integral under $d\theta/\pi$ is at least m, and $0\le Q\le4m$ by orthogonal projection. Outside $[\pi/16,15\pi/16]$ at most $m/2$ of that integral can lie. It follows that $\int_0^1 Q\ge m\pi\sin(\pi/16)/4$. This and the supremum bound imply (5).

For clarity, an elementary condition estimate for representing Q in the degree-k basis follows. Write $Ac=\sum_s c_s B_{s,k}$, using uniform probability on the k+1 indices and uniform probability on $[0,1]$ for the two inner products. Then
$$
 (A^*f)(s)=(k+1)\int B_{s,k} f .
$$
The operator $AA^*$ is self-adjoint and preserves degrees. Applied to $u^j$ it has leading coefficient
$$
 \lambda_j=\prod_{r=0}^{j-1}\frac{k-r}{k+2+r} .
$$
Indeed $A^*u^j$ is the jth moment under a beta law with parameters $s+1,k-s+1$, a polynomial in s with leading coefficient $1/[(k+2)\cdots(k+j+1)]$. Applying A to $s^j$ gives the binomial moment, with leading multiplier $k(k-1)\cdots(k-j+1)$. Orthogonalizing monomials now gives each eigenvalue as displayed. This is the familiar Bernstein–Durrmeyer operator.

The coefficient vector of Q thus has discrete root mean square at most $\lambda_{4m}^{-1/2}\|Q\|_2$, by the singular values of A. The assumed relative guarantee on the basis and vanishing of Q at every node yield
$$
 \int Q\le\frac{\epsilon}{k+1}\sum_s |c_s|
      \le 6\epsilon\,\lambda_{4m}^{-1/2}\int Q .
$$
For $j=4m\le k/2$, $\log(1/\lambda_j)\le2j(j+1)/k$ by summing $\log(1+(2+2r)/(k-r))$. Hence $\epsilon\ge e^{-4m(4m+1)/k}/6$. For $\epsilon\le1/16$ this gives the required lower rate. No positivity of the weights was needed.

## 5. Effect on covariance

A common relative error bound $\delta$ for G also holds for any fixed positive mixture. At multiplier $\gamma$ let $W=\min(1,\gamma G)$ and use $\widehat W$ for the numerical version in exact arithmetic. Then $|\widehat W-W|\le\delta W$ including when one expression clips. The quadratic form norm in the [proof](resolvent.md#2-why-the-formula-protects-covariance) obeys the triangle inequality and $\mathcal E(f)\le(k+1)Ef^2$. Thus
$$
 \mathcal E(\widehat W)^{1/2}
 \le(1+\sqrt{k+1}\,\delta)\sqrt{\gamma}.
$$
Use $\gamma=\eta/(1+\sqrt{k+1}\,\delta)^2$ to retain the desired budget. A sufficient single-product threshold then solves $\gamma(1-\delta) F_k(e^t)=1$. In particular the numerical rule at positive tolerance is only near the exact theoretical switch level. None of this bounds floating-point roundoff in the underlying software.
## 6. Scope of the proposed rate

Related work on [estimating a mixing distribution from binomial counts](https://proceedings.mlr.press/v97/vinayak19a/vinayak19a.pdf#page=6) studies polynomial approximation and bounds for Bernstein coefficients. The spectrum in section 4 is a classical property of the Bernstein–Durrmeyer operator, derived here to specify the normalization. [Ma, Wu and Yang](https://arxiv.org/abs/2404.08913) study the size of finite approximations for Gaussian mixtures. The question here fixes a binomial observation law and a uniform mixing distribution and requires small **relative error in every count probability at once**. The link between this problem and the covariance-optimal switch and the bounds for fixed positive quadrature are the proposed results. We have not ruled out equivalent approximation theorems in other formulations. See the [checks](resolvent-checks.md) for the observed effect of rounding.
