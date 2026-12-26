# How much information do sparse blends contain?

[Problem](protocol-197.md) · [Two decompositions](pair-averages.md)

Two gaps matter. The first is the error of a **particular bound**, formed by averaging the errors of simple forecasts. The second asks whether knowing the risks of those simple forecasts could support a more accurate estimate at all. They have different rates on an important example.

## 1. The risk bound from sparse comparisons

Let a row have predictions $q_i$, label Y and diameter $D=\max_i q_i-\min_i q_i$. Let $R(p)=E|p^\top q-Y|$ for a probability vector p. Put
$$
 R_k(p)=\inf\{ E_S R(S): E_S S=p,\ S\text{ is a probability vector with at most k nonzeros}\}.
$$
The random weights are independent of the row. This is the risk version of the previous concave lower bound on gains. It assumes **all** blends with that support size are available. The following upper estimate also holds when only equal weights on a multiset of k models are available.
$$
 0\le R_k(p)-R(p)\le c_k ED,\qquad
 c_k=\max_{0\le t\le1}E|\operatorname{Bin}(k,t)/k-t|.
 \tag{1}
$$
This follows by sampling k indices independently from p and using their empirical distribution. Jensen gives the first inequality. The absolute loss is 1-Lipschitz. After normalizing the predictions on each nonconstant row to the unit interval, replace each draw by a binary random variable of the same conditional mean. Convexity can only increase the expected absolute deviation of the sample mean. The replacements are independent Bernoulli draws at the row mean t. This proves (1), also for any fixed nonnegative row weighting on replacing D by its weighted value.

For $j\le kt\le j+1$ and $0\le j\le k-1$, the expectation is
$$
 2 {k-1\choose j} t^{j+1}(1-t)^{k-j}.
$$
Sum the positive deviations above j, multiply by two and use $i{k\choose i}=k{k-1\choose i-1}$ to telescope. The maximum on that interval is at $(j+1)/(k+1)$. The ratio of consecutive peaks equals $h(j+1)/h(k-j-1)$ with $h(x)=(1+1/x)^{x+1}$ decreasing for $x>0$. One can take $j=\lfloor(k-1)/2\rfloor$. Thus $c_1=1/2$, $c_2=8/27$, $c_3=1/4$, and by Stirling's formula $c_k\sim1/\sqrt{2\pi k}$. The binomial absolute deviation has long been studied, including by [Berend and Kontorovich](https://www.sciencedirect.com/science/article/abs/pii/S0167715213000242).

### Exact extremum for a uniform target vector

Suppose p is uniform on m indices and $k\le m$. Then the sharp constant in (1) is
$$
 c_{m,k}=\max_{0\le j\le m}E|\operatorname{Hypergeom}(m,j,k)/k-j/m|.
 \tag{2}
$$
Use a uniformly drawn k-subset **without** replacement. Conditional on the row, the expected absolute difference between its subset and population means is a convex function of the entire normalized vector. Its maximum on the cube occurs at a vertex, giving (2). This also bounds the loss discrepancy.

For sharpness, draw rows uniformly from binary vectors with exactly j ones and set the label to $j/m$. The uniform forecast has zero loss. For any deterministic weights with support at most k, include the support in a k-subset, permute the weights within that subset and take the mean. Exchangeability preserves expected loss under each permutation. Convexity says the uniform average on that subset cannot be worse. Its risk is the stated hypergeometric absolute deviation. Thus **no** randomized combination of k-sparse forecasts has lower average error. For $m>k$, a maximizing count can be taken strictly between zero and m and every row has diameter one. For $m=k$ the bound vanishes. Taking $m\to\infty$ along counts with $j/m$ tending to a binomial maximizer proves sharpness of (1) uniformly in m. This argument concerns the risk of the random sparse rule, even when its barycenter is known. The issued dense forecast in the example has zero error.

## 2. What is identified by absolute error itself?

The previous calculation used concavity as a certificate. Suppose now that the residuals on each row are signs $X_i\in\{-1,1\}$. Take m finite. Consider two unknown joint laws giving **the same expected absolute loss on every blend of at most k actions**, and ask how far apart their losses at p can be. Define $f_p(x)=|\sum p_i x_i|$. On the Boolean cube let $\mathcal P_k$ be the restrictions of polynomials of total degree at most k.

**Identification formula.** Over these pairs of laws the greatest absolute difference is exactly
$$
 2\min_{P\in\mathcal P_k}\max_{x\in\{-1,1\}^m}|f_p(x)-P(x)|.
 \tag{3}
$$
One only needs the equal averages of every even subset of size at most k, together with the known normalization. The same result holds if all signs are multiplied by a common nonnegative, row-dependent scale and one normalizes by its positive mean. The loss table then describes the sign law weighted by that scale. The scale mean must be known, for example from a single model's absolute risk.

**Proof.** Symmetrize both laws by a simultaneous sign flip, which changes none of the observations or the quantity of interest. All odd moments now vanish. The risk of any sparse blend depends only on the corresponding subset of coordinates. Its multilinear expansion on the cube has degree at most k. Conversely the equal average of any $2h$ coordinates has a nonzero coefficient on the product of all of them. That coefficient, taking the absolute value after averaging, is
$$
 \frac{(-1)^{h-1}}{2^{2h-1}h}{2h-2\choose h-1}.
$$
To see this, multiply the absolute mean by the product, sum over counts of negative signs, pair terms across h and use
$(2h-2j){2h\choose j}=2h[{2h-1\choose j}-{2h-1\choose j-1}]$
and the alternating partial binomial sum. All other coefficients involve smaller subsets. Induction therefore recovers every even moment through k.

Matching the sparse table is equivalent, after symmetrization, to matching these polynomial moments. Any approximating polynomial bounds the difference by twice its uniform error. Conversely finite-dimensional LP duality gives a signed vector of total absolute mass at most one, annihilating $\mathcal P_k$, whose pairing with $f_p$ equals the best error. For nonzero error its norm is one. Because constants are annihilated, each sign part has mass one half. Doubling the two parts gives probability laws agreeing on all the moments and attaining twice the approximation error. For zero error identical laws suffice. This proves (3).

### A uniform dense prediction

For uniform p, average the approximating polynomial over permutations and a simultaneous sign flip. Its values are a univariate even polynomial of degree at most k on the grid $t=-1,-1+2/m,\ldots,1$, where $t=m^{-1}\sum x_i$. Indeed the permutation average of a monomial in d distinct signs depends polynomially on the count of positives, by counting the subsets of each composition. Conversely any polynomial in t of degree at most k is feasible. The exact width is **twice the best discrete uniform approximation error to $|t|$**. It is unchanged on adding the next odd degree. For fixed k as m tends to infinity this tends to twice the best error on the full interval. For instance, one may extract convergent coefficients by bounding the values at k+1 grid nodes tending to distinct points and then pass to the limit by grid density. In this order of limits the classical Bernstein result gives a rate proportional to $1/k$. Compare [Cai and Low](https://arxiv.org/abs/1105.3039) and [Wu and Yang](https://arxiv.org/abs/2104.07317) for approximation and moment-matching arguments.

At k=2 the second moment of t is known. The absolute first moment lies between $E t^2$ and $\sqrt{E t^2}$. Their difference is at most $1/4$. For m divisible by four, choose symmetric exchangeable rows with $|t|=1/2$ under one law and $|t|=1$ with probability $1/4$, zero otherwise under the other. Select uniformly among configurations at the chosen count. These have the same pair scores, including arbitrary proportions, and achieve the width $1/4$. A known perfect reference can be appended without revealing further information on this sign example.

## 3. Scope

[Approximate Carathéodory results](https://proceedings.mlr.press/v70/mirrokni17a.html) and random sampling for sparse approximation motivate the first question. The exact hypergeometric extremum in this absolute-loss problem and the recovery of all even moments from sparse absolute risks in the second question are the specific proposed contributions. Moment duality and the polynomial approximation rates themselves are established techniques.

The rates refer to two different tasks. The order $1/\sqrt{k}$ is sharp for the Jensen construction, even allowing every support of size k. The smaller order in (3) concerns **information** in exact sparse risks under a sign restriction. It allows signed combinations, has no sampling-error guarantee, and need not be computationally inexpensive. Earthquake residuals have unequal magnitudes. Applying the sign-class identity unchanged to them would be unjustified.
