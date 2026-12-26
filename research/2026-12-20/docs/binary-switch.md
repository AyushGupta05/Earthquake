# When a collection of tests costs much more than one product

[Question](protocol-195.md) · [One product](resolvent.md) · [Earlier parity obstruction](switch.md)

The earlier rule needs an evidence threshold of at most **10.35** for one product to guarantee a variance ratio of one quarter. This stays true however many independent groups there are. Does the same hold when a single test is replaced by a mixture of products?

**No, even for independent fair signs with a known null.** If we allow arbitrarily many tests, a threshold proportional to the square root of the number of observations can be necessary. This order suffices in the fair-sign problem even for arbitrary triggers of the same probability. A simple worst case uses one rare value of a count shared across observations. It has a large effect because it forces the total correction across an entire boundary.

## 1. Setting and proposed rate

Let $X_1,\ldots,X_n$ be independent fair signs. Use residuals $Y_i-H_i=X_i$. We choose weights $W_i(X_{-i})$ between zero and one. The estimate is unbiased under this law. With $S=\sum X_i$ and $Z=\sum_i X_i W_i$, its variance relative to direct measurement is $E Z^2/n$. We can use the entire known null in constructing the weights, subject to omitting observation i in its own weight. External randomization cannot lower the minimum by convexity.

For each i, a set $A_i$ of configurations of all **other** signs forces $W_i=1$ on that set. Let $p\in[0,1]$ bound each set's probability. This includes a requirement to switch whenever a nonnegative statistic of mean at most one exceeds or equals $1/p$, with the convention of no switch required at $p=0$. Conversely every such set has this representation for $p>0$ by using $1_{A_i}/p$.

Write $B_n(p)$ for the supremum over these triggers of the **minimum** relative variance. For $B^{\rm mix}_n(p)$ impose the additional restriction that all the triggers come from the *same* finite mixture, with a fixed prior $\pi$, and nonnegative factors of mean at most one,
$$
 A_i=\left\{x_{-i}:\sum_\ell\pi_\ell\prod_{j\ne i}L_{j\ell}(x_j)\ge 1/p\right\}.
$$
There is no limit on the number of components. Let $r=p\sqrt n$.

For $n\ge 2$ and $2^{1-n}\le p\le1$ the proposed order is
$$
 \boxed{\quad B^{\rm mix}_n(p)\ \asymp\ B_n(p)\ \asymp\
 h(r)=
 \begin{cases}
 r\sqrt{\log(e/r)} & r\le1,\\
 1 & r>1 .
 \end{cases}\quad}
 \tag{1}
$$
Constants are absolute. Below $2^{1-n}$ the triggers are empty. We give finite inequalities, explicit weights for the symmetric case and a construction with only one common prior. The upper bound is for a null with scalar fair signs. It makes no assertion of a matching upper bound for arbitrary group laws or simultaneous estimation of several gains.

## 2. An optimization on the binary cube

Each edge in coordinate i, directed from $-1$ to $+1$, has one weight because $W_i$ omits that coordinate. At the two ends its contributions to $Z$ are $-W_i$ and $W_i$. Force the specified edges to have weight one and let every other weight range over $[0,1]$. Minimize the squared norm of the vector of vertex totals. The totals are unique by strict convexity. A solution exists by compactness.

For any vertex set D,
$$
 E[Z1_D]=\frac12\sum_i E_{-i}\left[W_i
 \{1_D(X_i=1)-1_D(X_i=-1)\}\right].
 \tag{2}
$$
For a minimizing choice every free edge with a **larger** total at its positive end must have weight zero. Every free edge with a **smaller** total there must have weight one. These follow by differentiating in the feasible direction. They are also sufficient by convexity.

Consequently for $D=\{Z>a\}$, positive contributions in (2) use only forced edges and negative crossings have full weight. This gives two bounds at once,
$$
 E[Z1_D]\le np/2,\qquad E[Z1_D]\le E[S1_D].
 \tag{3}
$$
The first, applied at zero, implies $E|Z|\le np$. For the second, subtract $aP(D)$ and take the best set on the right to obtain $E(Z-a)_+\le E(S-a)_+$ for every a. The totals have mean zero. Piecewise linear interpolation on the finite support now gives $E\phi(Z)\le E\phi(S)$ for every convex $\phi$. The same argument works with **any feasible totals** in place of S. This is the least spread vector of totals in convex order.

### A finite upper estimate

For $a\ge0$ the function $\phi_a(z)=(z^2-a|z|)_+$ is convex. Thus
$$
 B_n(p)\le\min\left(1,\ \inf_{a\ge0}
 \left\{ap+\frac1n E(S^2-a|S|)_+\right\}\right).
 \tag{4}
$$
The finite calculation requires only absolute values of the possible sign sums as candidate values of a. For $r\le1$, take $a=2\sqrt{n\log(e/r)}$. The elementary moment bound $E\exp(uS)=(\cosh u)^n\le\exp(nu^2/2)$ gives
$$
 E[S^2 1_{\{|S|>a\}}]\le 2(a^2+2n)e^{-a^2/(2n)} .
$$
Inserting this in (4) proves the upper order in (1), since $r\sqrt{\log(e/r)}\le1$ on this range.

## 3. A closed solution for count-based triggers

Suppose the forced edge set depends only on the number j of positive signs **among the others**, by the same rule for every i. Let R count all positives. Put a cut after each forced j, partitioning the integers $0,\ldots,n$ into consecutive blocks. Let $V=E[S\mid\text{block of }R]$.

**The minimizing total is exactly V.** At any cut after j the crossings in (2) for $D=\{R>j\}$ are all forced, so $E[Z1_D]=E[S1_D]$. Subtract consecutive equations, also using $EZ=ES=0$, to see that every feasible Z has the same block means as S. Averaging within each block minimizes squared error subject to these constraints. To realize the block means set
$$
 w_j=\frac{E[V1_{\{R>j\}}]}{E[S1_{\{R>j\}}]},\qquad 0\le j<n .
 \tag{5}
$$
The denominator is $nP(\operatorname{Bin}(n-1,1/2)=j)/2>0$. The numerator is nonnegative by monotonicity of the block means. It is no larger than the denominator because averaging an increasing sequence inside a block cannot increase the sum on its upper part. At all cuts the ratio is one. The resulting total depends only on R, and (2) gives the correct sums on every upper level set. This proves the claim. It also gives a calculation linear in the number of possible counts given their probabilities.

For one cut with $t=2j-(n-1)$, write $p_t=P(S_{n-1}=t)$, where $S_k$ is the sum of k independent fair signs. Write $Q=P(S_n>t)$. The **exact minimum** is
$$
 \frac{n p_t^2}{4 Q(1-Q)}.
 \tag{6}
$$
A central layer has mass of order $1/\sqrt n$ but the minimum tends to $2/\pi$. This one example is enough to prove a threshold of order at least $\sqrt n$ for a quarter budget. The next section shows how to realize it with a common mixture and handles the rarer levels.

## 4. A lower bound using a common mixture

Choose m active coordinates and b=$n-m$ auxiliary ones. On the active cube choose an attainable $t\ge0$ for $m-1$ signs. Put $a_t=P(S_{m-1}=t)$ and $q_t=P(S_m>t)$. Choose an increasing gate G on the auxiliary signs with probability g, a multiple of $2^{-b}$. Such gates include the last prescribed number of vertices in binary numeric order. If there are no auxiliary signs, use the entire singleton gate.

Assume every active edge is forced when G holds and the other active signs sum to t. Apply (2) to $D=G\cap\{S_m>t\}$. Active crossings contribute $m g a_t/2$. All auxiliary crossings contribute nonnegatively. Cauchy–Schwarz on the centered indicator gives
$$
 \frac{E Z^2}{n}\ \ge\
 \frac{m^2g a_t^2}{4nq_t(1-gq_t)}
 \ \ge\ \frac{m}{2n}g a_t(t+1).
 \tag{7}
$$
The last inequality follows from $(t+1)q_t\le E[S_m1_{\{S_m>t\}}]=m a_t/2$.

Here is a common mixture enforcing these constraints. Draw a vertex v uniformly with active sum $t+1$ and auxiliary signs in G. One test per such vertex uses $L_{jv}(x_j)=2\,1_{\{x_j=v_j\}}$. These are mean one. For a deletion i, the mixture value is the probability density of $v_{-i}$ relative to uniform signs. For each designated active edge it is exactly
$$
 \frac{m+t+1}{2m g a_t}.
 \tag{8}
$$
Indeed the deleted positive coordinate has prior probability $(m+t+1)/(2m)$ and leaves a uniform vector on the specified layer and gate. It therefore suffices that $g a_t\le p/2$. At $t=m-1$ the weaker condition $g a_t\le p$ suffices. Additional forced edges only strengthen the lower bound. In particular a central layer with $m=n$ and $p=2a_t$ is covered by this construction.

### Uniform rates

Take $n\ge32$ and $m=\lfloor n/2\rfloor$.

* If $p<2^{1-m}$ take $t=m-1$. Round $p/a_t$ down to a multiple of $2^{-b}$ to get g. The assumption $p\ge 2^{1-n}$ ensures that this keeps at least half its value. Equation (7) gives a lower bound of order $np$, which dominates $h(r)$ on this range.
* Otherwise put $p'=\min(p,1/(16\sqrt n))$. This is at least $2^{1-m}$. Take the largest nonnegative t of the correct parity with $a_t\ge p'/2$. The central probability meets this requirement. Round $p'/(2a_t)$ down to a multiple of $2^{-b}$. It is at least one such unit before rounding because $a_t\le1$ and $b\ge m$. Thus $p'/4\le g a_t\le p'/2$.

In the second case $t+1$ is at least a constant times $\sqrt{n\log(e/(p'\sqrt n))}$. At $t=m-1$ this follows from $p'\ge2^{1-m}$. Otherwise, writing $k=m-1$, one has
$$
 \frac{p'}2>a_{t+2}\ge\frac{1}{4\sqrt k}\exp(-(t+2)^2/k).
$$
For this local lower bound tilt the signs to mean $x=(t+2)/k$. Their probability at the new mean count is a mode. At least three quarters of the mass is within $\sqrt k$ counts of the mean by the variance bound $k/4$. This gives mode probability at least $1/(4\sqrt k)$. The ratio back to fair signs is $\exp(-k D)$ with $D$ the binary relative entropy against the fair coin. The elementary bound $\log u\le u-1$ gives $D\le x^2$, including at the endpoint by continuity. This also justifies the central probability used above. Since $p'\sqrt n\le1/16$, the displayed inequality proves the required lower bound on $t+1$. Equation (7) now proves (1) for $n\ge32$. For the finitely many smaller n, one prior vertex with all signs positive forces at least the all-positive cut for every nonempty admissible p. Reducing the absolute constant handles these n.

The worst cases can use exponentially many tests. This argument gives no such lower bound for a particular small bank. For the fixed quarter budget, (4) makes a sufficiently large constant times $\sqrt n$ sufficient, and the central cut in (6)–(8) makes a sufficiently small constant times $\sqrt n$ inadequate for all large n.

## 5. Interpretation and related work

Even perfect knowledge of the null law cannot make a full switch cheap for an arbitrary mixture of products. In contrast the [single product rule](resolvent.md) has a constant sufficient level under much weaker assumptions. If each component is clipped individually **before** averaging, one component need not force a switch. That procedure faces a different requirement. Our bounds do not predict which choice will give better earthquake forecasts.

The convex order argument for a prescribed edge set is a special case of established results on least majorized vectors. See [Schoot Uiterkamp](https://arxiv.org/abs/2201.06596) on simultaneous optimization and [Frank and Murota](https://arxiv.org/abs/1808.07600) on graph orientations. The indicator calculation is related to total influence on the cube and the [influence of a monotone Boolean function](https://live.ocw.mit.edu/courses/18-218-topics-in-combinatorics-analysis-of-boolean-functions-spring-2021/mit18_218s21_lec4.pdf). [Vovk and Wang](https://arxiv.org/abs/2007.06382) study merging independent and sequential e-values. [Wang](https://arxiv.org/abs/2409.19888) gives an admissibility result for arithmetic merging of e-values with arbitrary dependence. Validity of a merged test concerns its expectation. Here we bound the variance of a different estimate after the test forces a response.

The proposed new statements are the worst-trigger order (1) under a **common mixture** and its comparison with the one-product guarantee. Their novelty needs independent review. Finding a tractable counterpart for a small bank and a high-dimensional measured gain remains open.
