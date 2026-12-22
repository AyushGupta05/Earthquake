# Why power norms are forced by an ordered forecast

[Statement, example and sufficiency](regret-order.md) · [Design](protocol-234.md)

This is the necessity proof of the proposed characterization. It uses a family of small forecasting problems. All distributions have at most two support points. Any one finite example on the line can be moved into the stated compact interval by a common positive affine transformation. This rescales all regrets together, and prices can be mapped with the labels. We may therefore use arbitrarily large but finite distances in the proof.

Use the notation $a=1-\tau$, $b=\tau$. The objective is the norm N of a vector of nonnegative regrets. The scalar normalization g and the norm are fixed for all problems with this number of scenarios.

## 1. Constant price changes force a power normalization

Write $H(z)=zg(z)$. Place one scenario on labels 0 and 2, with probability $q>b$ at zero. Place all remaining scenarios on −1 and 1, with probability $r<b$ at −1. Set label weights to z on the support of the first scenario and to v on the other support. These assignments are disjoint. Positive weights in between may be arbitrary. On the interval $[0,1]$ the first regret is $H(z)(q-b)x$, and all others are $H(v)(b-r)(1-x)$. All minimizers are in that interval since outside it every coordinate improves by moving to the nearest endpoint. Strictness follows by factoring out a common improvement factor from the finitely many positive coordinates.

By varying q and r the problem reduces to minimizing
\[
 N(t x, 1-x,\ldots,1-x),\qquad t>0.
\]
As t tends to zero every minimizer approaches 1, by comparison with x equal to 1 and monotonicity of N. As t tends to infinity every minimizer approaches 0. Thus no selection of the extreme minimizers can be invariant under multiplying every t by a fixed factor other than one. Otherwise iterate that factor and its reciprocal.

Multiplying all prices by $\lambda>0$ is an allowed change **in both directions**. It must preserve both extreme minimizers. It multiplies t by $H(\lambda z)H(v)/(H(\lambda v)H(z))$. This factor must equal one for all z and v. Thus $H/H(1)$ is multiplicative.

If $H(r)<H(1)$ for some $r>1$, use one scenario concentrated at zero and all others at one. Leave the lower weight at one and raise the higher weight from $r^{-m}$ to $r^m$. As m grows, multiplicativity takes the effective high coefficient from arbitrarily large to arbitrarily small. Every minimizer moves from near one to near zero, a contradiction. Therefore $H/H(1)$ is nondecreasing by multiplicativity. Taking logarithms in log coordinates gives a monotone additive function, hence $H(z)=H(1)z^{1-\alpha}$ for $\alpha\le1$. Absorb the common constant.

## 2. A rare component forces the lower limit

Suppose $-\alpha>b/a$. Put mass $1-\epsilon$ at 0 and $\epsilon$ at 2 in one scenario. Concentrate all others at 1. Give the first law weights u at 0 and ku at 2, leaving the weight at 1 equal to one. Increase k from one to just above one. For small positive $\epsilon$ the first law's optimum is still 0. On $[0,1]$ the first regret is the report times
\[
 u^{1-\alpha}(1-\epsilon+k\epsilon)^{-\alpha}
 [a(1-\epsilon)-bk\epsilon].
\]
The other regrets are $b(1-x)$. The log derivative of the first coefficient at $k=1$ is
\[
 \epsilon\left[-\alpha-\frac{b}{a-\epsilon}\right]>0
\]
for sufficiently small $\epsilon$. Increasing the price of only the highest label increases the relative slope of regret for moving away from **zero**. The ratio t before the change can assume all positive values by varying u. A fixed multiplicative increase in t cannot move the smallest optimal x weakly right for all t, by iteration and the limits in step 1. Reflection of labels and reversal of the price change gives the other necessary restriction $-\alpha\le a/b$. This proves (1).

## 3. An elementary experiment that isolates two marginal costs

Let $e_i$ be the i-th coordinate vector. For a pair i,j denote by
\[
 N_{ij}(s,t)=N(se_i+te_j)
\]
the norm on this coordinate plane. At a positive vector r where N is differentiable, write $u=\nabla N(r)$. If the restriction $N_{ij}$ is differentiable at $(r_i,r_j)$ write $v=\nabla N_{ij}(r_i,r_j)$. Both gradients have nonnegative coordinates and satisfy Euler's identity. The restricted gradient is nonzero.

**Claim.** $(u_i,u_j)$ must be a nonnegative multiple of v, possibly zero.

Here is the experiment. If the two vectors were linearly independent we could prescribe derivatives $d_i,d_j$ such that
\[
 u_i d_i+u_j d_j<0,\qquad v_1d_i+v_2 d_j>0 .
\]
Choose both derivatives nonzero and arbitrarily small by a common scaling. Start with constant prices equal to one. At report zero, any positive regret R with small prescribed derivative d can be realized as follows.

* If $0<d<a$, place probability $b+d$ at $-R/d$ and the rest at 1. The unique optimum is the lower point and the slope at zero is d.
* If $-b<d<0$, put probability $b+d$ at −1 and the rest at $R/(-d)$. The unique optimum is the upper point and the slope at zero is d.

Apply these constructions to the two prescribed coordinates with $R=r_i,r_j$. Keep their supports fixed. For every other coordinate k, choose the first construction with $R=r_k$ and
\[
 d=\frac{\eta ab}{1-\eta a}
\]
for a common small $\eta>0$. The other lower atoms tend to minus infinity while their slopes tend to zero. The derivative of the original aggregate at zero is strictly negative for small enough $\eta$. Every original minimizer is positive.

Now multiply the price at **all those distant lower atoms only** by $1-\eta$. This is a single upward step in the new-to-old ratio. Choose the step strictly between those atoms and both fixed supports. For each distant scenario its new unnormalized slope at zero is
\[
 d-\eta a(b+d)=0 .
\]
Zero now lies strictly inside its interval of optimal reports. Both its regret and its derivative vanish in a neighborhood of zero, under any positive normalization. The two fixed coordinates have not changed. The new derivative of the aggregate is $v_1d_i+v_2d_j>0$. Every new minimizer is negative. This contradiction proves the claim. The construction works for arbitrarily small relative changes in price and removes every other coordinate at once.

## 4. What the pair restrictions imply

For clarity, rescale coordinates so that $N(e_i)=1$ for every i. This is an algebraic reparameterization **after** the previous claim. The claim is preserved because the paired gradient and its restriction undergo the same diagonal scaling. Now $\max r_i\le N(r)\le\sum r_i$ for nonnegative r, and gradient coordinates there lie in $[0,1]$ where they exist.

For $t>0$ let $H_{ij}(t)$ be the ratio of second to first partial derivative of $N_{ij}$ at $(1,t)$, with infinity if the first is zero. This definition holds almost everywhere. Indeed a finite convex function on the line is differentiable almost everywhere, and homogeneity extends that derivative to the plane at each such point. The ratio is nondecreasing. As t increases, a maximizing line in the representation of $N_{ij}(1,t)$ by support functions has increasing slope and decreasing intercept. Also $H_{ji}(1/t)=1/H_{ij}(t)$ at the corresponding points.

Consider any three different coordinates i,j,k. For almost all $t,s>0$, the restricted gradients for these three pairs exist at ratios $t,s,ts$. There is a nonnegative vector of three marginal weights, not all zero, obeying the pair claim for the three restrictions at the vector $(1,t,ts)$ in these coordinates. To see this choose an actual point of differentiability of N with these ratios and all remaining coordinates positive but summing to less than one. Finite convex functions are differentiable almost everywhere in full dimension. Homogeneity and Fubini's theorem in ratio coordinates justify the choice for almost every pair $(t,s)$. Euler's identity and the gradient bound prevent all three chosen components from vanishing.

At a t with $0<H_{ij}(t)<\infty$ it follows that for almost every s,
\[
 H_{ik}(ts)=H_{ij}(t)H_{jk}(s). \tag{5}
\]
This assertion is for almost every such t. If the i and j components both vanish, k must have a positive component and both sides are infinite. Otherwise i and j have positive components and the equality follows by division, including the case where k has zero component.

### If any two coordinates can have strictly positive marginal weights together

Suppose $H_{ij}$ takes finite strictly positive values on a set of positive measure. The ratio for any other pair is zero below a threshold L, finite positive between L and U, and infinite above U, up to endpoint conventions and null sets. Here $0\le L\le U\le\infty$. Also $L<\infty$ and $U>0$, since near either axis the larger coordinate must have positive marginal weight by Euler's identity and the coordinate bounds.

Equation (5) implies $L_{ik}=t L_{jk}$ and $U_{ik}=t U_{jk}$ for almost every t in the positive finite range of $H_{ij}$. Since this includes more than one t, both lower thresholds must be zero and both upper thresholds infinite. Repeating the argument with i,k, and then other triples, shows that **every** pair ratio is finite and positive almost everywhere on $(0,\infty)$.

In log coordinates the logarithms of the ratios are locally bounded monotone functions satisfying
\[
 f_{ik}(x+y)=f_{ij}(x)+f_{jk}(y)
 \quad\text{for almost every }(x,y).
\]
For completeness, integrate over $0<y<1$ to give a continuous representative for $f_{ij}$, and likewise for the other functions using permutations. Replacing each by that representative gives equality everywhere by continuity. Subtract constants at zero. The three centered functions are identical and additive, hence linear with a common nonnegative slope $\gamma$. Overlapping triples give the same slope for all pairs. The constants obey the ratio identity, so there are $b_i>0$ such that
\[
 H_{ij}(t)=(b_j/b_i)t^\gamma \quad\text{almost everywhere}.
\]
Consequently at almost every positive vector the full gradient is proportional to $(b_i r_i^\gamma)_i$. Some gradient component is positive and the pair restrictions then make them all positive. For $p=1+\gamma$, Euler's identity implies
\[
 \nabla\log N(r)=\nabla\log\left(\sum_i b_i r_i^p\right)^{1/p}.
\]
Both logarithms are locally Lipschitz, so a vanishing gradient of their difference almost everywhere gives a constant on the connected open orthant. This follows, for example, by smoothing inside balls and then removing the smoothing. Extend to the axes by continuity. The axis normalization makes all $b_i$ equal up to the common factor.

### If no pair has such an interval

Each plane restriction now has an active slope or intercept equal to zero almost everywhere. Euler's identity, $N(e_i)=1$ and the gradient bounds force that restriction to be $\max(s,t)$. At almost every positive vector with a unique largest coordinate, pairing that coordinate with each smaller one forces all smaller components of the gradient to vanish. Pairwise monotonicity and the gradient bound, together with $N(r)\ge\max r_i$, force equality. Extend by continuity.

Undoing the initial diagonal change of units gives precisely (2). There is no triple when $n=2$, which explains the exception in the [sufficiency proof](regret-order.md). The argument does not use a strictly convex approximation to the norm. In particular it does not exclude ties, the maximum norm, or other nonsmooth aggregations at the outset.

## An implication for the two-price earthquake example

Suppose g is already a power satisfying (1). The norm restriction alone follows for $n\ge3$ even if the only permitted comparison changes a **single high-label coefficient from one to a number arbitrarily little larger than one**, with the low price fixed at one. Multiply the new schedule in step 3 by $1/(1-\eta)$. This multiplies every new regret by a common factor and leaves all decisions unchanged. Use a positive affine transformation to put the price step at any designated interior threshold and the finitely many support points in the given interval. The affine factor can be as small as needed. The construction need not place a label exactly at the threshold. The necessity of the power form for g itself used more general changes of schedule.

For example, an ordered weighted sum of the coordinates with fixed positive largest coefficient and weakly decreasing nonnegative coefficients is a symmetric monotone norm on the positive orthant after extending by absolute values. With at least three scenarios, the only such rules preserving order for all laws are proportional to **the sum or the maximum**. Indeed symmetry forces equal coordinate scales in (2), and finite powers strictly above one are curved on every open region of strictly ordered positive coordinates. This also covers fractional inclusion of the last scenario in a worst-fraction average.
