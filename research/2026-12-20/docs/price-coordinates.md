# Convex coordinates for a whole family of cost-sensitive forecasts

[Question](protocol-225.md) · [Earlier ordering result](price-projection.md) · [Checking the derivation](protocol-226.md)

A station is allowed one signal, such as the first second after the P pick. Imagine a set of users who attach increasing costs to larger earthquakes. The object learned here is a whole increasing sequence of actions for that **one** signal. Each user receives one point. Repeating this at three deadlines places no restriction on how an estimate changes with time.

**Proposal.** At each possible reported magnitude s, record how often users receive an estimate at or below s, weighting them like a real earthquake of size s. Changing the weighting at each class boundary is important. In these coordinates there is a convex set of reports. Every single observation has convex integrated loss for every loss that increases as one moves away from the truth on either side. This includes nonconvex losses such as hard thresholds. Under positive price densities, and within a natural class of scalar coordinates, the weighting is forced.

This is a statement about averaging over users. A separate [worst-user question](price-design.md) asks which average can control a later choice.

## Ordered prices

Rescale the physical range to $[0,1]$. Partition it into consecutive nondegenerate intervals $I_1,\ldots,I_C$ with internal boundaries owned by the interval on the right. Write $c(s)$ for the class of s. Zero-width intervals can be omitted. In the two-class application the boundary is the prescribed high-magnitude threshold T.

At truth $y\in I_h$ let $\lambda_h(t)$ be the price density of an ordered user $0<t<1$. Normalize each to total one, absorbing its original total in the cost of that class. The integral includes the user's sampling weight. For the moment take every density positive almost everywhere. Define $\Lambda_h(z)=\int_0^z\lambda_h(t)\,dt$.

The condition is **monotone likelihood ratio order**. For $h<j$ and almost every $t<t'$,
$$
 \lambda_h(t)\lambda_j(t')\ \ge\ \lambda_h(t')\lambda_j(t).
 \tag{1}
$$
Equivalently $\lambda_j/\lambda_h$ is nondecreasing almost everywhere. Only adjacent pairs need checking with positive densities. This is also called total positivity of order two.

A deterministic ordered policy $a(t)$ is nondecreasing, so the users getting $a(t)\le s$ form a prefix of length $z(s)$ up to null sets. Its coordinate is
$$
 u(s)=\Lambda_{c(s)}(z(s)),\qquad
 F_{h,c}(v)=\Lambda_h\big(\Lambda_c^{-1}(v)\big).
$$
The cross-function $F_{h,c}$ is convex for $h>c$ and concave for $h<c$, with $F_{c,c}(v)=v$. Indeed slopes over consecutive intervals of v are averages of $\lambda_h/\lambda_c$ over consecutive price intervals under the c measure. Their order gives convexity or concavity and the converse by differentiation.

### 1. A convex feasible set and exact recovery

Use right-continuous functions inside each class, including at its left endpoint. Require $u(s)\in[0,1]$, $u(1)=1$ and for all $0\le s<r\le1$,
$$
 u(r)\ge F_{c(r),c(s)}(u(s)).
 \tag{2}
$$
These are convex constraints. In a class they just require monotonicity. Across a boundary it suffices to use the left limit and the value on the right, since the cross-functions compose.

They hold for every increasing policy. Conversely $z(s)=\Lambda_{c(s)}^{-1}(u(s))$ is a right-continuous CDF by (2), allowing a mass at zero. Issue
$$
 a(t)=\inf\{s:z(s)\ge t\}, \quad 0<t<1.
$$
It has exactly the specified prefix probabilities. Ordered policies giving the same u agree almost everywhere. Linear interpolation of coordinates therefore produces another implementable policy. Linear interpolation of physical actions generally produces different forecasts.

### 2. Convexity for every labelled observation

For an underestimate error at s with $s<y$, the event $a(t)\le s$ costs $F_{h,c(s)}(u(s))$ under h. It is convex since $h\ge c(s)$. For an overestimate with $s\ge y$, the event $a(t)>s$ costs $1-F_{h,c(s)}(u(s))$, convex since $h\le c(s)$. To switch a weak to a strict comparison take left limits, including the coordinate of the previous class when appropriate. A pointwise limit of these convex expressions stays convex.

For any measurable nonnegative loss with minimum at y that is nonincreasing to its left and nondecreasing to its right, the sets where loss exceeds each level are unions of two such rays, or the entire range. Integrate their probabilities over levels. This proves simultaneous convexity of the user-integrated loss, even for a clipped error, a step penalty, asymmetric absolute deviations or a large-error indicator. The shapes may depend on the label, but after removing its class price must be shared across users. The same result holds for nonnegative sums, supremums and expectations of these objectives whenever they are defined. It does not imply convexity of a neural network parameterization or a jointly optimized conditional-value-at-risk threshold.

### 3. Rearranging an unordered or randomized policy

Let $p_s(t)$ be the probability, including the policy's own randomness, of issuing a value at or below s. Use
$$
 u(s)=\int_0^1 p_s(t)\lambda_{c(s)}(t)\,dt.
$$
For $h>c(s)$ a prefix of the same c mass minimizes the h mass. For $h<c(s)$ it maximizes it. To see this, subtract the prefix indicator from $p_s$. The result has zero c integral, is nonpositive before the change and nonnegative after it. Multiplying by an increasing ratio can only increase the integral. This is the [Neyman–Pearson argument](https://stat210a.berkeley.edu/fall-2025/reader/hypothesis-testing.html).

For $s<r$, replacing $p_r$ by $p_s$ cannot increase its integral against $\lambda_{c(r)}$. Replacing $p_s$ by the prefix cannot increase it either, proving (2). Right continuity follows from dominated convergence inside each class. The recovered ordered rule simultaneously reduces all the underestimate and overestimate probabilities in part 2 for every y and leaves the probabilities in the class of the cutoff unchanged. Consequently the **whole distribution of loss across weighted users** is weakly improved in first-order stochastic order for each y. This comparison averages over the prices and any original randomization. The reordering is independent of the observed truth.

If a randomized mixture first picks among several ordered policies, the new policy is the arithmetic mean of their u functions, decoded once. In particular the loss of the decoded mean is no larger than the average loss for every label. With strictly increasing price ratios between two classes, Jensen's inequality is strict at any physical cutoff of the other class where the mixed prefixes differ. The assertion is about this cutoff's directional loss. It may have zero weight in a particular scoring rule.

### 4. Sharpness of the coordinate

Suppose a fixed interior s in class c is described by a continuous increasing invertible scalar function $v_s(z)$ of its prefix length. Consider policies taking only the values zero and one, so z ranges over the entire unit interval. For clarity require convexity of each cutoff loss **as a function of this local coordinate**. Two possible truths in c on opposite sides of s require both $\Lambda_c\circ v_s^{-1}$ and its complement to be convex. It must be affine. Thus up to a positive affine transformation the proposed coordinate is forced. Convexity for each higher class then requires the likelihood ratio in (1) to be nondecreasing. The same conclusion follows for lower classes. This proves necessity and sufficiency for these separable coordinates. It does not classify nonlocal representations, or require uniqueness at a class boundary.

There is a second necessity result. Suppose an increasing replacement must work at every truth for all the indicated penalties. At any interior s, use a binary report only at zero and one with arbitrary probability $p_s(t)$ of zero. Avoiding harm for labels in c on both sides of s forces equality of the c probability. Avoiding harm above requires that the prefix minimize h mass for any c mass, and below that it maximize it. If (1) fails on a set of positive measure, choose two separated price sets on opposite sides of a cut with higher ratio on the earlier one. Move equal positive c mass of the prefix to the later set. This improves the h probability over the unique prefix of that c mass, a contradiction for $h>c$. Such separated sets exist by choosing a rational separating cut and ratio between the reversed values. So the likelihood-ratio condition cannot be dropped even for the existence of a loss-independent ordered repair.

## Zero prices and price atoms

This extension matters when one endpoint cares exclusively about large labels. Give each class positive total cost but allow zero densities. Remove common null regions by parameterizing users by the cumulative average price across classes. Split each atom into a uniformly ordered interval, with the same price ratios throughout. Then $\sum_c\lambda_c=C$ almost everywhere. Impose (1) for **all** pairs.

Each class now has positive density almost everywhere between the essential extremes $l_c,r_c$ of its support. Indeed on any interior hole of positive measure, some other class is positive on a subset of positive measure. If higher, pair it with a later positive c set, and if lower pair it with an earlier one. Both violate (1). Similarly $l_c$ and $r_c$ are nondecreasing in c. Use the inverse of $\Lambda_c$ restricted to $[l_c,r_c]$, with inverse endpoints $l_c,r_c$. Define $F$ with this inverse. The slope proof still holds on that interval. For higher h any mass outside the interval can only be on the right, and for lower h it can only be on the left. The prefix continues to minimize or maximize as required, including at zero and one.

All statements of parts 1–3 apply with one qualification on uniqueness. Use canonical prefixes inside their own supports. To see that (2) orders them, a violation $z(s)>z(r)$ would have both values in the strictly increasing part of $\Lambda_{c(r)}$ including its endpoints, since $r_{c(s)}\le r_{c(r)}$. This contradicts (2). The final class ends at price one. Ordered policies giving the same u may differ in regions invisible to an individual class. The canonical decoding can improve on such a policy. Within an atom of the original price distribution the construction may randomize. For loss convex in the physical action, returning the atom's mean action preserves the ordering and cannot increase its expected loss. This last step is unwarranted for arbitrary nonconvex costs.

For example take two equally weighted prices with the same class weights and crossed actions one and zero. To preserve the weighted distribution required by every interior cutoff, an ordered deterministic replacement can use zero and one. With **unequal** user masses 2/3 and 1/3 and those same crossed actions, the required probability of zero is 1/3. No ordered deterministic assignment to the two indivisible users attains it. Splitting the first user's mass does.

## A simple two-class score

For a uniform price audience let $\lambda_0=2(1-t)$, $\lambda_1=2t$. The relative cost of a high label is $k=t/(1-t)$. Below T use $u=2z-z^2$. At and above T use $v=z^2$. The only nonlinear transition is
$$
 v(T)\ \ge\ \phi(u(T^-)),\qquad \phi(u)=(1-\sqrt{1-u})^2.
$$
Its inverse is $\psi(v)=2\sqrt v-v$. With $L=1_{\{Y<T\}}(2\,1_{\{Y\le s\}}-1)$ and $H=1_{\{Y\ge T\}}(2\,1_{\{Y>s\}}-1)$ the integrated absolute error has, up to a term independent of the forecast, the following integrand at s:
$$
 \begin{cases}
 H\phi(u)-Lu,&s<T,\\
 Hv-L\psi(v),&s\ge T.
 \end{cases}
$$
Both forms are convex. Below T the sign from common labels is linear and high labels supply all the curvature. Above T those roles reverse. The derivatives inside the domain are $Hk-L$ and $H-L/k$. Zero expectation yields the price at which the weighted median passes s when there is an interior switch. With a boundary optimum, use the one-sided condition. This learns the switch directly. A calibrated distribution is another way to obtain it.

### Separate fitting without a feasibility penalty for absolute loss

Suppose a learner fits a different valid prefix length $z_s$ independently at each s. The resulting binary forecasts $b_s(t)=1_{\{t>z_s\}}$ of exceeding s may cross in s. Return $a(t)=\int_0^1 b_s(t)\,ds$. It is increasing in price. At each individual t,
$$
 |a(t)-y|\le \int_0^1|b_s(t)-1_{\{y>s\}}|\,ds.
$$
This is the triangle inequality, with equality for a coherent set of cutoffs. It also applies on a discrete physical grid using interval lengths for grid-valued truths. Thus one can optimize the independent convex scores with different model classes, then issue coherent actions with **no increase over the decomposed upper bound**. It does not ensure equality with the best joint model in a restricted class. This argument is specific to absolute loss.

## Relationship to prior work

* [Karlin and Rubin](https://doi.org/10.1214/aoms/1177728259) established likelihood-ratio arguments for monotone decision rules. [Manski and Tetenov, Proposition 7](https://arxiv.org/pdf/2308.05171) give a monotone rearrangement yielding stochastic dominance for payoffs monotone in the action, matching one indifferent state's action distribution. Here the matching measure varies **with the action cutoff** and payoffs may peak inside the action range. The proof uses their kind of rearrangement at each cut. Priority for all possible variants of the dominance statement is uncertain.
* [Ordinal regression](https://www.jmlr.org/papers/volume18/15-495/15-495.pdf) has long reduced ordered responses to threshold decisions. [Rearranging nonmonotone quantile curves](https://arxiv.org/abs/0704.3649), [quantile scoring](https://arxiv.org/abs/0912.0902) and [infinite-task learning](https://proceedings.mlr.press/v89/brault19a.html) are relevant. The proposed contribution is the exact convex coordinate and its necessity for the **integrated family of single-peaked decisions**, including the price-dependent weighting induced by the true class.
* The [previous finite-price result](price-projection.md) works with deterministic **indivisible** prices on a partial order for convex error shapes. The present result gives a convex learning formulation and allows arbitrary one-sided monotone shapes, at the cost of requiring an ordering of users and possible splitting of atoms. [Decision-focused experiments](https://arxiv.org/abs/2612.22554) make direct loss minimization an important baseline.

The claim remains a research proposal. In particular, an improvement of a price integral alone need not improve the ordinary and high-label MAEs of any specific deployed forecast.
