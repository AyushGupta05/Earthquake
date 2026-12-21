# What can a list of forecast errors tell us about the labels?

[Design](protocol-171.md) · [Use in the estimator](protocol-172.md) · [Variance guarantee](restart.md)

Consider several magnitude forecasts for a single recording. Suppose we know the **expected differences** in their absolute errors, for all labels and separately above one or more thresholds. We do not know the distribution of the magnitude. Can we infer the probability of each threshold? What can we say about the loss from blending two forecasts, or the variance of an estimated improvement?

Here is a proposed identification result. With three distinct actions, even one of the actions lying between the others, the answer is unusually simple. A particular discretization of the label is identified, even though the label law need not be. It preserves all specified error differences and gives the most dispersed distribution of the gain vector, simultaneously in every direction. The result applies to *population* comparisons under one common law, not automatically to a collection of unrelated scores from different stations.

## 1. Encode the comparisons

Sort the distinct forecasts $x_1<\cdots<x_d$, dropping repeats for identification. For an observed label y let
$$
 g_j(y)=\frac{|y-x_j|-|y-x_{j+1}|}{x_{j+1}-x_j}
 =2\left[\frac{y-x_j}{x_{j+1}-x_j}\right]_0^1-1,\quad 1\le j<d .
$$
Every pairwise absolute-error difference is a fixed linear combination of these coordinates. The comparisons exist even if the separate absolute risks are infinite. Use the full vector of means $E g$ and the means $E[1_{\{Y\ge t\}}g]$ at each of finitely many cutoffs. Subtract successive vectors to obtain
$$
 h_s=E[1_{\{Y\in I_s\}}g(Y)]
$$
on a disjoint partition into ordered intervals $I_s$, closed at finite lower endpoints and open at upper endpoints. Delete repeated cutoffs. For example a low interval and a high interval have separate copies of the threshold as one-sided limits of their sets.

Here is a finite encoding.

1. Keep the stratum of y. Clamp y to the action range **after** assigning its stratum. This preserves g. For every stratum take the image of its closure under this clamp. Insert every action strictly between the two resulting endpoints as a knot. A singleton image has just one knot.
2. For adjacent knots $l<r$ give y weights $(r-y)/(r-l)$ and $(y-l)/(r-l)$ after clamping. Give an exact knot weight one. Use zero on all other knots and strata. Denote this vector of nonnegative weights by B. It sums to one.
3. The full observation vector $W(y)=(1_{\{y\in I_s\}}g(y))_s$ is exactly the corresponding convex combination of vertex columns $v_{sj}$, each having only its stratum's block g at that knot. Write $p=E B(Y)$.

The construction uses one-sided limits only for describing closed attainable sets. The actual convention for a label exactly at the high threshold is always high.

## 2. Identification theorem

**Theorem 1.** If $d\ge3$, the vectors $v_{sj}$ over **all strata** are affinely independent. The means $h_s$ determine p uniquely. Therefore they determine the probability of every stratum and cutoff, even if no probability was supplied explicitly. Given the stratum probabilities the conclusion about p holds for $d\ge2$. For $d=2$ and unknown probabilities it fails exactly when two or more strata have nonconstant g. At one distinct action every loss difference vanishes.

**Proof.** Within one stratum the successive distinct knots have adjacent differences in g that are positive multiples of different coordinate axes. So the knot vectors in that stratum are affinely independent. Knowing the mass of the stratum and $h_s$ uniquely determines its weights, by an affine system, even when the mass is zero.

For three or more actions fix any internal action, say $x_2$. If the stratum ends at or below $x_2$, then $g_2=-1$ throughout, so the negative of the second coordinate of $h_s$ is its mass. If it starts at or above $x_2$, the first coordinate of $h_s$ is its mass because $g_1=1$. At most one stratum has $x_2$ in its interior, so its mass follows by subtraction from one. This recovers all weights by **linear** operations on the augmented means, including the unit total, proving affine independence. In particular no assumption about the positions of cutoffs relative to the two outer forecasts is needed.

With two actions the scalar g ranges from −1 to +1. Constant strata have g equal to −1 or +1, hence known mass. One nonconstant stratum can again use the total. With two nonconstant strata, each has two distinct knots on a common line through zero in its own block. Each such pair can be assigned signed weights summing to one with zero weighted g. Subtract the two representations to give an affine dependence across blocks. Nonuniqueness can be obtained using actual labels. Select two different g values strictly inside each of the two ranges and put positive probability on each. For a small nonzero multiple of the dependence every weight stays positive. The masses change, the supplied means do not. This proves both directions.

For example with forecasts 0 and 2, cutoff 1, the law placing half at .5 and half at 1.5 gives the same low and high gains as mass .25 at 0 and .75 at $4/3$. Both laws have low block −.25 and high block .25. Their high probabilities differ.

### Explicit inversion

Use the known or recovered stratum mass $p_s$. If knot j to j+1 uses action gap k, its change in g on coordinate k is $c_j>0$. On this chain the rows after knot j all share that coordinate's final value and those through j share its initial value. The mass strictly to the right of j is
$$
 R_j=(h_{s,k}-p_s g_k(l_j))/c_j
$$
where $l_j$ is the knot at the start of this step. Successive differences of these R's, starting at $p_s$ and ending at zero, give the weights. Negative weights or incompatibility of the remaining equations rule out the supplied means. Numerical ill-conditioning can occur with very close forecasts and thresholds. If a histogram is available compute the weights by integration, avoiding inversion of imprecise printed means.

## 3. Largest possible dispersion

For any finite convex function F of the joint gain vector,
$$
 E F(W(Y))\le \sum_{s,j}p_{sj} F(v_{sj}).
\tag{1}
$$
This is Jensen's inequality applied **inside** each interpolation. With the mean fixed, the matrix
$$
 M=\sum_{s,j}p_{sj}v_{sj}v_{sj}^\top-hh^\top
\tag{2}
$$
dominates the true covariance in positive semidefinite order. In the closure it is the smallest such upper bound, achieved by a common least-favorable law for all linear contrasts and their convex losses. Any linear transformation to unnormalized pair differences, repeated actions or centered gains carries the conclusion over. If one always keeps stratum probabilities, (2) remains sharp without requiring three distinct actions.

To justify the closure qualification, suppose the supplied p is feasible for real labels. Some rightmost knot values may be excluded by the half-open interval convention. If such a vertex has positive weight, the preceding vertex also has positive weight. The only way to give the absent endpoint weight is by interpolation on the last nonconstant segment. To approximate endpoint mass b by a real point at fraction $1-\epsilon$ of this segment, put $b/(1-\epsilon)$ at this point, taking $\epsilon b/(1-\epsilon)$ from the preceding mass. Take $\epsilon$ small enough. Singleton images always have a real representative. This preserves all moments exactly while approaching the endpoint law. Thus (1) is a supremum for finite continuous convex F, and (2) is the least upper bound even if no exact maximizer exists.

**A simple implication for a station ensemble.** For a record with model mean gain vector H, take the trace of (2) in the desired coordinates. Call its square root $\sigma$. At nonnegative weights $w_j$, the squared norm variation of the sum for one group is at most $(\sum_j w_j\sigma_j)^2$ by the triangle inequality in mean square. This bound is generally conservative for a shared earthquake. Using it requires the individual supplied means to hold under the conditioning information. The group-only safeguard in [the estimation result](restart.md) has weaker assumptions.

## 4. A whole interval of sharp losses for a proposed blend

For a point z in the action range, evaluate its **loss increase relative to one existing action** x. On each stratum the attainable expectation of
$$
 1_{\{Y\in I_s\}}(|Y-z|-|Y-x|)
$$
has upper endpoint U obtained by evaluating at its knots with weights p. This is simultaneous for all z. Indeed on each segment the reference loss is affine and the new loss convex, and their difference is constant beyond the action range. U is already exact unless z falls strictly inside one of that stratum's steps.

If z is in a step $[l,r]$ and $t=(z-l)/(r-l)$, the sharp lower endpoint in the closure is
$$
 U-2(r-l)\min\{t p_l,(1-t)p_r\}.
\tag{3}
$$
Here the indices refer to knots of **this stratum**. To prove it, compare the chord to the true loss at position $u=(y-l)/(r-l)$. The gap there is $2(r-l)\min(t(1-u),(1-t)u)$. Integrating gives the asserted upper bound on the gap. It is attained on the closed representation by placing mass $\min(p_l/(1-t),p_r/t)$ at z, removing its two barycentric contributions from the knots and leaving the rest there. If an endpoint is excluded, first mix with an arbitrarily small positive fraction of the original vertex representation. Then approximate excluded endpoints using the preceding construction. The gap tends to (3). Different z may require different minimizing laws.

Sum the relevant stratum contributions to obtain the two bounds for a high cutoff or for the whole catalogue. One can then divide by known positive high mass for conditional loss. The cases of a proposed step beyond the action range or zero high probability do not have this interpretation. If the upper high loss difference is strictly negative and the overall upper difference nonpositive, the new action passes both objectives for all compatible laws. A positive upper endpoint gives a counterexample to the corresponding nonincrease claim. At equality check whether the endpoint itself is attainable before asserting strict improvement. None of these statements verifies that a learned menu of risk scores is correct.

## 5. Why a calibration bet can use this representation

For clarity assume first that all vertex masses are positive. A nonnegative function e(y) is a valid one-record test if $E_P e\le1$ under **every** compatible label law P. The undominated tests are precisely
$$
 e_c(y)=\sum_j c_j B_j(y),\qquad c\ge0,\quad \sum_j c_j p_j=1.
\tag{4}
$$
The single index j here includes the stratum. Equivalently choose a probability vector q and take $c_j=q_j/p_j$. One can interpret (4) as the mean, conditional on y, of a likelihood ratio on the randomly rounded knot. Test factors for a sequence must be chosen before the next outcome. Arbitrary dependence inside a group permits a fixed weighted **average** of tests with correctly specified individual means. Multiplying such tests within the group would require further justification.

**Proof.** Represent the supplied feasible means by p using Theorem 1 or by explicitly including the masses. Every realized B lies in the unit simplex. Its attainable set of means is convex with closure the simplex by the vertex construction, so its relative interior includes all strictly positive p. For any relative-interior mean b let $F(b)$ be the supremum of $Ee$ over distributions with that b. This concave function is nonnegative and finite there. Otherwise mixing a point with infinite supremum with an appropriate other interior point contradicts $F(p)\le1$. Take an affine supporting majorant at p, represented on the simplex by $b\mapsto c^\top b$. For every actual y, mix a point mass at y with an arbitrarily small share of a distribution at p. The mixture is interior. The supporting inequality in the limit gives $e(y)\le c^\top B(y)$. Approaching each vertex gives $c\ge0$. If $c^\top p<1$, add a constant to the majorant to exhaust the budget. A strict improvement over such a full-budget affine test is impossible, because any y can have positive mass in some probability distribution of mean p, again by interiority.

If some $p_j=0$, restrict to the support face and the labels whose B is zero outside it. All null laws are concentrated on this set. Its attainable means are dense in that face because every positive excluded vertex has a positive preceding neighbor in the same stratum. Apply the proof there. Outside the set there is no null constraint. Test values can be infinite on those impossible observations, or arbitrarily large under a finite-valued restriction. A finite maximum does not exist there. One can always use bounded multipliers in a numerical procedure.

The complete-class principle itself is established. [Clerico on coin betting](https://arxiv.org/abs/2412.02640) and [Clerico on properly constrained hypotheses](https://arxiv.org/abs/2412.21125) are direct precedents. [Pagès and Wilbertz](https://arxiv.org/abs/1010.4642) study barycentric splitting in dual quantization. [Cox and Obłój](https://arxiv.org/abs/0901.0674) and [Beiglböck, Henry-Labordère and Penkner](https://arxiv.org/abs/1106.5929) illustrate related robust bounds using limited information on the law. We claim no priority for interpolation, convex-order reasoning or affine tests. The specific questions for independent review are the identification from **joint thresholded absolute-loss comparisons with as few as three actions**, the exact band for a within-menu query and what is gained by using the identified variance in risk estimation.
