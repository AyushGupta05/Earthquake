# One prediction for three different forecast benchmarks

[Question and scope](protocol-191.md) · [Earlier two-forecast rule](protocol-58.md) · [Information available at a single recording](menu-geometry.md)

A forecast that reduces average earthquake error may underestimate the largest events. Another may be accurate for large events and much too high for small ones. A common strategy is to average the two. We ask a different question. **How much of the benefit of choosing the forecast after learning whether the label is high can one keep without seeing that label?**

We describe a class of explicit lower bounds. Each uses the average gains of a menu of point forecasts on low and high outcomes and an additional calculation using their **predictions alone**. Three probability distributions on the menu serve distinct purposes. The procedure issues one real number from a single feature vector. No outcome or other test record is needed to apply the fitted rule.

The important distinction is between a pointwise worst-case comparison, which holds without a statistical model, and a gain estimate obtained by plugging in calibration averages. The latter can fail under shift or estimation error. We make no claim about operational earthquake warnings.

## 1. A case no common mixture can solve

Let the reference always issue zero and the high cutoff be one.

| Probability | Label | Forecast A | Forecast B |
|---:|---:|---:|---:|
| .9 | .5 | .5 | −2 |
| .1 | 1 | −1 | 1 |

The ordinary gains in absolute loss are .35 and −1.70. The high gains, with a zero contribution for a low outcome, are −.10 and .10. No lottery over these forecasts and the reference has both positive gains. Even a common **point average** with nonnegative weights cannot do it. Positive high gain requires more weight on B than A, which costs more on low rows than it can earn on the high row.

The construction below can certify **.35 ordinary gain and .10 high gain**. Use A as the low benchmark and B for both high roles. The resulting rule takes the upper of the two forecasts on these inputs. The cost of not seeing the stratum is bounded by .2 on average. Its actual ordinary gain is .55 and its actual high gain is .10. The same upper-of-two formula can be a poor choice for other forecast locations.

## 2. The benchmark class

At a feature vector let q be m point forecasts including reference r. Define
$$
 g_j(y)=|y-r|-|y-q_j|,\quad
 L_j=E[g_j(Y)1_{\{Y<T\}}],\quad H_j=E[g_j(Y)1_{\{Y\ge T\}}].
$$
Use a fixed distribution of features, including a finite design with nonnegative weights summing to one. The ordinary vector of gains is $L+H$. Every high gain uses the **same denominator** as the ordinary gain. Dividing by a common positive high prevalence after the calculation does not affect comparisons. Zero prevalence makes strict high improvement impossible.

For an ordinary benchmark draw an action from mixture $\lambda$ if the outcome is below T and from $\mu$ if it is at least T. For the high-only benchmark draw from $\theta$ on high outcomes. These three probability vectors do not depend on the record. We use the benchmarks to compare losses. We never implement the label-dependent selection.

For a proposed deterministic prediction z, ask for a bound on its *excess* over each benchmark. Take a supremum over all real labels at that feature vector, separately for each loss. Average the two charges over features. Subtract them from $L\lambda+H\mu$ and $H\theta$ respectively. This gives two valid lower bounds on the actual gains. We characterize all pairs dominated by these certificates.

## 3. Exact cost and prediction

For any mixture w write
$$
 m_w=\sum_j w_j q_j,\qquad
 l_w=T-\sum_jw_j|T-q_j|,\qquad u_w=T+\sum_jw_j|T-q_j|.
$$
These depend only on the forecasts and the known cutoff. Define
$$
 a=\max(l_\lambda,m_\mu),\quad b=\min(m_\lambda,u_\mu),\qquad
 c=(a+b)/2,\quad C=(a-b)/2,\quad I=[m_\theta,u_\theta].
$$
Let $p$ be the projection of c on I, and put $D=|c-p|$. Expectations of C and D below use only the distribution of the features.

**Proposed characterization.** At fixed lotteries the attainable lower pairs $(A,B)$ are exactly
$$
 \begin{split}
 A&\le A_0=L\lambda+H\mu-EC,\\
 B&\le B_0=H\theta,\\
 A+B&\le A_0+B_0-ED.
 \end{split}
 \tag{1}
$$
Every nondominated pair can be issued as
$$
 z=c+s(p-c),\qquad
 (A,B)=(A_0-sED,\ B_0-(1-s)ED),\quad 0\le s\le 1.
 \tag{2}
$$
There is only **one scalar** s for the entire population. Thus neither station-specific weights nor independent choices of s for each feature vector can improve this frontier at fixed benchmark distributions. This concerns these particular lower bounds. A different class of benchmark distributions that itself varies with x would need additional gain estimates.

**Proof.** For any real y and z, $|z-y|$ is the maximum of $z-y$ and $y-z$. Subtract $\sum_jw_j|q_j-y|$. The first resulting term is nonincreasing in y, the second nondecreasing. On $y<T$ their suprema are $z-m_w$ and $l_w-z$. On $y\ge T$ they are $z-u_w$ and $m_w-z$. One-sided limits give the correct result even for the open stratum. For the high-only charge there is also zero from all low outcomes. Hence the two exact charges are
$$
 \max\{a-z,z-b\}=C+|z-c|,\qquad
 \max\{0,m_\theta-z,z-u_\theta\}=\operatorname{dist}(z,I).
$$
C may be negative. In that case both parts of the ordinary benchmark can be improved simultaneously with certainty. Clipping C at zero discards this benefit. Since $|z-c|+\operatorname{dist}(z,I)\ge D$, (1) is necessary. On the segment from c to p both charges are affine and attain equality in the sum. Any nonnegative aggregate allowances with sum at least $ED$ can be met by some common s, including when $ED=0$. This proves sufficiency. Randomizing z cannot improve these convex charges.

The prediction lies in the range of the menu. In fact a and b each lie in that range by $l_\lambda\le m_\lambda$ and $u_\mu\ge m_\mu$, and projecting c onto I retains the range. If $\lambda=\mu=\theta=w$, then $a=b=c=m_w$ and both charges vanish. The certificate includes every common lottery and uses its mean as the single reported forecast.

In the first example the low row has $c=p=.5,C=D=0$. On the high row $a=1,b=-1,c=0,C=1,D=1,p=1$. Setting $s=1$ gives the stated certificates.

## 4. Learning the three distributions

The sets defined by (1) together with the three simplices are convex. The two essential penalty terms are
$$
 C=(a-b)/2,\qquad C+D=\max\{C,m_\theta-b,a-u_\theta\}.
 \tag{3}
$$
Both are maxima of a constant number of affine functions of the mixtures per row. Although there can be many linear pieces, at any proposed triples we can evaluate both penalties and supporting planes in $O(nm)$ time for n rows. Accumulate coefficients of any active face in each row with the row weights. One plane for the ordinary upper bound and one for the sum are sufficient to separate a violating proposal. This gives a formulation with three concave upper bounds, independent of n in the number of optimized variables. An explicit polyhedral expansion uses auxiliary variables or additional planes.

To optimize the project criterion require $A,B\ge0$ and maximize $(A^2B)^{1/3}$. This is concave and homogeneous. For a fixed triple with $E D>0$, the unconstrained optimal s along (2) is
$$
 (A_0-2B_0+2ED)/(3ED).
$$
Clip it to the feasible interval $[0,1]\cap[1-B_0/ED,A_0/ED]$. If $ED=0$ the triple has a single best pair. The supporting planes of the utility are $(2r^{1/3}A+r^{-2/3}B)/3$ for $r>0$. Their infimum is the objective. These facts allow numerical upper and lower bounds from a succession of small linear programs.

An independent check on a claimed optimum uses the following observation. Multiply valid upper planes on $A,B,A+B$ by any nonnegative prices whose two coordinate totals cover those of a positive utility tangent, or a probability mixture of such tangents. This upper-bounds the utility by an affine form in the three lotteries. Its supremum is a sum of three maxima of coefficients, with the constant added once. Ties and an unconverged primal solution present no obstacle to obtaining a numerical upper estimate by this argument. Floating-point feasibility and arithmetic errors require separate attention.

## 5. Why support can grow

The older rule needs at most two actions for a point on the upper edge of its planar lottery region. In (1) **arbitrarily many** can be necessary for the optimal certificate, including for a two-loss product.

Take any even integer m at least two, cutoff two and reference zero. There are m regular forecasts and one specialist. Use any positive masses on the following rows, with all m rows of the first type equally likely.

* On low row i the label is one. Regular forecast i is one and every other regular forecast is zero. The specialist is $1/m$.
* On an extra low row the label is one. All regular forecasts give one and the specialist gives zero.
* On a high row the label is two. Half the regular forecasts give one, half give three, and the specialist gives two.

All regular forecasts have the same, maximum, low gain. The specialist alone has maximum high gain. Use the uniform distribution on regular forecasts for $\lambda$ and the specialist for both other roles. All charges are zero. The resulting gains are the sum of both stratum maxima and the high maximum, respectively.

No ordinary certificate can exceed that sum. On each low row every forecast is below T, so $l_\lambda=m_\lambda$ and the ordinary charge cannot be negative. On the high row the benchmark high gain minus the ordinary charge is at most the gain of a perfect forecast. Thus equality forces $\lambda$ to achieve the maximum low gain and the ordinary charge to be zero on every low row. Since both optimal gains are strictly positive, the product requires equality in both bounds. It forces $\theta$ to be the specialist and the high charge to vanish on **all** rows. On each regular low row a zero ordinary charge forces $z=m_\lambda=\lambda_i$. A zero high charge requires $z\ge1/m$. All m coordinates therefore equal $1/m$. This also precludes obtaining the same guarantee by mixing certificates from pure triples after computing their charges separately.
## 6. What if the only information is aggregate moments?

The three probability vectors in (1) are a restriction. Here is a larger comparison that identifies the actual lower frontier under a particular information set. This separate statement assumes a finite fixed feature design and a feasible vector of exact expected gains $M=(L,H)$ for it. Allow an arbitrary conditional law at each point with those aggregate moments. Use separate worst cases for the two endpoints. For the moment problem include the closure at each one-sided limit of a label stratum. An exact equality constraint on moments for an open support can be delicate, so we claim the dual result for this closed representation.

Write $f(y)$ for the record's vector of low and high gains over the whole menu. For either endpoint let S be its active set of labels. Allow **a separate unrestricted signed price vector** v on f for each endpoint. A certificate is
$$
 v^\top M-E\left[\sup_y\{v^\top f(y)+1_{y\in S}(|z-y|-|r-y|)\}\right].
 \tag{4}
$$
For a fixed z the largest such certificate is the exact lower gain. To see this, minimize expected gain over conditional probabilities with the given aggregate moment equalities. Between consecutive original knots of q, r and the stratum endpoints, the moment vector is affine, and the gain for z is concave in y. Replacing interior mass by the two endpoints preserves all moments and can only decrease the gain. On each unbounded outer ray the moment vector is constant and the gain is minimized at its finite endpoint. This gives a finite primal linear program with the same minimum. Dualize the moment equalities, leaving an independent probability simplex at each design point. This gives (4) and dual attainment. The argument permits different minimizing distributions for different endpoints.

Even with signed prices, computation of the charge in (4) uses only the original knots and one-sided limits. Put
$$
 a=\sup_{y\in S}\{y-|r-y|+v^\top f(y)\},\qquad
 b=\inf_{y\in S}\{y+|r-y|-v^\top f(y)\},\qquad
 d=\sup_{y\notin S}v^\top f(y)
$$
with $d=-\infty$ for the ordinary endpoint. This gives the charge
$$
 \max(a-z,z-b,d)=C+\operatorname{dist}(z,[a-C,b+C]),
 \qquad C=\max((a-b)/2,d).
$$
Everything inside a supremum or infimum is piecewise affine on the relevant intervals. For ordinary loss the interval is a singleton. For high loss it may have positive length. Replacing c, I and the two constant charges in (1) by these values gives exactly the simultaneous lower region after optimizing both price vectors. For fixed prices one s again suffices, with no restriction on z to the original forecast range in this larger problem. The constraints remain convex by expressing the sum of the two minimum joint charges as the maximum of the sum of the two separate minima and the two possible differences $a_i-b_j$ for distinct endpoints.

The probability-vector class uses prices $(\lambda,\mu)$ for ordinary loss and $(0,\theta)$ for high loss. It has a direct comparison interpretation, controls extrapolation and bounds sensitivity to approximate moments. In contrast, a signed price vector of large norm can amplify very small moment errors. Infeasible estimated moments can cause unbounded dual objectives. Equation (4) is not a license to substitute approximate test moments as if known.

## 7. Finite samples

Here is a conservative transfer calculation for (1). Take independent calibration groups g with fixed weights $w_g$ summing to one. Each contributes a probability average of recordings, which can be dependent. Use **fixed** forecasts with $|q_j-T|\le K$ on the support. Suppose the target is the same weighted mixture of group laws. Let $U_1=A_0$, $U_2=B_0$, $U_3=A_0+B_0-ED$ be the three upper coordinates, and let hats denote their direct empirical estimates using the observed labels. Put $v=\sum_gw_g^2$ and $r_*=K\sqrt{2v\log(2m)}$. With probability at least $1-\alpha$, simultaneously for all mixtures,
$$
 |\widehat U_j-U_j|\le e_j
 =2c_j r_* +2K b_j\sqrt{v\log(6/\alpha)/2},\qquad
 c=(6,2,14),\quad b=(3,2,6).
 \tag{5}
$$

For a derivation use the expected supremum of the weighted Rademacher sum, without an absolute value inside. A linear mixture over at most m coordinates bounded by K has complexity at most $r_*$ by the finite-class exponential bound. For averages within groups, sample one recording from each group's own conditional empirical weights and move the supremum inside that additional expectation. The bound for one recording per group then suffices. No such reduction is made in the actual estimator. Charge calculations can translate each forecast by T, so all $m_w,l_w,u_w$ terms use coordinates bounded by K. The complexity of a maximum of two function classes is at most the sum of their complexities, by the identity for a maximum in terms of absolute difference and the scalar contraction inequality. This holds for a minimum too. The complexities of a, b and C are thus at most $2r_*$ each. The three entries on the right of (3) have bounds $2r_*,3r_*,3r_*$. Each low or high gain mixture contributes at most $2r_*$. This gives the constants c. On a single recording only one stratum contributes to ordinary loss, $|C|\le K$ and $-K\le C+D\le 2K$. Consequently the absolute coordinates are bounded by $K b_j$. Symmetrization, bounded differences for replacement of one group and six one-sided inequalities prove (5).

For the actually deployed common s, ordinary gain is certified by $(1-s)U_1+s(U_3-U_2)$ and high gain by $(1-s)(U_3-U_1)+sU_2$. Subtract the corresponding weighted sums of the error bounds with **absolute coefficients** from their empirical versions. This also covers data-dependent choices of the lotteries and s. The bounds can be too large to be useful. More precise estimates of the moment terms can be handled separately via a uniform coordinate error bound and the same simplex argument for charges. Calibration in overlapping fits, approximate moment estimates, final refitting and future distribution shifts need further justification. The reported earthquake outcomes are empirical.

## 8. More than two endpoints

For any fixed collection of benchmarks with charges $C_j+\operatorname{dist}(z,I_j)$, the entire upper set of attainable cost vectors on a finite design is convex, by pointwise convexity. It is closed because one may restrict z to the smallest interval containing all the endpoints at each record. It is determined by minimizing every nonnegative linear price combination of costs. This separates over records. A weighted median of the two ends of every interval, each carrying the interval's price, minimizes the weighted distances because twice the distance to an interval is the sum of the distances to its ends minus its length.

Only finitely many price rays are needed for any fixed number of endpoints. Along a line between consecutive ordered interval ends the derivative is a sum of prices with coefficients from $\{-1,0,1\}$. Cut the nonnegative price cone by all the corresponding zero hyperplanes. Within each cone a minimizing endpoint can be kept fixed at every record, so the minimum is linear and its values on the extreme rays suffice. The arrangement is independent of the records. For two endpoints these rays give exactly the two individual prices and the equal-price sum in (1). For a fixed interval of active labels the same construction follows by taking the appropriate extrema in (4).

## 9. Prior work and limits on novelty

Minimax aggregation using constraints on expert performance is established. [Balsubramani and Freund](https://arxiv.org/abs/1503.01811) derive a clipped transductive rule for binary classification and [extend it to general binary losses](https://arxiv.org/abs/1510.00452). [Mazzetto and colleagues](https://proceedings.mlr.press/v139/mazzetto21a.html) study adversarial multiclass learning with weak supervision. [Adversarial label learning](https://www.jmlr.org/beta/papers/v22/20-537.html) uses related constraints. [Arieli, Babichenko and Smorodinsky](https://arxiv.org/abs/1710.02838) and [Guo, Li and Mu](https://arxiv.org/abs/2606.31020) study forecast aggregation with different information on the experts. Linear-program duality, weighted medians, geometric-mean utility, uniform convergence and clipping are standard.

The specific proposed contribution is the exact three-inequality frontier for a **single real prediction with simultaneous ordinary and outcome-masked error certificates**, its tight realization with one interpolation parameter, the separation from all common mixtures, and the growing support requirement. The dual extension clarifies which additional assumptions or information a stronger comparison uses. Independent scrutiny and broader related-work checks are needed before making a priority claim.
