# A real observation in a stratified sample

[Theory design P167](protocol-167.md) · [Bounded movement](origin.md) · [Exact model means](excess.md) · [Implementation](../experiments/excess_core.py)

The difficulty with [exchanging labels](assignment.md) is that a calibration set with no high labels stays empty. When a model supplies a full conditional distribution, we can alternatively ask what scale of gain it predicts across the **entire** range of plausible labels. Here is a way to include the observed label exactly once and retain the ability to limit how far the comparison can move.

## 1. Stratified panels

Suppose independent observations have inputs $X_i$ and labels $Y_i$. The model specifies a conditional CDF $F_i$ given the available input. All candidate predictions are fixed functions of the inputs. Use L equal intervals of probability and a common original position J chosen uniformly and independently. Independently for each i do the following.

1. Find the probability coordinate of the measured label, randomizing uniformly within the jump of $F_i$ if there is an atom. Identify the containing interval. Place the true label at J.
2. Draw one independent uniform point in each remaining interval. Transform these to labels with the generalized inverse CDF. Assign them uniformly without replacement to the other positions.

At a correct law the randomized probability coordinate is uniform. To see this, couple the observed label to the quantile of a uniform variable. Conditional on a label at a jump, the original coordinate is uniform in the corresponding interval. Away from jumps, the CDF value recovers the coordinate almost surely. The procedure regenerates this joint law. Thus for any fixed J the result in each row is a full independent set of stratified draws with a uniform permutation of intervals. The rows are independent. This conditional law of the table given J is identical for every J, so the original position is still uniform given the unmarked table. Each column has the same law as the original data. Different columns are dependent. If subsequent processing is permutation equivariant, the implementation may place the observation first throughout.

This is Latin hypercube sampling in probability space with one observed point. Ordinary stratification and randomized quadrature are established. See [McKay, Beckman and Conover](https://doi.org/10.1080/00401706.1979.10489755) and [Basak, Bect and Vazquez](https://arxiv.org/abs/2203.00423) for background on designs and monotone integration. The point of this calculation is the risk of a protected estimator with one actual observed panel. Under misspecification the empirical observation remains in the calculation even when it is outside the predicted support. In that case the implementation uses the first or last stratum as appropriate. Exchangeability is no longer assumed.

## 2. A sharp bound for high absolute-error differences

Fix the inputs, positive weights $w_i$ and vectors of M actions $q_i$. Let P denote projection off the constant vector across the actions. Set
$$
 G_i(y)=-w_i\,1_{\{y\ge t\}}\,P |q_i-y\mathbf 1|,\qquad
 a_i=w_i\|Pq_i\|,\qquad a=\max_i a_i.
$$
The removal of a constant corresponds to comparing every pair of actions. In particular $\|Pq\|^2=M^{-1}\sum_{j<k}(q_j-q_k)^2$. The reverse triangle inequality on each pair gives $\|G_i(y)\|\le a_i 1_{\{y\ge t\}}$. This does not require bounded labels. For ordinary gains drop the indicator. Let $p_i=P_Q(Y_i\ge t\mid X_i)$, let A be the column average of gains over rows and B the average of A over columns. C is the exact conditional mean of A under the model.

**Theorem 1.** At a correct model, conditionally on the inputs,
$$
 E[B\mid X]=C,\qquad
 E[\|B-C\|^2\mid X]\le\frac1{n^2}\sum_i a_i^2\min\left(\frac{p_i}{L},\frac5{4L^2}\right).
\tag{1}
$$
One can replace $5/4$ by one for ordinary gains. Both bounds on the inverse-square term are sharp over the stated choices of distributions and actions for $L\ge2$. A second valid bound replaces $a_i^2 p_i$ in the first term of the minimum by $E_Q\|G_i\|^2$ conditional on the input.

**Proof.** Averaging over columns removes all permutations. Conditional on X the remaining samples are independent across rows and strata, so their squared norm variances add with divisor $n^2L^2$. On each row the sum of conditional second moments over the strata is exactly L times the second moment for one label. Dropping squared means gives the first term.

Consider one pair of actions with distance d. Up to sign the difference of their two absolute errors increases in the label from $-d$ to d. The difference composed with the quantile function is still increasing. On disjoint strata, the sum of the ranges is at most $2d$, so the sum of their squares is at most $4d^2$. The variance on any stratum is no larger than one quarter of its squared range.

For the high-label variant, strata below the cutoff contribute nothing and at most one stratum spans the cutoff. If the high-label range in that stratum contains zero in its closed interval hull, adding the zero value for ordinary labels does not enlarge the range. Otherwise the enlarged range there is at most d. The remaining strata use at most $4d^2$ of squared range as before. Thus the total is bounded by $5d^2$. Summing the variance inequalities over all pairs with multiplier $w_i^2/M$ gives (1).

To attain the high constant, use two actions at or above the cutoff separated by d. In the first stratum put half the mass below the cutoff and half at the smaller action. In the second put half at each action. All later strata have the larger action. The high pair differences in the first two strata are respectively $(0,-d)$ and $(-d,d)$ up to sign. The stratum variances sum to $5d^2/4$. The ordinary bound is attained with one equally split stratum and constant others. At the other extreme, when high cases have probability $p<1/L$ and all have a fixed maximal gain vector, only the last stratum varies. Its contribution before the row averaging is $a_i^2(p/L)(1-Lp)$, approaching the first bound for $Lp$ small.

This calculation applies to a **difference** of two absolute losses. For a single unbounded loss, one remote label can make the within-stratum variance arbitrary.

## 3. Protecting the measured column

For $L\ge3$ use [the constrained adjustment](origin.md#1-construction) with the raw second-moment rule of its Theorem 3, replacing h by
$$
 s(u)=\min(1+u,\max(L,uL^2/n)),\qquad h(u)=\log s(u).
$$
The moment and radius are calculated separately at each column. The oracle risk below is the variance of the model mean over the inputs at a correct law. Assume a common deterministic a bounding the row envelopes for population comparisons. With a bound selected from X, read the null results conditionally before averaging. At $a=0$ use zero. Put $m=\sum_i E\|G_i/a\|^2$ and $\Delta(m)=1+\min(m/L,n/L^2)$.

**Theorem 2.** The estimate T is unbiased at a correct law and
$$
 R(C)\le R(T)\le\min\{R(A), R(C)+540 a^2\Delta(m)/n^2\}.
\tag{2}
$$
If the actual data are independent, the model is arbitrary and the actual second-moment scale is at most m, the worst-case risk is bounded by
$$
 (2+o(1))\, a^2m\log s(m)/n^2
\tag{3}
$$
when $s(m)\to\infty$. In the class including two-action absolute-error gains, the leading constant is necessary under an oracle requirement as in (2), with any fixed admissible absolute multiplier. The result relates the price to the accuracy required at a correct law. It does not say that extra simulations are intrinsically costly in risk.

**Proof.** Conditional on X, the null moment scale is $m_X=\sum_i E(\|G_i/a\|^2\mid X)$. Every column marginal has independent rows. The proof of [the empirical-radius theorem](origin.md#3-estimating-the-scale-from-each-assignment) with b equal to one uses identical distributions only to name the summands. Its inequalities apply to independent bounded vectors centered by their respective means. The only facts about h used for the null bound are monotonicity, $s\ge1$ and the moment lower-tail inequality for its upper scale. The feasible upper scale is again an interval because $h(u)/u$ decreases. On the middle constant part this is immediate, and on a segment $\log(uL^2/n)$ its derivative after division by u has sign $1-h(u)<0$ since $\log L>1$.

Apply the same argument about the **conditional** center C. The resulting conditional mean squared deviation of T from C is bounded by 17 times that of B plus $512 a^2(1+m_X)/(n^2 s(m_X))$. We have $(1+u)/s(u)\le\Delta(u)$. Equation (1) bounds the deviation of B by $5a^2\min(m_X/L,n/L^2)/(4n^2)$. Adding, then taking expectations and using concavity of $\Delta$, proves (2). Conditional convex contraction also gives the comparison to A.

For (3), use only the actual panel. If U is its upper scale, $U\le2S+4h(U)$ still gives $E U^2=O((1+m)^2)$ since $h(u)\le\log(1+u)$. The defining inequality and Cauchy–Schwarz imply $E U\le m+O(\sqrt{m\log(1+m)})$ using this second-moment estimate and Jensen on $\log(1+U)$. We do not assume h is concave. For $u>m$ each branch has slope at most $1/u$ where differentiable. Thus $h(u)\le h(m)+u/m$ for all nonnegative u when $m>0$. This gives $E[U h(U)]\le(1+o(1))m h(m)$ and $E h(U)^2=O(h(m)^2+1)$. The same movement and triangle inequalities as in the path proof yield (3).

For necessity use two forecasts, the reference 7 and the sign-dependent proposal in [the signed construction](origin.md#4-a-sharp-cost-tied-to-the-required-precision). Set their distance to $\sqrt2 a$ so the centered gain has scalar contrast $\pm a$ along a unit direction and vanishes below the cutoff. The model takes independent input and label signs and high probability $m/n$. At this null C is zero and an eligible estimator has squared risk $O(a^2\Delta(m)/n^2)$. Write $d=\min(m,\max(L,mL^2/n))$. Then $\Delta(m)/m\le2/d$ and $\log d\sim\log s(m)$. Tilt the actual law by $1+\rho XY$ with $\rho=\sqrt{2(1-\delta)\log d/m}$. The supplied law stays fixed. The same likelihood argument as for the assignment path gives the lower constant two along that unit contrast. In comparing a particular pair of fixed forecasts the scale a must reflect their norm envelope. A rare class with probability zero needs no lower-bound argument.

## 4. What this adds to the experiment

At high prevalence, ordinary simulation leaves a variance of order $1/L$ times the conditional variance. Stratification can reduce the numerical part to order $1/L^2$ in envelope units. At very low prevalence the first term in (1) can be the relevant one. Exact analytic integration is still the strongest numerical control whenever it is feasible. In the [application](protocol-166.md) we retain true, possibly out-of-support observations and report performance against that control. The result cannot be read as evidence of forecast calibration or independence across stations.
