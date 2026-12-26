# A rank-to-quantile rule for reducing error on large outcomes

Proposed on 20 December 2026. [Fixed experiment](protocol-11.md) · [optimizer](../experiments/quantile_budget.py) · [inference](../experiments/quantile_rule.py) · [tests](../tests/test_quantile_budget.py).

**Question.** A forecaster often has thousands of moderate outcomes but very few extreme ones. Could the forecaster use estimates of ordinary quantiles to budget an improvement, while needing only the *order* of estimated large-outcome probabilities to decide where to spend it?

The construction below separates these two sources of evidence. It yields one table of score cutoffs per deadline. At inference each table selects two adjacent conditional quantiles and an interpolation weight. On a new record it needs no other stations, no later samples and no knowledge of the distribution of the test batch. Its worst-case claims concern a stated model and a weighted design measure. Incorrect quantile bounds, rank errors and movement of the input distribution remain genuine failure modes.

## 1. What to predict

Let \(r(x)\) be the reference and \(T\) be the large-outcome boundary. Permit an increase to any \(a\in[r,h]\), where \(h<T\) if a nonzero change is possible. Take \(h=r\) above the threshold and in any protected rounding band. An increase by \(v=a-r\) then saves **exactly** \(v\) in absolute error for *every* possible \(Y\ge T\), and preserves the high decision. This is a deterministic claim, even if the statistical model fails. The seismic test also keeps the original M3.95 decision.

Write \(X\) for the inputs available at this deadline. At each input divide \([r,h]\) into consecutive pieces by
\[
 r=z_0\le z_1\le\cdots\le z_L=h.
\]
For each nonempty piece \(l\), suppose \(\Pr(Y<z_l\mid X)\le p_l\), where the common probability levels are increasing, \(p_L=1\). In the experiment, the knots come from quantiles of a stressed distribution as in [P2](method.md). These lower quantile bounds can in principle be supplied by any estimator. The probabilities refer to a strict inequality, which matters at rounded labels.

For any change from \(u\) to \(v\) inside piece \(l\), its conditional increase in mean absolute error is at most
\[
 \int_u^v [2F_X(y)-1]\,dy \le (2p_l-1)(v-u).
\]
In fact the integral is the exact increase. The resulting bound is jointly **sharp over the quantile constraints**. Discard empty pieces. Put cumulative mass \(p_l\) at the left endpoint of each retained piece by adding the increment over the previous retained level. If the last positive piece ends before price 1 is reached in the list because later pieces are empty, put remaining mass at \(h\). This single law attains the upper bound at every admissible action. The construction accommodates atoms. It need not be a least-favourable law for any narrower model such as a density-ratio band.

Every choice of high probability, including 0 or 1, is consistent with the upper bounds, since a mixture of labels \(h\) and \(T\) satisfies them on moving rows. On immovable rows there are no imposed knots. Any order restriction on high probabilities allows the all-zero vector, so the adverse mean remains sharp. If a positive prevalence is required one can take a limit after mixing a vanishing proportion of high labels. Mean robustness is required uniformly. The law producing the worst mean need not maximize the comparative shortfall in tail gains.

## 2. Reduce the problem to an ordered resource allocation

Take any finite design of inputs with nonnegative weights summing to one. The empirical training panel and the population of interest should be distinguished. Set \(c_l=2p_l-1\). Increasing the prediction through all pieces with \(c_l\le0\) is weakly preferable for both objectives. These pieces give a free movement and a total **guaranteed saving under the model** \(G\) equal to minus their total weighted cost. Allow extra cost \(B=\eta G\), \(0\le\eta\le1\). The model then gives mean change at most \(-(1-\eta)G\).

Order distinct risk scores from largest to smallest, indexed by \(i=1,\ldots,m\). Ties form one row. Let \(f_i\) be total weighted free movement in row \(i\). Number the positive prices \(0<c_1<\cdots<c_K\). Let \(d_{ik}\) be the total weighted length available at positive price \(k\) in row \(i\). These are *input-dependent* lengths before summing, even inside a tie. A decision buys \(x_{ik}\in[0,d_{ik}]\) with total cost at most \(B\). Cheaper pieces in the same row have priority because their value per unit is identical. Last-piece purchases can be spread proportionately among tied inputs. In particular this relaxation never needs disjoint portions of a single interval.

The model for the second objective is \(q(X)=g(s(X))\) for an arbitrary nondecreasing probability map \(g\) of the score. Equal-score inputs are assigned equal conditional high rates. This can be a strong assumption. Without it one must additionally control within-score variation. The unnormalized high-label gain is \(V_q(x)=\sum_i q_i(f_i+\sum_k x_{ik})\), with \(q_i\) nonincreasing in row index. Prevalence cancels when taking ratios of gains.

Let \(S_j(x)=\sum_{i\le j}(f_i+\sum_k x_{ik})\) and \(R_j=\max_{x}S_j(x)\) subject to the price constraint. The oracle \(R_j\) adds all free movements in the prefix and spends the full available budget on the cheapest paid pieces inside that prefix, up to capacity. For each fixed rule,
\[
 \inf_{\text{ordered }q:\operatorname{OPT}(q)>0}
 \frac{V_q(x)}{\operatorname{OPT}(q)}
 = \min_{j:R_j>0}\frac{S_j(x)}{R_j}.
\]
This follows by decomposing \(q_i=\sum_{j\ge i}(q_j-q_{j+1})\), \(q_{m+1}=0\). Prefix indicators are allowable rates. The oracle knows the high rates and faces the *same* robust mean constraint. No oracle gets to use a particular realized outcome at prediction time. If every opportunity is zero we use a vacuous ratio of one and claim no improvement.

## 3. The minimum bill is a sum of prefix deficits

Here is the useful simplification over the earlier [two-heap construction](rank-budget.md). The price alphabet is common even though movement lengths and score distributions need not coincide. For a requested fraction \(\alpha\in[0,1]\), let
\[
 D_{jk}=\sum_{i\le j}d_{ik},\quad
 A_{jk}=\sum_{i\le j}f_i+\sum_{\ell<k}D_{j\ell},\quad
 b_k=\max_{0\le j\le m}\{\alpha R_j-A_{jk}\}.
\]
The empty prefix has all quantities zero. Use \(c_0=0\) and \(b_{K+1}=0\), since all capacities suffice. Then the **exact minimum extra bill** for \(S_j\ge\alpha R_j\) simultaneously is
\[
 C(\alpha)=\sum_{k=1}^K(c_k-c_{k-1})b_k.
\]

*Necessity.* For every price \(k\), any prefix has at most \(A_{jk}\) units from free and strictly cheaper capacity. Some prefix must therefore receive at least \(b_k\) units priced \(c_k\) or more. Summing over price differences gives a lower bound on the bill, using the telescoping expression for each unit price.

*Attainment.* For each \(k\), let \(j_k\) be the **last** maximizing prefix in the definition of \(b_k\). Take \(j_{K+1}=0\) as an empty boundary. Subtracting the nondecreasing function \(D_{jk}\) from the prefix deficits when going from \(k\) to \(k+1\) cannot move the last maximizer to the right. For the last price the specified empty maximizer also works. Comparing the two maxima at each other's indices gives
\[
 D_{j_{k+1},k}\le b_k-b_{k+1}\le D_{j_k,k}.
\]
At each price take \(b_k-b_{k+1}\) units, starting from the highest score. Every price class fills all rows through \(j_{k+1}\) and nothing after \(j_k\). Hence cheaper classes are exhausted before costlier units in any row. For a prefix \(j_{k+1}<j\le j_k\), every cheaper class in the prefix is filled and all purchases of more expensive classes are already inside the prefix. The movement there equals
\[
 \min\{A_{jk}+b_k,\ A_{j,k+1}+b_{k+1}\},
\]
which is at least \(\alpha R_j\). For \(j>j_1\), all purchases are in the prefix and the requirement follows from \(b_1\). This attains every deficit bound simultaneously and proves the formula.

**Implementation.** The bill is convex and nondecreasing in \(\alpha\). Test one first, then bisect 36 times for the largest affordable value. For \(n\) distinct or repeated inputs, capacities and all prefix oracles need \(O(n\log n+nK)\) time including sorting. The subsequent solves need \(O(mK\log(1/\epsilon))\) time and \(O(mK)\) space in the vectorized implementation. There is no call to a general optimizer. The independent tests use separate linear programs for the singletons, prefixes and simultaneous optima on 78 randomized problems, plus tie and extreme-support cases.

## 4. Why only two quantiles are needed at prediction time

In each positive price class, the allocation uses a prefix of scores and at most a fraction of a single tied score. Choose the cutoff inside the interval of maximizing indices above, including when capacities are zero. This makes the selected price fractions at any score a string of ones, at most one fraction, then zeros. The fitted function extends to new scores by those same cutoffs. For a new input, interpolate between the end of its last fully paid piece and the end of its next piece. Therefore, apart from the score and the reference, only two quantiles are needed. The unreserved policy stores one threshold and tie fraction per price. With 24 prices this is 48 numbers. A strictly increasing relabeling of a score, including its cutoffs, changes nothing. The statement does not cover a change of the quantile bounds or finite-precision ties.

## 5. How much to trust the ordering

There is also an exact trade-off for **incorrect** ordering. Let \(H_i\) be the best total movement for row \(i\) alone if given the full budget, including its free quantity. For arbitrary rates, the exact minimum competitive ratio is \(\min_{i:H_i>0} S_{\{i\}}/H_i\). The proof uses singleton indicators in place of prefixes. A required ratio \(\beta\) is therefore obtained most cheaply by forcing each row to buy \((\beta H_i-f_i)_+\) units at its cheapest prices. Bisection gives the largest feasible \(\beta\). For a requested fraction of it, subtract the mandatory quantities from capacities, add them to free movement, subtract their bill from the budget and use the deficit formula with the **original** prefix oracles. This traces the optimal consistency versus robustness trade-off. Nonzero reserves can require a separate floor per row, hence are a diagnostic in the current protocol.

If an actual rate vector \(q\) is not ordered, put \(u_i=\min_{h\le i}q_h\). This is the largest nonnegative ordered minorant. A rule with both ratios \(\alpha\ge\beta\) satisfies
\[
 V_q(x)\ge \beta\operatorname{OPT}(q)
 +(\alpha-\beta)\operatorname{OPT}(u).
\]
Indeed apply the two guarantees to \(u\) and \(q-u\) separately and use subadditivity of the oracle. The result describes risk from disorder within the *fixed* design. Observing a zero or one on a particular test row does not reveal its conditional probability.
## 6. A check for design shift that does not use outcomes

Let the design weights define a probability measure \(\mu\), and let \(\nu\) be a second design, such as a held-out input batch. For **each** price class including negative ones define
\[
 M_{\mu,l}(u)=E_\mu[(z_l-z_{l-1})\,1\{s(X)\ge u\}],\qquad
 e_l=\sup_u |M_{\nu,l}(u)-M_{\mu,l}(u)|.
\]
The supremum includes empty and full tails. Write \(E=\sum_l e_l\), \(E_C=\sum_l |c_l|e_l\), and \(E_B=|B_\nu-B_\mu|\). These are differences of observable weighted score distributions. Supremum discrepancies can be computed by merging the sorted score lists.

For a fixed cut table with zero additional reserve, each purchased fraction is an indicator of a score suffix, allowing a tie. Intersecting it with any second score suffix gives a convex combination of open and closed suffixes. Hence movement in any such suffix changes by at most \(E\), and total modeled cost changes by at most \(E_C\). In particular the mean still decreases under correct quantile bounds if the original modeled surplus exceeds \(E_C\).

For a score suffix \(A\), its oracle has the dual expression
\[
 R_\mu(A)=M_{\mu,\mathrm{free}}(A)+
 \min_{0\le v\le 1/c_1}\left\{v B_\mu+\sum_{k=1}^K(1-vc_k)_+M_{\mu,k}(A)\right\}.
\]
Here \(c_1\) denotes the smallest *positive* price. It suffices to consider 0 and the inverse prices, by fractional knapsack. Comparing at the same \(v\) bounds the difference of oracle values by \(E+E_B/c_1\). Consequently for the original table and a new ordered probability map \(q\),
\[
 V_{q,\nu}(\pi)\ge\alpha\operatorname{OPT}_\nu(q)
 -\|q\|_\infty\big[E+\alpha(E+E_B/c_1)\big].
\]
Apply the two suffix bounds to each prefix in the decomposition of the new map, including prefixes absent from the old design whose old target is zero. Sum the nonnegative differences, which telescope to \(\|q\|_\infty\). For continuous scores use the layer-cake integral. This gives an additive degradation bound, not a positive relative ratio near zero. It can be vacuous when the smallest positive price is small. Exact observed transfer diagnostics are more informative on the available designs. None of these calculations verifies the conditional quantile assumptions.

## 7. Limits of the novelty claim

Substantial pieces have precedents. [Federgruen and Groenevelt](https://business.columbia.edu/sites/default/files-efs/pubfiles/4071/federgruen_greedy_procedure.pdf) study optimality of greedy resource allocation. [Vidal et al.](https://epubs.siam.org/doi/10.1137/140965119) treat convex costs with nested constraints. [Simultaneous approximation](https://web.stanford.edu/~ashishg/papers/simultaneous.pdf), [ordinal distortion](https://www.cs.toronto.edu/~nisarg/papers/distortion-fair-division.pdf), [computation with untrusted advice](https://www.sciencedirect.com/science/article/pii/S0022000024000400) and [learning-augmented knapsack](https://openreview.net/attachment?id=AhumZOmTDf&name=pdf) are closely related comparisons. A result about optimal spending, rank robustness or a greedy algorithm in isolation would be weak.

The specific research claim worth further review is the joint construction. Sharp one-sided quantile information on *relative absolute error* leads to a common alphabet of marginal prices. The worst fraction of possible improvement across unknown monotone high-rate maps can be solved by a sum of maximum deficits. The optimal policy then extends to new inputs as a compact score-to-quantile table. The transferable object, its role in upper-tail regression and its observable shift diagnostics are more interesting than an isolated knapsack identity. A thorough prior-art comparison and a strong empirical use case are still needed.
