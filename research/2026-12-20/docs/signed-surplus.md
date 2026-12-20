# Improving an incumbent decision under uncertainty about the ranking

[P18 plan](protocol-18.md) · [signed allocation](../experiments/signed_surplus.py) · [probability to prices](../experiments/surplus_rule.py) · [evaluation](../experiments/surplus_audit.py) · [tests](../tests/test_signed_surplus.py)

The scientific question is whether a decision can be upgraded without spending more modeled error **than a strong tail-aware incumbent**. Upward-only protection forbids lowering a prediction even on a record whose magnitude is likely overestimated. This can hurt average accuracy, especially if each recorded event counts once. Allowing any downward movement removes the individual guarantee. Here we replace it with a population condition on the ordering of high-label probabilities. This is a distinct safety trade-off. The original user objective is scored separately and uses no statistical assumptions.

## 1. What survives from individual protection

The reference at input \(i\) is \(r_i\). Let \(b_i\) be an existing protected point forecast (P15 in this experiment). All permissible points \(a_i\) stay below \(T\) on movable rows. No movement is allowed on the upper rounding band and above. Therefore on high outcomes the improvement relative to the incumbent is **exactly** \(a_i-b_i\), signed. On other outcomes the absolute loss may change in either direction. No input can give a newly positive or newly negative alert at the three protected thresholds. The downward limit relative to \(r_i\) is 0.25, which also limits the largest high-label harm relative to the original baseline.

Let \(p_i\) be design weights. Suppose the true high-label probability is \(q_i=g_i z_i\), where \(g_i\ge0\) is a nondecreasing function of a score, equal at ties, and \(z_i\in[1,\kappa]\). I use a multiplicative uncertainty band around an unknown calibration curve, allowing even some local reversals of order. Define
\[
 \psi(v)=\min(v,\kappa v).
\]
For any rule, the worst unnormalized surplus at a fixed \(g\) is
\(\sum_i p_i g_i\psi(a_i-b_i)\) when the entire distortion interval is admissible. At higher rates clipped by one the expression is a lower bound. Since the order condition admits all rescaled curves with \(\max g\le1/\kappa\), this suffices for the following equivalence.

**Dominating the incumbent in high-label MAE for all compatible rates with positive prevalence is equivalent to nonnegative prefix sums of \(p_i\psi(a_i-b_i)\), after combining ties and ordering by decreasing score.** Sufficiency follows by writing \(g\) as a nonnegative combination of prefix indicators. Necessity follows by choosing one prefix with scale \(1/\kappa\), taking the upper multiplier on reductions and the lower multiplier on increases. Prevalence cancels in the comparison. The unknown rates here are probabilities on a fixed weighted input design. An indicator vector of actual outcomes need not satisfy this assumption.

## 2. A common price system for left and right moves

For any feasible interval, let \(L(v)\le F(v)\le U(v)\) bound the conditional CDF. A convex upper bound on conditional MAE change against \(r\) is the integral of \(2L-1\) from \(r\) to \(a\) for \(a<r\), and of \(2U-1\) for \(a\ge r\). The direction of integration on the left reverses the inequality. The left derivative is at most the right one at \(r\). We use the P11 density-ratio band and its 24 squared positive prices \(c_1,\ldots,c_K=1\).

On the right use the same earlier price for each piece of increasing the quantile, rounding its upper charge upward. On the left keep only the interval back to the minimizer of the majorant. The cost of buying a higher action on this interval comes from **rounding the lower derivative downward**. Its integral from the baseline is negative, so this is conservative. The piece with derivative between 0 and \(c_1\) can be traversed for free and we take the highest point on it. This creates a per-row minimum-cost action \(m_i\), possibly below \(r_i\), followed by increasing positive prices up to \(h_i\). Directly clipping the earlier positive grid to a negative starting point would not provide the correct bound.

The algorithm matches the incumbent's total majorized change. More precisely, it spends at most the cost \(B\) of moving from all \(m_i\) to all \(b_i\). An upper bound on each forecast's change relative to \(r\) does **not** bound the difference of the two forecasts' true risks by the difference of those upper bounds. The empirical test checks that separately. The quantile assumptions and the ordering assumptions serve different roles and neither follows from the other.

## 3. Pay for signed surplus in common units

Moving a distance \(u\) toward the incumbent from below adds \(\kappa u\) units of surplus. Moving the same distance past it adds \(u\). Split each available length at \(b_i\), multiply lengths below it by \(\kappa\) and divide the corresponding prices by \(\kappa\). The monetary bill is unchanged and prices remain ordered along every record. The new alphabet is the union of \(\{c_k\}\) and \(\{c_k/\kappa\}\). In particular the starting surplus \(\psi(m_i-b_i)\) can be negative. Buying a prefix of the pieces on each row leads to a single point by applying \(\psi^{-1}\). This still works if a candidate cannot or need not buy any movement on a record.

Combine weights and tied scores as in [P11](quantile-budget.md). In decreasing priority order, write \(f_i\) for the signed starting surplus of a group and \(d_{ik}\) for the available weighted length at positive price \(c_k\) in the *new* alphabet. Let
\[
 A_{jk}=\sum_{i\le j}(f_i+\sum_{\ell<k}d_{i\ell}),\qquad
 H_j=A_{j,K+1},\qquad \Delta c_k=c_k-c_{k-1},\quad c_0=0.
\]
Write \(S_j\) for purchased cumulative surplus including the signed start. For any vector \(t\le H\) the exact least bill to meet all \(S_j\ge t_j\) is
\[
 C(t)=\sum_k\Delta c_k\, b_k(t),\qquad b_k(t)=\max(0,\max_j[t_j-A_{jk}]).
\]
The proof in P11 uses only nonnegative **available lengths**, not nonnegative initial movement or monotonicity of \(t\). In particular subtracting the next cumulative length never moves the last maximizing prefix right. Filling each price by decreasing priority up to \(b_k-b_{k+1}\) realizes every requirement at once. This extends to points outside the design via the score thresholds with fractional assignment at ties.

## 4. The simultaneous comparator must repay its debts too

Each comparator here must itself preserve the incumbent at every prefix. Even the zero target may cost \(C_0=C(0)>0\). It is feasible because returning exactly to the incumbent does so within the budget. A naive unrestricted prefix knapsack could yield a comparator that spends the entire available resource on one prefix and violates safety somewhere else.

Let \(R_j\) be the best surplus a compliant competitor can achieve on prefix \(j\) alone at budget \(B\). Raise only its target to \(u\ge0\) and keep all others at zero. Direct substitution gives
\[
 C(u e_j)-C_0=\sum_k \Delta c_k[u-h_{jk}]_+,\qquad
 h_{jk}=A_{jk}+b_k(0)\ge0.
\]
Sort these \(h\)'s in increasing order within each prefix, carrying their price differences as weights \(w_{jl}\). The exact oracle is
\[
 R_j=\min\left(H_j,\ \min_{1\le b\le K}
 \frac{B-C_0+\sum_{l\le b}w_{jl}h_{jl}}{\sum_{l\le b}w_{jl}}\right).
\]
Indeed the sum of positive parts is the maximum of its active affine prefixes and zero. This solves every constrained oracle together, without a separate optimization over all the other prefixes. **At \(B=C_0\) all individual prefix optima are simultaneously achievable.** Each \(R_j\le h_{jk}\) for every \(k\), so \(C(R)=C_0\). This zero-extra-budget case also avoids unstable numerical ratios near zero.

For positive extra resources solve \(C(\alpha R)\le B\) by bisection over \([0,1]\). The resulting \(\alpha\) is the greatest guaranteed fraction of the best **robust surplus** for arbitrary ordered \(g\), where surplus is evaluated through \(\psi\) and competitors obey the same incumbent constraints. The layer-cake proof is the prefix-indicator argument in Section 1. This does not claim a fraction of the gain of an oracle that knows each realized multiplier \(z_i\). When opportunities are zero the ratio is vacuous. For \(m\) groups, excluding the initial score sort, time is \(O(mK(\log K+\log(1/\varepsilon)))\) with \(O(mK)\) storage. Quantile generation and fitting the predictive model are separate costs.

## 5. What would count as evidence

The exact formulas are checked against independent linear programs on 120 random small signed systems, including the minimum bill, every constrained prefix oracle and the final ratio. Further tests check the common price construction, independent uniform-bin integration under changes in probability, ties, the distortion inequality and the compressed rule. The held-out analyses in the *surplus_shift* tables report where prefix and price constraints actually hold on new inputs. Missing rank coverage, harms and any trade against the template should be reported.

Baseline-relative robust improvement is well established, for example in [Kallus and Zhou](https://arxiv.org/abs/1805.08593). [Simultaneous optimization](https://web.stanford.edu/~ashishg/papers/simultaneous.pdf), [resource allocation with nested constraints](https://epubs.siam.org/doi/10.1137/140965119) and [robust ordinal regression](https://link.springer.com/article/10.1007/s10994-013-5365-4) have related ideas. The priority claim worth checking concerns the signed incumbent protection with bounded within-rank distortion and the concurrent solution for the compliant oracles. A contribution based only on two-sided cost, partial order or a threshold policy would overlap strongly with existing concepts.
