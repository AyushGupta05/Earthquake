# How to improve on large outcomes when only their ranking is credible

Developed 20 December 2026. The comparison here concerns how much of the possible *absolute-error saving on high labels* we recover using a single rule. A forecast of 0.001 and another of 0.0001 are very different if used as weights. With only a handful of large earthquakes there may be more evidence for their order than for the tenfold ratio.

## Setup

Use the reference \(r\), maximum movement \(d\), groups \(i\) and step \(s_i\) from [the bounded-moment argument](moments.md). In particular \(r+d<T\) on moving examples. An upward move \(d\,s_i\) reduces the error by exactly \(d\,s_i\) on every label \(Y\ge T\), and can never harm those labels. It also preserves the decision at \(T\). This excludes improvements that depend on newly crossing the threshold.

The key quantities are movement mass \(w_i=E[d\,1_i]\), and the **movement-weighted** high-label rate \(q_i=E[d\,1_i1_{\{Y\ge T\}}]/w_i\). Throw out groups with zero movement mass. The unnormalized saving on high labels is \(V_q(s)=\sum_i w_i q_i s_i\). When comparing two policies for the same population, the prevalence cancels. A ranking of ordinary high-label frequencies is insufficient in general.

Let \(L_i\) be the sharp concave lower bound on the truncated positive residual moments using only the measured lower ordinates, **no probability floor**. Define \(G_i(s)=2L_i(s)-s\). Fix a required minimum overall saving \(b\) between zero and \(M=\sum_i w_i\max_s G_i(s)\). The feasible set consists of steps in \([0,1]\) with \(\sum_i w_iG_i(s_i)\ge b\). This is a worst-case *model* constraint on average MAE. Correctly knowing only the order of \(q\) cannot ensure the constraint on new data. In particular, using estimated ordinates is not a statistical guarantee.

Every high-label vector in \([0,1]^m\) can be compatible with these moment lower bounds for real-valued outcomes. Conditional on moving, assign the requested high fraction to \(T\), and the rest to \(r+d\). Both give the maximal truncated moments. Conversely the worst mean from the moment construction is attainable with zero high rates, or approached with positive rates tending to zero. These need not be the same population. We require the mean bound uniformly and compare to competitors satisfying the same uniform bound.

## Competitive ratio from a ranking

Index groups by the hypothesized order \(q_1\ge\dots\ge q_m\). The question is
\[
\max_{s\ \mathrm{feasible}}\ \inf_{q:\,\max_u V_q(u)>0}
\frac{V_q(s)}{\max_{u\ \mathrm{feasible}} V_q(u)} .
\]
Here the infimum takes only ordered nonnegative rates in the stated range. Let \(S_j(s)=\sum_{i\le j} w_i s_i\) and \(R_j=\max_{u\ \mathrm{feasible}} S_j(u)\). Skip prefixes with zero optimum. Then **the inner ratio equals \(\min_j S_j(s)/R_j\)**.

Indeed \(V_q(s)=\sum_j(q_j-q_{j+1})S_j(s)\), with \(q_{m+1}=0\). If all prefix inequalities hold with factor \(\alpha\), then \(V_q(s)\ge\alpha V_q(u)\) for every feasible \(u\). Each prefix indicator is itself a permissible rate vector, proving equality. Ties in a supplied score are broken deterministically for the hypothesis. There is no assumed lower bound on prevalence. If all optima vanish we return the reference with the convention that the ratio is vacuous.

This compares to a policy with the same grouping, movement caps and mean constraint, given the **correct rates**. It says nothing about an oracle that gets to see the label of a particular test observation. A maximin raw saving would be zero because zero rates are allowed.

## Two greedy algorithms

The largest maximizer \(s_i^0\) of each \(G_i\) can be taken for free. A step below that point is weakly dominated for every admissible rate and every constraint. Start with those free steps, having budget \(B=M-b\). Every segment of \(G_i\) after its maximizer supplies an additional quantity \(w_i\Delta s_i\) at constant cost \(-\Delta G_i/\Delta s_i\) per unit. These prices are nonnegative and nondecreasing within group.

1. Compute **every prefix oracle** in a single scan. For each newly added group insert all its segments into a max-heap of selected capacity. Drop the costliest capacity until the same budget \(B\) suffices, splitting the last item if necessary. Add the free part separately. Discarded higher-cost capacity from previous prefixes can never be necessary when the choice set expands and the budget stays fixed. Fractional knapsack and the within-group cost order give the exact \(R_j\).
2. For a proposed factor \(\alpha\) solve a **minimum-cost cumulative cover**. Process the same ordering with a fresh min-heap of still available capacity. At each prefix add the free steps and buy only enough cheapest capacity available so far to cover \(\alpha R_j\). Earlier leftovers stay available. This is feasible for the factor exactly when its total cost is at most \(B\).
3. For the second claim, maintain a minimum-cost solution containing all greedy purchases so far. If the current requirement is not met by those purchases and the free units, a feasible extension must buy the shortage from that prefix. Exchange any more expensive extension purchase for the selected available cheaper units. Earlier requirements were already met, and all later requirements see both units in the same cumulative sum. Ties can be arranged in within-group order. The exchange leaves an optimal extension. Induction proves minimality. When units beyond the current prefix are eligible only later, buying them early could not cover the shortage.
4. The feasibility condition is monotone in \(\alpha\). Binary search on \([0,1]\) after checking 1 gives an additive \(2^{-35}\) optimization tolerance in exact arithmetic in the current experiment. With \(K\) pieces overall the two heap scans take \(O((K+m)\log(2+K))\) time each. Search multiplies this by \(O(\log(1/\epsilon))\). The code checks the obtained mean and prefix constraints in floating point.

[Implementation](../experiments/rank_budget.py) and [tests](../tests/test_rank_budget.py). The independent test uses one convex combination of knots per group and solves a separate linear program for every prefix, then an LP for the joint optimum. It does not reuse either heap.

## A sharp lower ratio from the oracle curve alone

Let \(R_0=0\) and \(H=\sum_{j:R_j>0}(R_j-R_{j-1})/R_j\). For a nonzero curve the optimum is at least \(1/H\), hence at least \(1/(1+\log(R_m/R_{\rm first\ positive}))\). Mix a prefix-optimal step vector for each \(j\) with weight \((R_j-R_{j-1})/(H R_j)\). The feasible set is convex. At each prefix, earlier or equal optimizers together already deliver its required saving, by telescoping and monotonicity of the prefix sums. Later terms are nonnegative.

This bound is sharp over the more general family with a fixed external expense allowance and no free moves. Consider any strictly positive nondecreasing \(R_j\). Give group \(j\) capacity \(R_j\), with linear unit cost \(B/R_j\) for \(0<B\le R_1\), total budget \(B\). These slopes are feasible for absolute loss with a constant survival probability in each group. Each prefix oracle can spend everything on its last group. For chosen quantities \(x_j\), \(\sum_j x_j/R_j\le1\). Summation by parts and \(\sum_{i\le j} x_i\ge\alpha R_j\) imply \(1\ge\alpha H\). This example permits a positive budget with no free gains. It is not a sharpness assertion at the particular expense fraction used for the earthquake experiment.

## Misspecification and what can be tested

Let \(a_i=w_i q_i\) be the actual unnormalized high-label movement masses on a new population and \(v_i=w_i^{\rm train}q'_i\) for any hypothetical ordered rates scaled by any positive constant. Then for every competitor \(u\) in the **original** feasible set
\[
 \alpha V_a(u)-V_a(s)
 \le \sum_i\{\alpha(a_i-v_i)_+ + (v_i-a_i)_+\},
 \qquad V_a(s)=\sum_i a_i s_i .
\]
Expand around \(v\), use the ordered guarantee and bound each step by one. This bound can be minimized by a weighted order-constrained absolute-loss fit. It covers empirical rates incompatible with the assumed order and movements in previously empty groups, with \(v_i=0\) there. It cannot protect against an invalid mean-cost model. An even simpler audit uses the true held-out rates and movement masses to recompute the best objective in the original feasible set. The resulting ratio may be below the training guarantee. The oracle is a retrospective comparison only.

## Novelty check

The prefix representation follows from summation by parts. [Goel and Meyerson](https://web.stanford.edu/~ashishg/papers/simultaneous.pdf) already study simultaneous approximation for convex feasible sets with symmetric functions, using prefixes sorted by the solution itself. Here the risk ranking is external and fixed. [Nested convex resource allocation](https://epubs.siam.org/doi/10.1137/140965119) and the [combinatorial algorithms literature](https://optimization-online.org/2018/11/6902/) precede the second heap argument. The logarithmic comparison resembles [CR-Pursuit](https://arxiv.org/abs/1901.09161) in online inventory optimization. Here the problem is offline, and capacities of earlier groups can still be increased. Robust newsvendor work already uses [partial moments](https://optimization-online.org/wp-content/uploads/2013/06/3927.pdf).

The plausible contribution is the reduction of a high-label regression improvement problem to a comparison over *all calibrations of movement-weighted ranks*, with a sharp robust mean constraint, the oracle-curve bound and a solver independent of a calibrated tail probability. Generic priority for any of the individual optimization techniques would be implausible. This remains a candidate pending broader search and evidence of usefulness over calibrated and simple ranked controls.
