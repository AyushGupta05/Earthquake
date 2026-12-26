# What can be certified with a limited label budget?

This is an auxiliary statistical experiment. No audited labels here select the main P1, P2 or P3 predictions. The main historical comparison always scores **all** records.

## 1. Why a continuous range of changes can be tested

Fix an upward proposal \(a=r+d\) with \(d\ge0\), chosen before any audit sampling. Let \(0\le s\le1\) be the fraction applied. The absolute-error change divided by the step is

\[
Z_i(s)=\frac{|r_i+s d_i-y_i|-|r_i-y_i|}{s}
=d_i-2\min(d_i,(y_i-r_i)_+/s).
\]

At zero use the right limit, which equals \(d_i\) at a tie and \(-d_i\) when \(y_i>r_i\). It lies in \([-d_i,d_i]\) and is nondecreasing. Thus every positive step below a mean-neutral step is also mean-neutral or better. This monotonicity follows more generally from convexity of the loss along a segment. The unnormalized risk itself need not be monotone.

There is a useful probabilistic interpretation. Sample a row with probability proportional to \(d_i\), then sample an independent uniform \(V\) on \((0,1)\). At positive \(s\), mean nonincrease over the cohort is equivalent to
\[
\Pr\{(Y-r)/(dV)\le s\}\le 1/2
\]
with the division restricted to moving rows. The exact ratio above averages out \(V\). It is different from the weighted median of residuals divided by direction, which locates a *minimum* along a line. Here the goal is the last point with cost no higher than at the origin.

## 2. Auditing a fixed cohort

Group the rows into units \(g\), such as all records of an earthquake sequence. Put \(W_g=\sum_{i\in g}d_i\), \(Z_g=\sum_{i\in g}Z_i\). Sample positive-mass units independently **with replacement**, selecting each with probability \(W_g/\sum W_g\). Then \(B=Z_g/W_g\) is bounded in \([-1,1]\) and its expectation has exactly the sign of the cohort's record-weighted change. This sampling minimizes the worst-case second moment of a one-draw inverse-probability estimate over all fixed sampling probabilities, since \(\sum W_g^2/q_g\) is minimized at \(q_g\propto W_g\). This is a standard importance sampling argument. With uniform sampling over moving groups, use \(B=Z_g/\max W_g\).

For each fixed step, use a mixture of nonnegative products
\[
E_n(s)=\sum_j\omega_j\prod_{i=1}^n(1-\lambda_j B_i(s)),
\qquad 0<\lambda_j<1,
\]
with fixed nonnegative weights summing to one. Under the null of nonnegative expected change the conditional expected multiplier is at most one, so the probability of ever reaching \(1/\delta\) is at most \(\delta\) by the nonnegative supermartingale maximal inequality. The products are nonincreasing in \(s\). Use the largest tested step passing the threshold, falling back to the reference. If any unsafe step passes, the first null boundary also passes, using continuity from the right and the bounded limit at zero. This proves control on the whole interval, including sequential inspections, for **one fixed direction and law**. A finite sorted grid works by the same argument.

For a frozen finite cohort, the draws are independent conditional on that entire cohort even if the actual earthquakes are dependent. Repeated draws do not create additional independent earthquakes. A claim about future data would need independent sampling from the intended population with the required size bias, or a different argument. A random subset of historical folds cannot establish it. We simulate 128 repeated audits, one direction from P3, 51 equally spaced fractions, 16 through 1,024 queries and \(\delta=0.05/15\) per cell. The split covers the 15 cells for one specified design. It does not cover choosing a preferred design after looking. Finite Monte Carlo frequencies describe the hypothetical experiment.

**Failure mode.** The remaining unqueried units are selected against high movement. Their error can rise even when the full cohort is better. This occurs in the GEOFON simulation. It is incorrect to claim unqueried or future risk control from this calculation.

## 3. A different test for only the unqueried units

Consider independent Bernoulli indicators \(I_g\) with fixed \(0<p_g\le1\) on all positive-mass units. Query every label in the selected units. For positive steps define

\[
U(s)=\sum_g (1-I_g) Z_g(s),\quad
H(s)=\sum_g I_g\frac{1-p_g}{p_g}Z_g(s),\quad
A(s)=\mathbb E[U(s)]=\mathbb E[H(s)]=\sum_g(1-p_g)Z_g(s).
\]

The unobserved total \(U\), the observed estimator \(H\) and the deterministic center \(A\) are all nondecreasing. For any fixed \(s\) let \(b_U,b_H\) upper-bound \(U-A,A-H\), respectively, with failure probability at most \(\delta/2\) each. Use the same deterministic bounds for every fixed \(s\), calculated only from the movement totals and probabilities.

**Rule.** Choose the largest step at which \(H(s)<-b_U-b_H\), using the reference if none passes. Then the unqueried empirical mean cannot rise except on a sampling event of probability at most \(\delta\). For a continuous interval use a passing lower bracket.

**Proof on any preselected finite grid.** Let \(j\) be the last positive step at which \(A\le-b_U\), or zero if none. This index is fixed before sampling. If \(j>0\), \(U(j)\le0\) with probability at least \(1-\delta/2\). If a next step exists, \(H(j+1)>-b_U-b_H\) with probability at least \(1-\delta/2\). On the intersection, all larger steps fail and every positive accepted step has nonpositive unqueried total. If the first or last boundary is absent the corresponding condition is unnecessary. For the continuum, take the last crossing of the continuous \(A\) and use strict acceptance. If this is zero, the zero action remains safe. The denominator of the unqueried mean is random but positive whenever it exists, so its sign is unaffected. The argument uses no correction for the number of tested steps. A direction chosen after seeing the coins or selection labels would need separate justification.

**Bounds.** Each deviation is a sum of independent terms \((p_g-I_g)v_g\) with \(|v_g|\le b_g\), using \(b_g=W_g\) for \(U-A\) and \(b_g=(1-p_g)W_g/p_g\) for \(A-H\). For any \(t>0\) an upper bound is
\[
\frac{\log(2/\delta)+\sum_g\max_{v=\pm b_g}
\log\{(1-p_g)e^{tp_g v}+p_g e^{-t(1-p_g)v}\}}{t}.
\]
This follows by convexity of the moment generating function in \(v\), independence of the coins and Markov's inequality. Minimize numerically using only \(p_g,b_g\) and the desired error probability. The calculation is valid at every fixed \(t\). A deterministic range bound is also used. Groups selected with probability one make no contribution.

**Practical limitation.** Strongly unequal groups make these bounds expensive. For example, selecting a quarter of the moving sequences in expectation can expose most records, even all the rare examples. The rule can then abstain or have no unseen tail to score. The unguarded comparator uses exactly the same remaining subset. A missing tail score is left blank. The proposal may be conservative, and a zero step is never counted as a strict tail improvement.

[The with-replacement simulation](../experiments/active_audit.py) and [the remaining-cohort simulation](../experiments/unseen_audit.py) precompute scores for all units to speed up repeated audits. The choices only use the selected scores. [choose_step](../experiments/unseen.py) is the single-audit API that accepts only observed outcomes. These experiments address a label-audit problem, separate from deciding what to issue after a single P pick.

## Precedents

The statistical tools have direct precedents in [active comparison of predictive models](https://proceedings.neurips.cc/paper/2012/hash/92fb0c6d1758261f10d052e6e2c1123c-Abstract.html), [betting confidence sequences](https://arxiv.org/abs/2010.09686), [active anytime-valid risk control](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6eb05d8bc6bd7bb6868c64b5802125bd-Abstract-Conference.html), [Learn then Test](https://people.eecs.berkeley.edu/~angelopoulos/publications/downloads/ltt.pdf) and [Pareto Testing](https://arxiv.org/abs/2210.07913). The proposed detail worth a further priority search is the normalized convex excess with the two-boundary test for the random remainder, including nonuniform group sampling. Neither importance sampling nor test inversion is a new contribution.
