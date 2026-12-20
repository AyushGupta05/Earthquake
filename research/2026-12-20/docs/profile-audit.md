# Certifying an improvement with one set of event labels

[Plan](profile-audit-plan.md) · [Sampler](../experiments/profile_audit.py) · [Simulation](../experiments/profile_sim.py) · [Checks](../tests/test_profile_audit.py)

Suppose two prediction rules have been frozen. An evaluator has all predictions for a defined cohort but has to buy some of the labels. Multiple records can share one label. We want the same audit to support a claim for several ways of valuing each event. This is an **evaluation** question, separate from forecasting. In particular it does not make future errors safe in deployment.

## What an event label is worth

Write \(d_i\ge0\) for a proposed change from \(r_i\), and \(D_e=\sum_{i\in e}d_i\) for its total on event \(e\). Ignore zero masses. At shrinkage \(s>0\), let

\[
 Z_e(s)=\frac{\sum_{i\in e}(|r_i+sd_i-y_i|-|r_i-y_i|)}{sD_e}.
\]

The triangle inequality bounds this quantity in \([-1,1]\). It is nondecreasing in \(s\) by convexity. An event with label above the threshold and any strictly positive protected movement is a witness to *strict* improvement on high labels under every positive weight. No other high observation can be harmed.

For each [admissible exposure profile](exposure-policy.md) define the normalized target
\[
 \pi_e(w)=w(n_e)D_e/\sum_f w(n_f)D_f.
\]
The sign of \(\sum_e\pi_e Z_e(s)\) is the sign of the overall change for that profile. Record counts \(n_e\), including unmoved records, are known before buying labels. The outcome of any query must not be used in the proposal. The sampling experiment works conditionally on the full finite population, so neither independent earthquakes nor a model of their label law are needed.

## A sharp bound on the best common sampling distribution

Let \(n_1<\dots<n_J\) be the distinct counts and \(m_j=\sum_{e:n_e=n_j}D_e\) the mass of each count. Consider the draw probability \(q_e\) minimizing \(\max_{w,e}\pi_e(w)/q_e\). Define

\[
 B_i=\sum_j m_j\min\{1,n_i/n_j\},\quad L_i=m_i/B_i,\qquad K=\sum_i L_i .
\]

For a fixed \(i\), the smallest permitted \(w(n_j)/w(n_i)\) is exactly the minimum in this formula. One capped profile attains these minima simultaneously. Thus the largest possible probability of count \(n_i\) is \(L_i\). The optimal mass on that size class is \(L_i/K\), distributed proportionally to \(D_e\) within it, and the optimal worst ratio is \(K\). Necessity follows by summing \(q_e\ge\sup_w\pi_e(w)/K\). This is an application of multi-objective importance sampling.

**Exact worst value on this grid.** For arbitrary positive movement masses,
\[
 K\le 1+\sum_{i<J}\frac{\sqrt{n_{i+1}/n_i}-1}{\sqrt{n_{i+1}/n_i}+1}
 \le 1+\tfrac14\log(n_J/n_1).
\]
The first bound is attained. To prove it, interpolate \(B(x)=\sum_j m_j\min(1,x/n_j)\) and put \(p=xB'(x)/B(x)\). At \(n_i\) this elasticity jumps down by \(m_i/B_i\). It starts at one and ends at zero. The sum of all drops is therefore one plus the sum of all increases between knots. If the count increases by a factor \(u\), the affine segment sends \(p\) to \(up/(1-p+up)\). The largest possible increase occurs at \(p=1/(1+\sqrt{u})\), with value \(\tanh(\log u/4)\). Interpolating \(B_i=\sqrt{n_i}\) linearly, with a line from the origin before the first knot and a constant extension after the last, attains every gap maximum. The corresponding masses are \(n_i\) times the positive drop in slope. The second bound follows from \(\tanh x\le x\) for \(x\ge0\).

This calculation has an independent explanation. With \(p_i\propto m_i/\sqrt{n_i}\) and \(A_{ij}=\exp(-|\log n_i-\log n_j|/2)\), \(K=\sum_i p_i/(Ap)_i\). This is the diversity of order zero for a similarity matrix. Its maximum on this line is the known magnitude of a finite subset of the real line. See [Leinster and Meckes](https://arxiv.org/abs/1512.06314) and [Leinster](https://arxiv.org/abs/1012.5857). The same name has an unrelated meaning in seismology. Here no earthquake magnitude appears in the bound.
## One time-uniform test for the whole family

At a batch boundary let \(C\) be the set of known labels, \(U\) the unknown positive-mass events. Use any strictly positive proposal \(q\) on \(U\), frozen throughout this batch, with a known bound
\[
 k\ \ge\ \sup_{w,e\in U}\pi_e(w\mid U)/q_e.
\]
Use the formula above on the remaining masses for the smallest such \(k\) when the sampling rule is optimal. For each of the controls take its actual worst ratio. For the row-only audit the family has just one member.

Fix a profile \(w\) for the following argument. Its full-population \(\pi\) is unchanged by querying. At a draw of event \(I\) in the batch, with stake \(0<\lambda<1\), add this to log wealth:
\[
 H_\lambda(w)=k^{-1}\left[
 \sum_{e\in C}\pi_e\log(1-\lambda Z_e)
       +\frac{\pi_I}{q_I}\log(1-\lambda Z_I)\right].
\]
The coefficients are nonnegative and sum to at most \(\pi(C)/k+\pi(U)\le1\). Fill any remainder with log one. By the weighted arithmetic–geometric mean inequality, the exponential multiplier is bounded above by
\[
 1-\frac{\lambda}{k}\left[\sum_{e\in C}\pi_e Z_e+\frac{\pi_I}{q_I}Z_I\right].
\]
Conditioning on the past, the bracket has mean \(\sum_e\pi_e Z_e\). If the full-cohort change for this profile is nonnegative, wealth is a nonnegative supermartingale starting at one. Repeated event IDs within a batch remain valid independent draws by design. Query each distinct label once. Between batches, remove the queried identifiers from \(U\) and recompute the proposal. Known events now enter every update through the first term. This proof also allows withdrawals after each draw.

The cumulative log wealth for a stake has the form of a ratio of two linear functions of \(w\). Apply the [backward recurrence](exposure-policy.md) to verify a lower bound on its minimum. Average the exponentials of those bounds over the six fixed stakes. If even one profile is adverse, this process is pointwise bounded above by the ordinary mixture for that fixed profile. Ville's inequality bounds the probability of ever crossing \(1/\delta\) by \(\delta\). We do not need a union bound over profiles, or to assume that a pointwise minimum of supermartingales is the same as the wealth for any one profile. The statistic can be conservative because the minimizing profiles for different stakes can differ.

There is also a deterministic route. Give every unqueried event normalized loss +1, check the largest possible signed total and certify if it is strictly negative. With a full census the sign is known. Both checks are monotone in the proposed step because each \(Z_e(s)\) is nondecreasing. If any step on the grid is unsafe, take the first one and a fixed adverse profile for that step. An unsafe certification at any time for any larger step entails a certification at that first step. The same \(\delta\) therefore applies across all five steps, on one common sample path. Requiring a witnessed event with a positive high-label saving avoids claiming strict improvement on a population without an improved rare case.

## Scope and comparisons

The event cohort is fixed before sampling. Testing each cell at \(0.05/15\) controls any false certification among the 15 historical cells for a single specified design and rule. The study also shows \(0.05\) separately for each cell. These statements do not allow choosing the best design, method, or simulation run after seeing results. A zero correction is an abstention. The simulated trial starts with real recorded estimates and masks the query responses. Independent random-number draws do not produce independent new earthquakes. The audit cannot give a new-data guarantee, and a benefit for the whole cohort may be concentrated among the inspected cases.

[Multi-objective weighted sampling](https://arxiv.org/abs/1509.07445) already uses the maximum sampling probabilities and identifies the role of a key's own cap. [Composable sketches](https://proceedings.mlr.press/v119/cohen20a.html) distinguish a worst importance ratio from actual estimation performance. The optimal sampling criterion does not imply that the proposed sampler uses the fewest labels in every instance. [Risk-limiting audits](https://proceedings.mlr.press/v216/shekhar23a.html), [sequential forecast comparisons](https://arxiv.org/abs/2103.08402), [betting on bounded means](https://arxiv.org/abs/2010.09686), and [auditing fairness by betting](https://papers.nips.cc/paper_files/paper/2023/file/1338c277525011f20166cf740952bb47-Paper-Conference.pdf) are close antecedents. The candidate contribution is the simultaneous reduction from count profiles, protected severity gains and selectable correction size to a common active test with a sharp sampling bound and an efficiently computable worst wealth. The sampling optimum, the metric-space formula, and the general principle of betting are known separately.
