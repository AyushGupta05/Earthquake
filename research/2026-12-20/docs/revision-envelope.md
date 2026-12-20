# Robust improvement when the event label can change

[Decision plan](protocol-41.md) · [C++ search](../experiments/revision_core.cpp) · [Python interface](../experiments/revision_core.py) · [Learning](../experiments/revision_policy.py) · [Tests](../tests/test_revision_core.py)

## Why a simple error bar is insufficient

Near a cutoff, changing a magnitude has three effects. The absolute errors of every station observing that earthquake change together, the earthquake may enter or leave the high group, and the denominator of its conditional MAE changes. Reweighting events by coverage changes both numerator and denominator again. The new rule works against all these effects on a specified labelled calibration panel. It cannot guarantee improvement on unseen data.

Let \(e\) index earthquakes. Let \(I_e\) be their panel rows with design weights \(w_i>0\), \(n_e\) their full station-record counts, \(y_e\) the catalogue label, \(z_e\in[l_e,h_e]=[y_e-\delta,y_e+\delta]\) a possible revision shared across all their stations, and \(m_e=\sum_{i\in I_e}w_i\). Use the [coverage family](exposure-policy.md) \(f(n)>0\) with \(f(n)\) nonincreasing and \(n f(n)\) nondecreasing. The endpoints correspond to counting every row and downweighting rows inversely by the event's size. On the stratified panel, design weights correct for sampling.

Write \(r_i\) for the baseline, \(a_i\) for the new decision and \(D_e(z)=\sum_{i\in I_e} w_i(|a_i-z|-|r_i-z|)\). Define the worst excess
\[
 R(c)=\sup_{z,f}
 \frac{\sum_{e:z_e\ge c} f(n_e)D_e(z_e)}
      {\sum_{e:z_e\ge c} f(n_e)m_e}
\]
over positive denominators. The three gains are \(-R(-\infty)\), \(-R(T)\) and \(-\sup_{c\le T}R(c)\). Given a fixed revision and coverage profile, every nonnegative nondecreasing weight of magnitude, constant above T, is a sum of nonnegative increments at the finitely many realized magnitudes and T. Thus its conditional excess is a convex combination of the corresponding conditional excesses, with mixture weights proportional to each increment times the selected mass. The third requirement is precisely robustness to **all** such emphases, including changes in which labels count. The first two gains give extra importance to the two operational endpoints.

## A finite exact separation result

**Claim.** With arbitrary finite row predictions and weights as above and at least one possible high event, the third excess is the largest value among the unconditional excess, the weak cutoff T and the **right limits** at distinct lower revision endpoints strictly below T. A single shared revised label per event and one extremal coverage profile supply an affine supporting bound on each gain. At a right limit use the limiting action of the adversary.

**Reason.** At a cutoff c, events with \(l_e\ge c\) must enter, those with \(l_e<c\le h_e\) can enter and those with \(h_e<c\) cannot. While the compulsory set is fixed, increasing c only removes options. For an entering event the best numerator contribution is
\[
 M_e(c)=\max_{z\in[\max(c,l_e),h_e]}D_e(z).
\]
Its range shrinks. The only points at which the set of available omissions can expand are just above a lower endpoint. At such a point the compulsory set has \(l_e>c\), eligibility requires \(h_e>c\), and evaluating an entering event at z=c means taking a limit from above. There are finitely many subsets and coverage vertices. Taking the limit commutes with maximizing over them. This proves the cutoff claim, including equalities at T. A scan at the lower endpoints themselves could retain the very events the adversary wants to remove.

A maximizer of \(D_e\) lies at one of the two allowed endpoints or at an interior reference \(r_i\). Only a reference can induce a negative jump in slope. The implementation walks all prediction and reference knots from right to left, storing affine pieces and suffix maxima. For an example with several stations, giving each its own adversarial label would generally overstate the excess.

For a trial excess \(\gamma\), include every optional event with \(M_e(c)-\gamma m_e>0\). Coverage weights are positive, so these choices are independent of the particular profile. Accumulate the adjusted contributions \(b_j\) by increasing distinct coverage sizes \(s_1<\dots<s_J\). Relative to unit weight at the first size, the largest net residual is obtained backwards by
\[
 V_J=b_J,\qquad
 V_j=b_j+\max\{V_{j+1},(s_j/s_{j+1}) V_{j+1}\}.
\]
Indeed the feasible ratio of adjacent weights ranges independently from \(s_j/s_{j+1}\) to 1. Backtracking yields the full profile. When there is compulsory mass, update \(\gamma\) to the selected numerator divided by the selected denominator until the residual vanishes. After the first feasible value every strictly improving iteration attains a higher ratio among a finite set of vertices and entry patterns. A nonpositive residual at an attainable value at a previous cutoff rules out an improvement. With **no** compulsory mass, the largest optional single-event ratio is exact because every nonempty mixture is bounded by its largest constituent. With no possible high event the training policy returns the reference.

Sort events by magnitude. Because the revision radius is common, optional events form a contiguous block. The scan adds compulsory masses as the cutoff descends, avoiding cancellation on rare tails. If there are N rows, E events, K distinct cutoffs, J coverage sizes and \(O_k\) optional entries at cutoff k, a bound is \(O(N\log N+\sum_k[(O_k+1)\log(N+1)+I_k(J+O_k)])\) for \(I_k\) fractional iterations, plus linear time to recover three witnesses. Memory is \(O(N+E+J)\). The worst case can be quadratic even with a bounded iteration count. Numeric tolerances and caps are explicit in the code.

## Fitting a new rule

The new prediction is a deterministic convex combination of forecasts derived from the [P23 costs](price-projection.md) and the unmodified pooled median. Each coordinate of the action bank is clipped first if a protected mode is used. At mixture \(p\), the adverse witness supplies normalized row weights \(\lambda_i\) and labels \(z_{e(i)}\). For the movement matrix \(X\), \(a=r+Xp\). Holding this adversary fixed gives the supergradient
\[
 -\sum_i \lambda_i\,\operatorname{sign}(a_i-z_{e(i)})X_{i,:}.
\]
Zero is a valid choice at a tie. Negatives of suprema of convex excesses are concave. The minimum gain over all adversaries is bounded above everywhere by the support from a single witness at p. The same calculation applies at a limiting adversary since the row functions converge for every fixed action. Multiplying these supports by the positive arithmetic-mean weights in the [three-gain solver](../experiments/profile_stops.py) gives cuts bounding the geometric mean for every feasible mixture. At each round a game over these cuts gives an upper bound. The best feasible mixture supplies the lower bound. The difference describes numerical optimization on the panel. It is not sampling uncertainty.

## Limits and priority

Interval-response minimax regression has a long history, including [ISIPTA 2011](https://isipta11.sipta.org/proceedings/papers/s015.pdf). The conditional selection step is closely related to [distributionally robust local conditional estimation](https://papers.neurips.cc/paper_files/paper/2020/file/adf854f418fc96fb01ad92a2ed2fc35c-Paper.pdf). See also [regular extension](https://www.sciencedirect.com/science/article/pii/S0888613X15001310), [isotonic density ratios](https://arxiv.org/abs/2407.06867) and [fractional programming](https://doi.org/10.1287/mnsc.13.7.492). The possible contribution is the joint reduction for revised, grouped outcomes with moving severity membership and bounded changes of exposure. The special interval geometry and exact shared-label witness are important. A claim to have invented conditional robust risk, fractional iteration, or an adversarial calibration procedure would be too broad.

Two independent reductions check this result. At zero radius on a census it must match the full [severity profile](../experiments/severity.py). Under fixed equal row weights the two endpoint excesses must match the earlier [revision audit](revisions.md). The test suite also explicitly enumerates optional subsets, knots, side limits and all profile vertices on small inputs and verifies upper support inequalities away from the current policy. Neither proof nor testing suggests a real catalogue revision will be within a particular radius.
