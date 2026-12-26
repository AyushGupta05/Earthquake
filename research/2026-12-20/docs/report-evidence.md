# Can improvements survive every reporting policy in a new cohort?

[Design](protocol-75.md) · [Cluster test](../experiments/report_evidence.py) · [Experiments](../experiments/report_audit.py) · [Checks](../tests/test_report_evidence.py) · [Monotone stopping rules](reporting-time.md)

The five original catalogues have already been used to choose how to predict. They cannot validate this procedure prospectively. This note distinguishes a proof for a specified experiment, simulations where we know how the data were generated, and descriptive calculations on historical scores. The proof concerns a fixed design. It cannot establish safety in a different population.

## A paired test for a family of policies

Imagine issuing frozen forecasts r and q from the same station at the same three deadlines. Fix the inputs, all scores, forecast functions, outcome-independent weights, response-independent sampling plan and grouping **before revealing any evaluation outcomes**. Conditional on this information, clusters of outcomes are independent. The members of a cluster can be arbitrarily dependent and clusters need not have identical laws. Use earthquake sequences as the proposed unit. Conditioning is a substantive assumption. For example, earthquake magnitude can determine membership in a sequence or whether a recording exists in a curated catalogue. Conditional independence after selection requires justification.

A policy \(\pi\) chooses a deadline for both forecasters. Fix the class by [P70](reporting-time.md) or any class inducing finitely many distinct time vectors on these inputs. Define the paired loss at record i and time j as
\[
 d_{ij}=w_i I_i\big(|q_{ij}-Y_i|-|r_{ij}-Y_i|\big),\qquad
 D_g(\pi)=\sum_{i\in g} d_{i,\pi(i)}.
\]
Here \(I_i\) is 1 or the indicator of a large **outcome**. Use all units when choosing any test setting. A favorable sign for the high-outcome numerator implies the same sign for the ratio of expected totals when the expected denominator is positive. It does not concern the expectation of a random ratio.

The null is that **at least one** policy has \(\sum_g E[D_g(\pi)]\ge0\). The desired alternative is strict improvement for every policy. Fix upper bounds \(U_g\ge0\) on \(D_g\) simultaneous over permissible outcomes and policies. A nonnegative stake \(\lambda\) and positive intercepts \(a_g\) must satisfy
\[
 \sum_g a_g=G,\qquad a_g>\lambda U_g.
\]
For a policy violating strict improvement, independence and the arithmetic-geometric mean inequality give
\[
 E\prod_g(a_g-\lambda D_g)=\prod_g(a_g-\lambda E D_g)
 \le\left(1-\lambda \sum_g E D_g/G\right)^G\le1.
\]
The factors need not individually have expectations below one. Nonnegative random quantities with expectation at most one under a null are called e-values. A fixed arithmetic mixture over stakes also works. The infimum over all policies of that mixture is bounded by its value at **one population witness** under the null. Therefore its expectation is at most one too. By Markov's inequality a value of at least \(1/\alpha\) rejects at level \(\alpha\).

The same reasoning applies to requiring all and high performance, each catalogue, and additional predeclared comparators simultaneously. Use the **minimum**, so one failure blocks the whole claim. This is an intersection-union test. There is no union cost for requiring all comparisons, but selecting a favorite comparison or predictor afterwards is a different problem. No part of the result says that the losses at the worst empirical policy are an unbiased estimate.

## Computable bounds

An upward move has largest high-outcome loss increase at T, a downward move at a sufficiently high label. The overall bound is the absolute displacement. For a high-outcome test use zero or the positive part of the corresponding worst increase, whichever is larger, since the outcome may be below T. For each cluster sum the rowwise highest bounds across deadlines. This is conservative when station records share a single label. Retain clusters where no large earthquake was observed.

For each stake, use unit intercepts if possible. Otherwise maximize the product at zero paired loss with the additional safety margin \(a_g\ge\lambda U_g/(1-1/32)\). Concavity of log gives \(a_g=\max(c,\lambda U_g/(1-1/32))\). Adjust c until the intercepts sum to G. The average cap allows five larger stakes in addition to five based on the largest cap. If all harm bounds are zero, expected equality for a policy forces almost sure equality. One strict saving for **each** policy disproves that null up to a probability-zero event. The code uses a small numerical tolerance for this case.

The test involves products over whole clusters. The monotone stopping sweep accepts additive costs. Compute
\[
 L_g=\sum_{i\in g}\min_j d_{ij},\qquad H_g=\sum_{i\in g}\max_j d_{ij}.
\]
The log factor \(f_g(D)=\log(a_g-\lambda D)\) is concave. On \([L_g,H_g]\) its secant is the largest affine minorant that agrees at both endpoints. Set \(b_g=(f_g(L_g)-f_g(H_g))/(H_g-L_g)\), taking the derivative limit in constant intervals. For every policy,
\[
 \sum_g f_g(D_g)\ge
 \sum_g f_g(L_g)-
 \sum_i b_{g(i)}(d_{i,\pi(i)}-\min_jd_{ij}).
\]
Maximize the last sum using [the exact sweep](reporting-time.md). This gives a valid lower bound for each stake, even though L and H were computed from realized labels. It is a deterministic inequality for the observed product. No stake or intercept was selected using labels. Minimizing separately per stake and averaging the corresponding products can only reduce the evidence. For the other direction evaluate the **entire mixture** at each returned policy and the constant times, then take the least value. The two numbers bracket the ideal statistic. Steps chosen on rows with varying paired losses can be extended to inactive rows by the same monotone boundary. Omitting inactive rows from the sweep leaves the optimum unchanged.

## Selecting the strength of the adjustment

For an independently frozen direction \(q-r\), take any \(t\in(0,1]\) and replace each loss difference by
\[
 w_i I_i \frac{|r_{ij}+t(q_{ij}-r_{ij})-Y_i|-|r_{ij}-Y_i|}{t}.
\]
This is a nondecreasing function of t by convexity. Use the same harm caps at 1, stakes and intercepts for all t. Exact evidence is then nonincreasing in t, even after minimizing over the users. So is expected improvement in the normalized scale. On a fixed design with an independently frozen predictor, if **any** step violates the desired strict signs, there is a smallest such step or a boundary at zero. Extend to zero by the right derivative. Boundedness gives continuity of expectations from the right. Take the earliest bad boundary over all objectives. The evidence for any later accepted bad step is bounded by exact evidence at that boundary, including when the computed lower bounds themselves are nonmonotone. The boundary is fixed by the conditional law, independent of the revealed outcomes. Thus the probability of selecting even one false improvement is at most \(\alpha\). This allows choosing the largest certified interpolation or retaining r when none pass. It does not authorize tuning the direction or the stopping scores with those outcomes.

## Cross-fitting sensitivity

Suppose fold f can condition on a training set and all fixed inputs, and within that held-out fold the above independence holds. Use a common deterministic stake across folds and unit intercepts. Let \(Z_f\) be the largest sum of **conditional expectations** over that fold's policies. The worst policy for the conditional law is known mathematically after conditioning, whether or not the analyst can identify it. If \(W_f\) lower-bounds the least product in the fold, then
\[
 E[W_f\exp(\lambda Z_f)]\le1.
\]
Indeed apply the earlier argument at a conditional maximizer using \(1-x\le e^{-x}\). Hölder's inequality, without independence between fitted folds, gives for K folds
\[
 E\left[(\prod_f W_f)^{1/K}\exp\{\lambda\sum_f Z_f/K\}\right]\le1.
\]
Thus the probability that the geometric mean reaches \(1/\alpha\) **and** \(\sum_f Z_f\ge0\) is at most \(\alpha\). Average the geometric means over the same predetermined stakes with the exponential factors retained in the proof. The comparison permits different adverse policies in different folds, so can be more conservative than a common one. It concerns conditional performance of the fitted rules with these designs. It does not estimate the generalization risk of refitting on all the data. A random bad boundary determined by overlapping training sets invalidates the preceding continuous step argument here. For several **random** targets or directions in this sensitivity, use a simultaneous correction unless there is a separate joint argument.

The cross-fit demonstration uses slopes from the five prescribed fractions divided by 12 times the largest sequence size, with the design fixed throughout. Forecast movements are assumed bounded by 12. The implementation checks this condition. If the checked maximum or the partition is selected from outcomes the ex ante bound requires further justification.

## Prior work and scope

[Safe Testing](https://economics.princeton.edu/wp-content/uploads/2021/08/Safe-Testing-Grunwald.pdf) and [betting for bounded means](https://arxiv.org/abs/2010.09686) supply general statistical machinery. [Henzi and Ziegel](https://arxiv.org/abs/2103.08402) use e-values for probabilistic forecast comparisons. [Choe and Ramdas](https://arxiv.org/abs/2110.00115) use sequential inference for differences of forecast scores. [Learn then Test](https://arxiv.org/abs/2110.01052), [Fast yet Safe](https://arxiv.org/abs/2405.20915), [active risk control](https://papers.nips.cc/paper_files/paper/2024/file/6eb05d8bc6bd7bb6868c64b5802125bd-Paper-Conference.pdf) and [anytime-valid conformal risk control](https://arxiv.org/abs/2602.04364) address related calibration and early-exit questions. [Universal inference](https://pmc.ncbi.nlm.nih.gov/articles/PMC7382245/) already uses split and cross-fit ideas. Our work does not claim the e-value principle, a generic test of bounded means, intersection-union logic, early-exit calibration or cross-fitting as contributions.

What warrants closer comparison is the reduction from a **worst-user clustered product** to simultaneous lower and upper calculations using additive monotone reporting sweeps, and its combination with the continuous paired step. A user stopping within a waveform and an analyst stopping an experiment early are different decisions. The above test fixes the number of evaluation clusters. It does not allow optional sample-size stopping.

## Simulation

In [500 null simulations](../results/evidence/simulation/cases.csv), 80 independent clusters each contained one to ten rows, all sharing the same random sign. The nominal threshold was 20, corresponding to 5%. Treating rows as independent produced 42 false claims of simultaneous improvement across reporting rules. The cluster version produced none. It detected the weaker alternative 25 times, the strong one 500 times and the rare one zero times. A designed adverse policy erased a strong fixed-time claim. These checks illustrate the severe loss of power with few contributing clusters. They are not a proof of unconditional validity in the earthquake study.
## Earthquake evidence

The [calculation](protocol-75.md) did **not** certify improvement in both endpoints for all reporting policies in any of the five historical datasets. The threshold on the log scale was \(\log 20\approx2.996\). Even the counterfactual single-design analysis in which we ignore the shared training data had an upper bound below 0.94 on the high-label log evidence in each of the five 15-network runs. The maximum *lower* bound on overall log evidence there was 3.739, for GEOFON. These are logs of evidence measures, not estimates of effect sizes or p-values.

For the disjoint GEOFON pilot, the single-design lower bound reached 7.056 overall, while the high-label upper bound was 0.608. The more conservative cross-fit diagnostics were also inconclusive. This matters even when the point differences at every deadline favor the change. The data are rich in station records but thin in independent large earthquakes. All the assumptions above and the additional effects of method selection still apply.

Inspect [historical](../results/evidence/prefix), [three-network](../results/evidence/three-prefix) and [pilot](../results/evidence/pilot) results separately. A missing upper bound in a cross-fit row means the diagnostic only computed a lower bound.
