# An empirical alternative to believing every conditional quantile

[Fixed test](protocol-13.md) · [support function](../experiments/order_audit.py) · [decision](../experiments/ordered_budget.py) · [separate calibration](../experiments/ordered_budget_audit.py) · [solver checks](../tests/test_order_audit.py)

The [rank-to-quantile rule](quantile-budget.md) requires an upper bound on mean error. At first sight the model behind that bound asks a great deal of a neural distribution. The marginal prices presuppose many correct lower-quantile inequalities, conditional on information available at the station. That family of assumptions is hard to verify. Fortunately, the deployed decision class is much smaller than all possible uses of a distribution.

P13 asks a narrower empirical question. **At this price budget, can any monotone table of score thresholds make mean error worse on the calibration set?** If the answer is no, a researcher may even choose a different ranking objective within the class and retain the same calibration-set guarantee. This compares decisions directly on paired errors. A positive worst cost is informative too. It identifies model budgets for which the usual quantile argument cannot be relied on uniformly on that sample. It does not imply a particular fitted table failed.

## Variables and exact measured cost

Use nonnegative row weights summing to one. Apply P11's full nonpositive-price movement \(f_i\) and let \(D_0\) be the resulting measured MAE change versus the baseline. Sort by score from high to low. For a positive-price piece \(k\) with start \(a_{ik}\), length \(d_{ik}\) and unit price \(c_k\), form two matrices
\[
 G_{ik}=w_i c_k d_{ik},\qquad
 H_{ik}=w_i \big(|a_{ik}+d_{ik}-y_i|-|a_{ik}-y_i|\big).
\]
Each start includes \(f_i\) and every cheaper positive-price step on that row. Sum entries in each column within tied scores. A binary table picks a prefix of rows for each column, with prefix lengths \(j_1\ge j_2\ge\dots\ge j_K\ge0\). This means higher-priority records and cheaper movements come first. The table has bill \(G\cdot U\) and measured change \(D_0+H\cdot U\).

For a fractional table \(u\) with the same monotonicity and entries in \([0,1]\), draw a single \(V\) uniformly from \((0,1)\) and set \(U_{ik}=\mathbf 1\{u_{ik}\ge V\}\). Each realization is a binary table and \(E U=u\). A deterministic fractional forecast is the mean of those forecasts. Jensen's inequality bounds its absolute loss above by their expected loss. Its bill is linear in \(u\). The bound therefore covers deterministic interpolation and is exact for the larger class of randomized tables with an expected bill limit. It may be conservative for deterministic decisions, particularly if a step crosses an observed label.

## Solving the worst-cost problem

For a fixed price budget \(B\) the worst paired cost under randomization is
\[
 D^*(B)=D_0+\min_{\lambda\ge0}\left(\lambda B+\max_{U\ \mathrm{binary}}
                        (H-\lambda G)\cdot U\right).
\]
This is the linear programming dual of a distribution over finitely many tables with one expectation constraint. Zero paid movement is feasible. The constraint refers to the average bill and does not have to hold separately for each randomized draw.

For the inner maximum let \(A_k(j)\) be the prefix sum of the column \(H_k-\lambda G_k\) through score \(j\). Use
\[
 L_{K+1}(j)=0,\qquad L_k(j)=A_k(j)+\max_{0\le i\le j}L_{k+1}(i).
\]
The answer is \(\max_j L_1(j)\). Successive cumulative maxima and traceback obtain a supporting table in \(O(nK)\) time after sorting. To find the efficient boundary, bracket the desired budget between the zero table and a table producing maximal excess. A slope through the two bounding points gives a new supporting table. At the target bill, the chord is a lower bound and that supporting line an upper bound. Recursively keep the interval containing the target. The same construction can bracket a cost cap and **invert** the two bounds. The supporting line gives a conservative feasible budget. The code returns a numerical interval and fails if unable to refine it. A zero budget or an unattainable violation needs no iteration.

[Tests](../tests/test_order_audit.py) enumerate small nested tables and solve independent linear programs on mixtures, for both forward and inverse problems. The numerical experiment uses an absolute–relative gap of \(2\cdot10^{-10}\max(1,\text{scale})\). Single numerically empty pieces have zero incremental cost.

## Choosing the actual correction

On the specified calibration rows only, if \(D_0<0\), take the largest bill whose worst measured excess is at most \(0.75D_0\), additionally capped by P11's nominal savings at zero positive spend. Apply the rank-to-quantile solver at that price budget. The lower bound on the feasible budget is used. P13 matches all three decision boundaries and cannot harm any high-label outcome. If \(D_0\ge0\), keep the reference. A method that never changes any large observation fails the strict goal. There is no rescue by reporting only changed records.

The diagnostic distinguishes three discrepancies. The future bill may differ from the calibration bill. The worst adverse table may have a different cost at the same bill. Finally, the deployed table can outperform that worst table by a wide margin. The files named **order_proofs** measure all three. For a fold that abstained the only authorized action is the unchanged prediction, which has zero cost. Columns ending in **worst** refer to the actual average bill on the corresponding held-out rows. **worst_fixed** holds the numerical calibration budget constant. Held-out costs are computed after decisions and never alter them. The analogous numeric benchmark columns use a linear range normalization. Error differences in the score files use the original units.

The original training-panel comparison is deliberately difficult to interpret. Its networks have seen the same labels. A separate analysis fits the budget using half the held-out sequences and tests on the other half, swapping once. It retains the same 24,000-row stratified panel and weights when a calibration half is large. The two sides are disjoint with respect to the underlying network's training sequences. This extra labelled-information test differs from the historical pipeline. Independent split results are unavailable on Italy because two of its evaluation folds each have a single sequence. The 28 numerical tasks already have a fully separate calibration partition.

## What would transfer to new data?

For any fixed slope \(\lambda\), the error of an upper affine majorant on a second finite population is bounded by the difference of its two support values, including \(D_0\). More precisely if
\[
 A_P(\lambda)=D_{0,P}+\max_U(H_P-\lambda G_P)\cdot U,
\]
every monotone table on population \(Q\) satisfies
\[
 D_Q(u)\le A_P(\lambda)+\lambda B_P+
 [A_Q(\lambda)-A_P(\lambda)]+\lambda [G_Q\cdot u-B_P].
\]
This requires each population to use the same type of score threshold and price-order restrictions. The maximizations allow any thresholds, including placements in gaps of the calibration support. The last term is measurable without labels, the previous term is not. The inequality illustrates why checking only price drift is insufficient. Claiming population protection would require an independent generalization argument or a reliable bound on support drift. The current procedure claims only empirical control on the supplied calibration rows.

## Priority and limitations

This uses established optimization. The geometry of fractional tables is an application of Stanley's [order polytope](https://math.mit.edu/~rstan/pubs/pubfiles/66.pdf). The optimization belongs to the literature on [capacity-constrained maximal closure](https://www.gerad.ca/en/papers/G-2013-60) and [precedence-constrained knapsack](https://arxiv.org/abs/2606.22018). There is relevant forecasting work on [threshold calibration](https://proceedings.neurips.cc/paper/2021/hash/0e65972dce68dad4d52d063967f0a705-Abstract.html) and [omniprediction under constraints](https://proceedings.mlr.press/v202/hu23b.html). The testable contribution concerns the connection between the attainable forecast tables, exact paired-error auditing, and a tail-protection objective with an unknown score calibration. The dynamic program and convex relaxation alone are established techniques.
