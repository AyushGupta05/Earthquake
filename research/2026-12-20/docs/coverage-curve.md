# A whole robust correction curve from one sweep through cluster sizes

[Plan](protocol-17.md) · [curve implementation](../experiments/coverage_curve.cpp) · [interface](../experiments/coverage_curve.py) · [forest](../experiments/coverage_forest.py) · [evaluation](../experiments/coverage_audit.py) · [independent comparisons](../tests/test_coverage_curve.py)

## Why cluster sizes matter here

Taiwan has 1,189,768 retained records across 10,302 events. The average number of contributing records is about 15 for events under M2 and 261 for events at least M5. An increase in a prediction can look useful on records sampled uniformly and harmful on earthquakes sampled uniformly. In GEOFON the association is different. The counts are properties of data collection and filtering, and cannot be read as a universal physical law.

The earlier [coverage gate](exposure-policy.md) scaled a precomputed action using a few cells. Here a tree partitions predictor space using a signed response. A new algorithm finds the entire paired loss curve in each leaf under a family of ways to count clusters. The deployment rule is a collection of ordinary trees. Only the training stage needs to know how many other records each event produced.

## One leaf

Let \(d_i\ge0\) be a proposed protected change, \(r_i\) the reference, \(y_i\) the observed label and \(v_i>0\) a design weight. Ignore records with \(d_i=0\) and keep all cluster counts \(n_i\) fixed at the original numbers. Let \(U_i=\operatorname{clip}((y_i-r_i)/d_i,0,1)\), and \(m_i=v_id_i/\sum v_id_i\). For \(0\le s\le1\), the gain in absolute loss from taking step \(s\), less a margin \(\delta\) per unit of movement, is
\[
 d_i\{2\min(U_i,s)-(1+\delta)s\}.
\]
The bracket has one or zero interior bends. The *entire proposed move*, including its size, is fixed before computing this statistic.

Take sorted distinct counts \(n_1<\cdots<n_D\) and write \(G_j(s)\) for the sum of the brackets weighted by \(m_i\) for count \(n_j\). Define \(w_1=1,\ n_j/n_{j+1}\le w_{j+1}/w_j\le1\). The worst signed surplus is
\[
 H_1(s)=\min_w\sum_j w_j G_j(s).
\]
Its sign determines feasibility for every such weight function, regardless of normalizing the weights. Its *value* depends on the chosen anchor and is not in general the worst normalized mean. The peak control maximizes this anchored surplus with zero margin. The primary step maximizes \(s\) subject to \(H_1(s)\ge0\). Because every changed forecast stays below the true tail threshold, that step also maximizes gain on **every possible set of high outcomes within this one-dimensional choice**. The primary calculation uses no binary high membership as a loss target. The proposed direction uses a model and the panel prevalence.

## The envelope has at most one extra bend per count boundary

Start with \(H_D=G_D\). With \(\rho_j=n_j/n_{j+1}\),
\[
 H_j=G_j+\min\{H_{j+1},\rho_jH_{j+1}\}.
\]
For any fixed step this follows by minimizing the suffix value per unit of its starting weight, then choosing the next weight ratio. Each \(H_j\) is concave and vanishes at zero, by induction using the pointwise minimum of concave functions. Its nonnegative set is a closed interval starting at zero. Thus each optimal ratio can be chosen to **switch at most once as the correction grows**, from \(\rho_j\) to 1. This is about each individual edge. The switches for different boundaries need not occur in order of cluster size.

The sign switch creates at most one extra bend. A leaf with \(N\) contributing observations has at most \(N+D-1\) interior bends, even though \(2^{D-1}\) extreme profiles are possible. The reasoning still works for fixed positive ratio bounds \(a_j\le b_j\) by taking the minimum of \(a_j H\) and \(b_j H\). An arbitrary, non-anchored loss curve need not have just one switch.

## Implementation and proof of the scan

Represent the current curve by
\[
 H(s)=A s-\sum_{x\in(0,1)}c_x(s-x)_+,\qquad c_x\ge0.
\]
The derivative decreases by \(c_x\) at \(x\). To add an observation, increment \(A\) by \(m_i(2\,1_{\{U_i>0\}}-1-\delta)\). For \(0<U_i<1\) add a jump of \(2m_i\) at \(U_i\).

Let \(z\) be the last nonnegative point. To take the lower of \(H,\rho H\), keep the curve unchanged if \(z=0\) and multiply the whole curve by \(\rho\) if \(z=1\). For \(0<z<1\), scale \(A\) and all jumps through \(z\) by \(\rho\). Insert a jump of size \(-(1-\rho)H'_+(z)\) at \(z\). The resulting left piece is \(\rho H\). The right derivative is restored to its original value and both pieces are zero at the junction. This formula covers a junction at an existing bend.

A binary search tree ordered by bend location stores subtree sums of \(c_x\) and \(c_x x\). Given the sums to the left of a node, we can compute its value and both slopes in constant time. A single descent locates the last nonnegative segment and its crossing. Another descent locates the earliest nonpositive derivative. Splitting at the crossing and lazily scaling one subtree updates the whole prefix, followed by one insertion. The accelerated implementation uses a treap with a reproducible pseudorandom priority stream. Under the usual random-priority model the total expected cost, including sorting records, is \(O((N+D)\log(N+D))\) and space is linear. This is an arithmetic-operation statement. A fixed seed does not give a worst-case bound for hostile data. The implementation uses floating-point arithmetic.

## What the forest guarantees

Each tree fits partitions on one set of sequences and sets actions on the disjoint complement. The empirical inequality applies on its own leaf estimation data, simultaneously for all the admissible profiles. A leaf that first observes count 5 can normalize its first weight to one because only the sign is used. Missing intermediate counts cause no restriction beyond the endpoint ratios, by log-linear interpolation. If several trees obey the same inequality on the **same distribution**, averaging their predictions preserves it by convexity of absolute loss. Here the estimating partitions differ, so this last premise cannot be assumed. At inference, averaging always preserves the deterministic high-label and threshold properties. It may still worsen measured or population MAE.

Training and inference are separated in [the forest](../experiments/coverage_forest.py). For GEOFON, Chile, Italy, STEAD and CWA the training panels come from the training folds of already fitted networks. Labels on those panels were visible to the networks. Disjoint splits inside a panel avoid using the same sequence to choose a split and set its leaf action. They do not create independent or out-of-sample network forecasts. The split design is a sensitivity control for fitting actions.

## Checks and related work

The tests enumerate every extreme weight on 160 small random designs at three margins, compare the full envelope at all reported bends, target residuals and a dense grid, and separately compare the last step to 55 bisections using the [support function](../experiments/exposure_policy.py). Ties, flat segments, signed derivatives, long paths and partition-level estimated inequalities are tested separately. This checks the algorithm in its stated model.

[Risk prediction with informative cluster size](https://link.springer.com/article/10.1186/s12874-021-01321-x) and [cluster support in generalized random forests](https://grf-labs.github.io/grf/REFERENCE) show why equal rows and equal groups are familiar alternatives. [Honest trees](https://doi.org/10.1073/pnas.1510489113), [quantile forests](https://jmlr.org/papers/v7/meinshausen06a.html) and [generalized random forests](https://doi.org/10.1214/18-AOS1709) have priority on partition-based estimation. The potential contribution here is the common paired-error envelope over a shape-restricted continuum of group weights, the one-switch argument and its use to set a maximal protected correction. Its practical value depends on gains over the two-endpoint control.
