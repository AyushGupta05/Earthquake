# One mixture chosen before the tail weight is known

[Protocol](protocol-224.md) · [Solver](../experiments/path_aggregate.py) · [Independent LP](../experiments/aggregate_checks.py) · [Simulation](../experiments/aggregate_population.py)

In the [last experiment](path-population.md), validating an upper bound sometimes selected a useful rule. Can we validate what we actually care about for **all prices**? Here we give a proposed oracle inequality, a matching lower rate for proper aggregation, an optimization algorithm and a negative result on the additional benefit of blending.

## What is aggregated?

A common table of forecast inputs provides the reference, class probabilities, physical maps and rank bands of the [two-class game](universal-rank.md). A candidate produces ordered atoms, one in each class for each window of its class's CDF band, with the fixed window weights. We have M candidates trained independently of the validation sample. They may have used the same training set. Let $a\in\Delta_M$ be a vector of nonnegative coefficients summing to one, **the same for every new signal and price**. Average physical atom locations at corresponding positions. This preserves order.

For normalized prices $(1-t,t)$ with $1/2\le t<1$, define $x_{a,t}$ as the lower median of the resulting distribution. The quantile index depends on the cumulative weights alone, even if two adjacent atoms coincide. Thus
$$
x_{a,t}(X)=\sum_j a_j x_{j,t}(X).
$$
For each j this function is nondecreasing in t at every X. Common weights and the same tie convention are important. Averaging arbitrary distributions as mixtures of their densities need not have this property.

The target is
$$
R(a)=\sup_{1/2\le t<1}
[V(t)-(1-t)G_0(x_{a,t})-t G_1(x_{a,t})].
$$
Here $G_c$ is the worst gain over the allowed **common** rank law and $V(t)$ is the best population value over all policies. The loss is convex in a. Replacing the design distribution by its empirical law on n fresh inputs gives $\widehat R$. These inputs require the forecast maps and masses but no true labels.

## An oracle bound with no price grid

Assume the whole physical interval is in $[0,1]$ and the two signal masses are bounded by one. Clip an exterior reference to the total interval. This adds a common term to comparator and candidate gains and does not change R. Let $\hat a$ have empirical optimization error at most $\epsilon$. Conditional on the initial training data, the proposed bound is
$$
E R(\hat a)\le\inf_{a\in\Delta_M} R(a)+C\sqrt{\frac{\log(2M)}{n}}+\epsilon .
$$
It permits an arbitrary number of ranks, signals and possible price choices. If the candidates include the [path learner](path-learning.md), averaging over the initial training data adds its own transfer bound as one way to control the infimum. The comparison is to the best **fixed mixture** for the whole price path. Choosing a different mixture at every t is more flexible.

### Proof

First control the empirical optimum $V(t)$. With a projected reference $a_c$ in each class, let $S_c(v,t)$ be the prefix in the [simultaneous upper bound](path-learning.md) at window probability coordinate v. That bound is tight when the exact zero-discrepancy rule is used. Cancellation of the action terms gives the value formula
$$
 V(t)=\sum_c\lambda_c\int_0^1 \left[
 2h_{c,W(v)}(S_c(v,t))+
 E b_c\{|A-a_c|-(1-2\,1_{S_c(v,t)})a_c\}
 \right]\,dv.
$$
The sets depend on the input and prices. They are prefixes of the same scalar odds score in the empirical and population problems. The uniform prefix-and-rank bound for h and bounded nested means for the affine terms imply $E\sup_t|\widehat V(t)-V(t)|=O(n^{-1/2})$.

It remains to bound the error of the candidate gains uniformly over t and the simplex. In one class, before taking the minimum, a pure-rank error is the empirical error of
$$
b(X)\left(|A(X)-Q_X(k)|-\left|\sum_j a_j x_{j,t}(X)-Q_X(k)\right|\right).
$$
By symmetrization and the [contraction inequality](https://www.jmlr.org/papers/v3/bartlett02a.html) for the absolute value it suffices to bound signed sums of $bA$, $bQ(k)$ and $b\sum_j a_jx_{j,t}$. The first is scalar. The second is an ordered list. The last supremum over a reduces to a maximum over M ordered lists for each set of signs.

Here is the elementary signed-sum bound used for each list. Conditional on the design, replace every monotone array of entries in $[0,1]$ by indicators of crossing independent uniform levels, using one level per row shared along its list. Jensen bounds the expected absolute supremum by that for the indicators. In their order of crossing, their signed sums are partial sums of independent signs. A maximal inequality gives expected maximum at most $2\sqrt n$. Changing a sign changes the maximum by at most two, so bounded differences and integration of a union bound over M lists give $O(\sqrt{n\log(2M)})$. The same bound holds for the original real arrays. The minimum over laws is Lipschitz in the supremum of the pure-rank errors. Division by n and addition of the value error give $E\sup_a|\widehat R(a)-R(a)|=O(\sqrt{\log(2M)/n})$. Comparing an empirical minimizer and any fixed mixture costs at most twice that deviation plus the stated tolerance.

### Why the dependence on M can matter

Take the lower label interval $[0,1]$, reference 0, unrestricted common rank and maps with both endpoints. Let the upper label be the labelled copy of 1, with class probabilities $3/4,1/4$. Give each signal M observable independent bits $B_j$. They can be encoded in strictly separated interior knots $Q(j)=(j+B_j/4)/(M+1)$ for $j=1,\ldots,M$ between the two endpoints. Candidate j places its low atom at $B_j$ and its upper atom at 1. All candidates obey the required ordering.

On the low side, rank zero realizes the worst gain for every action. Until the high price reaches $t=3/4$ the optimum is zero and the mixture issues $\sum a_jB_j$. Above this price both issue one. The largest regret is at the equal price and equals $\frac14\sum a_j E B_j$. In experiment i all bits have mean $1/2$ except i with mean $1/2-h$. The oracle puts all weight on i. Excess regret is $h(1-a_i)/4$.

For $M\ge4$ set $h=\min(1,\sqrt{\log M/n})/8$ and let i be uniform. Relative to all fair bits the n-sample KL divergence is at most $4nh^2\le(\log M)/16$. [Fano's inequality](https://arxiv.org/abs/1901.00555) gives error at least $1-1/16-\log 2/\log M\ge7/16$ in identifying the index. Taking the largest fitted coefficient as that estimate, on error $a_i\le1/2$. This proves an expected excess of at least a constant times $\min(1,\sqrt{\log M/n})$ for some i. For M = 2 or 3 use two possible biased coordinates and $h=1/(16\sqrt n)$. Both product laws are within $\sqrt{2n}h$ in total variation of the fair law by Pinsker. Their testing error stays bounded away from zero. M = 1 has no selection cost.

The lower result is for learners required to output a convex combination from the supplied library. An unrestricted procedure could simply use the known optimum in this example.

## A finite computation with an independent lower bound

On validation inputs the candidate indices change at the same finite list of prices. Within a price interval, both candidate and optimal reports are constant and the regret is affine in normalized t. The [sweep](../experiments/path_validation.py) checks both sides of every change, including zero-length changes and the high-only limit. For the worst side of the worst interval, recover the worst pure rank in each window at the current mixture. Keeping these ranks fixed and taking a supporting slope of each absolute error gives a global affine lower bound at every other mixture. It is tight at the current one.

Start with zero and the supporting planes at every vertex. Minimize their maximum over the simplex by a small linear program. Add the new active plane until the largest remaining objective gap is below $10^{-8}$. This is a [cutting-plane method](https://doi.org/10.1137/0108053). There are only finitely many possible intervals, ranks and sign choices, so exact arithmetic needs only finitely many violated cuts. In floating point we separately normalize the nonnegative dual weights over the retained planes and report the smallest column of their weighted average as a feasible lower bound. Any convex combination of these planes lower-bounds the objective and takes its minimum at a vertex. The upper bound comes from evaluating an actual feasible mixture. The [implementation](../experiments/path_aggregate.py) also optimizes the earlier discrepancy bound by combining an active prefix, adverse rank and absolute-error sign in each window.

In [90 direct LP checks](../results/path_aggregate/direct.csv), a separate formulation creates original absolute-error variables for every observation, rank and relevant price. It recomputes each unrestricted robust comparator with a separate primal optimization. The largest discrepancy in optimal objective was below $2.3\times10^{-16}$, and the largest checked violation of supporting planes or the discrepancy bound was below $5.1\times10^{-16}$.

## What happens outside the validation sample?

The [960 repeated draws](../results/path_aggregate/samples.csv) use the identical seven candidates and two-thirds / one-third split of [P223](path-population.md). The new code recomputes and checks all 6,720 candidate population regrets and their 6,720 held-out discrepancy scores. The population oracle column fits the mixture with the true population, for diagnosis only. It has access to the seven short-training rules. The full empirical rule learns from all the observations and can outperform this restricted oracle.

| Population | N | Full empirical | Choose one by regret | Blend by regret | Blend by bound | Population oracle |
|---|---:|---:|---:|---:|---:|---:|
| Growing | 12 | .040035 | .020211 | .027131 | .038185 | .003618 |
| Growing | 48 | .029805 | .001718 | .001798 | .010950 | .001604 |
| Growing | 192 | .018173 | .000433 | .000433 | .001657 | .000433 |
| Growing | 768 | .014424 | .000108 | .000108 | .000147 | .000108 |
| Growing | 3,072 | .012279 | .000027 | .000027 | .000043 | .000027 |
| Fixed | 12 | .045330 | .029959 | .028706 | .027540 | .018509 |
| Fixed | 48 | .020960 | .020961 | .020441 | .018991 | .013207 |
| Fixed | 192 | .011133 | .013500 | .013321 | .012162 | .007880 |
| Fixed | 768 | .004724 | .006068 | .006167 | .005313 | .003575 |
| Fixed | 3,072 | .002553 | .002545 | .002749 | .002725 | .001955 |

All columns measure population worst regret, lower is better. Growing rows average 64 repetitions. Fixed rows average four equally weighted populations with 32 repetitions each. Of 960 validation fits, 369 used more than one coefficient above $10^{-8}$ for the regret objective. The largest reported optimization gap among all 2,880 convex fits was $8.82\times10^{-9}$ or smaller. No fit retained more than 25 planes. The [full summary](../results/path_aggregate/summary.csv) includes average coefficients and numerical errors.

Across the draws, blending reduced held-out worst regret from .007440 to .006555 relative to picking one by regret. Population regret instead moved from .011238 to .011484. Blending won 163 and lost 205 direct comparisons using a $10^{-9}$ tolerance. On the growing example most of the advantage over the full empirical fit comes from the **projected reference**. Selection can be useful. The extra optimization of coefficients has yet to justify itself on new inputs.

## Related work and reproduction

Quantile aggregation, [CRPS learning](https://arxiv.org/abs/2102.00968) and [aggregation of function-valued forecasts](https://arxiv.org/abs/1912.07048) are established. See also [noncrossing quantile aggregation](https://arxiv.org/abs/2103.00083). The proposed result concerns normalized **maximum priced regret in a common-rank ambiguity model**. Shared atom positions by index make the weighted decision linear in the blend for all prices. The statistical upper and lower tools and optimization machinery are classical.

~~~sh
python -m experiments.path_population
python -m experiments.aggregate_checks
python -m experiments.aggregate_population
~~~

Use the previous population results if already present. To repeat the split run, use offsets 0 through 3 with `--stride 4` on the last command and finish with `--stride 4 --combine`. Calibration and earthquake applications would require evidence beyond this experiment.
