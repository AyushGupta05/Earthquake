# How much of a magnitude prediction survives coarsening?

[P202 question](protocol-202.md) · [Finite solver](../experiments/coarse.py) · [Independent checks](../experiments/coarse_checks.py) · [Dependence](conditional-cuts.md)

A station network may distinguish M4 from M6 much better than it distinguishes M5.2 from M5.3. Suppose we trust its probabilities of broad magnitude intervals. A weighted median identifies an interval. What number should we write **inside** it? Using the midpoint, assuming a uniform distribution and trusting the network's entire conditional distribution are different choices.

We propose retaining a reference forecast through a sorting operation. The order comes from coarse probabilities. The values come from the reference. In a finite problem this gives an exact solution against a whole family of unknown label distributions and an opposing label distribution that certifies optimality. No calibration target, signal or group is required at prediction time beyond the designated input and the learned mapping. The theorem assumes known probabilities. Whether estimated probabilities work is a separate empirical question.

## Example

Two equally likely signals each have a reference. The table entries under the classes are **joint** masses.

| Signal | Low [0, 1] | High [1, 2] | Reference |
|---|---:|---:|---:|
| 1 | .4 | .1 | 2 |
| 2 | .1 | .4 | 0 |

Within each class let the true value have any distribution shared by the signals. Sorting the clipped low references assigns 0.75 to the first signal and 1 to the second. Sorting the high references gives 1 and 1.25. Choose **0.75 and 1.25**. At the lowest label the original loss is .8 and the new loss is .425. At the highest label the same numbers apply. The two-class theorem below proves that .375 in each unnormalized class loss is simultaneously achievable and optimal. The corresponding reduction in conditional MAE is .75 for each class.

## Objective

Let $I_j=[a_j,a_{j+1}]$ be adjacent intervals in increasing order. Use two copies of a common endpoint for computing suprema. This also handles a half-open interval by continuity. Signal i has nonnegative joint masses $p_{ij}$ with positive sum. Given i the reference A has a known, possibly randomized distribution within the full prediction range. Write $A_i$ for that random variable. The replacement is one number $x_i$. For each class j the signals may be partitioned into blocks $B$. The partition can depend on j. For a block, allow any distribution of the true value in its interval, shared across its signals and independent of reference randomization. Its worst case is a single value.

$$
G_j(x)=\sum_B\min_{y\in I_j}\sum_{i\in B}p_{ij}\big(E|A_i-y|-|x_i-y|\big).
$$

Gains are unconditional contributions. Divide by class mass to obtain conditional gains when that mass is positive. Find the exact support value $\max_x\sum_j \lambda_j G_j(x)$ for any positive prices $\lambda_j$. Keeping the weights known is essential. At the optimum individual $G_j$ can be negative. The attainable lower bounds form a convex downward set because the $G_j$ are concave. Support values describe this set, including limits as prices tend to zero.

## The sort and the certificate

Set $b_{ij}=\lambda_j p_{ij}$. Compute a weighted median class separately for each signal. For $b_{ij}>0$ define its local quantile

$$
t_{ij}=\frac{\tfrac12\sum_k b_{ik}-\sum_{k<j}b_{ik}}{b_{ij}} .
$$

A value between zero and one means that the median is inside the class. Larger than one means the class is below the median. Use consecutive cumulative sums to handle zero weights and exact boundary ties, choosing the first weighted median.

1. Within each class and block, clip all reference draws to $I_j$ and pool them with masses $b_{ij}$. Sort the draws by value.
2. Sort the signals by $t_{ij}$. Allocate the pooled mass in this order, using exactly $b_{ij}$ per signal. Split atoms as needed. Combine equal ranks before allocating and give the group its mean. Call the assigned means $m_{ij}$.
3. For an interior median use $m_{ij}$. Use the shared boundary for a median at the end of a class. All other interval projections are fixed by this single number. The algorithm uses two sorts and a scan per block. With N explicit weighted atoms and signal incidences, the total cost is $O(N\log N)$.

**Why this is exact.** Write $\Pi_j$ for projection onto $I_j$. Absolute loss splits as a sum of absolute losses between projections. For any j, classes strictly below its interval always see the left endpoint, and higher classes see the right. Relax the projections of the actions to independent variables $z_i\in I_j$. On one block drop the j subscripts and write $A_i'=\Pi_j A_i$, $b_i=b_{ij}$ and $d_i=\sum_{k<j} b_{ik}-\sum_{k>j} b_{ik}$. Its objective is

$$
\sum_i d_i(E A_i'-z_i)+
 \min_y\sum_i b_i\big(E|A_i'-y|-|z_i-y|\big).
$$

The first term includes contributions from other classes regardless of how their blocks are defined. Rows with $b_i=0$ have just the linear term and can be assigned by the median convention. On positive rows $t_i=(1-d_i/b_i)/2$.

For the ordered rank groups take cutpoints between consecutive assigned quantile blocks, adding the two interval ends. A shared atom can be the cutpoint. The lower bound from using the block means on the absolute part is zero by Jensen. **Equality holds at every cutpoint** because no allocated block straddles it. Replace means with the left endpoint for $t_i\le0$ and the right for $t_i\ge1$. This can cost at most the absolute movement times $b_i$. Equality in that bound holds at all cuts between the groups moved to the left and those moved to the right, including the intervening cuts inside the unaltered part.

Put probability on consecutive cuts equal to successive differences of the ordered clipped ranks, padded with zero and one. This adversary is supported only on the just-described equality cuts. Under it the minimizer of $d_i z_i + b_i E|z_i-Y|$ is a $t_i$ quantile, with the endpoint convention outside [0, 1]. The allocated mean lies between the two cuts bracketing its block. The opposing distribution therefore attains the lower bound and no action can do better against it. The relaxed projections agree with a single weighted median class in each row. This proves the original optimum. Ties permit other optima.

## Two classes admit a stronger statement

Let the two classes meet at T and assume both masses positive on every signal. Sort by the high-to-low likelihood ratio $p_{iH}/p_{iL}$. Apply the allocation step to the clipped low and high references, with their respective weights and blocks. Call the two means $l_i\le T\le h_i$. Neither sorting nor allocation now depends on the class prices. For $l_i\le x_i\le h_i$ the two guarantees are **exactly linear** in x,

$$
G_L=\sum_i p_{iL}(E A_i-x_i),\qquad
G_H=\sum_i p_{iH}(x_i-E A_i).
$$

For the low class the loss at the clipped means is bounded by Jensen. Moving each mean up can cost at most its movement. At the lowest possible true value both inequalities are tight. For the high class the largest possible value gives the opposite equality. For every positive pair of prices the sort theorem picks one of these corners or an intermediate tied value. To check this, the local ranks are increasing functions of the likelihood ratio in **both** intervals before clipping. Combining ranks after clipping cannot affect any interior block. Thus the downward closure of the image of this box is the entire set of achievable two-class guarantees. This argument covers zero prices by continuity.

To maximize high gain subject to a low-gain floor, start at l and raise coordinates in order of decreasing ratio, resolving the last fraction by interpolation. For the largest equal guaranteed gain stop when the two expressions meet, or at the better boundary if they do not. The baseline mean is always feasible for zero gain by Jensen, though its representation in the box can be different. Normalization and the relative importance of the classes must be set before using this rule.

## What goes wrong with dependence?

The [two-signal example](../results/coarse_checks/dependence.csv) uses two intervals, joint masses (.3, .1) and (.2, .4), and references .9 and .2. Equal prices produce .43333 and 1. The claimed worst-class contributions under the model are −.02 and +.27333. Let the low labels instead equal their own reference and the high labels be one. The low contribution becomes −.30. Overall the guarantee of +.25333 becomes a loss of .02667. The probabilities are exactly right in this construction. It is the within-class sharing assumption that breaks. [An extension to conditional CDF constraints](conditional-cuts.md) addresses this issue.

## Checks and prior work

The [support comparisons](../results/coarse_checks/support.csv) cover 200 problems with two to six intervals, ties, zero weights, lotteries and different groupings. A linear program on the original absolute errors, the direct guarantees, the opposing law and the proposed optimizer agreed within $7\cdot10^{-16}$ on this run. In [32 positive two-class cases](../results/coarse_checks/box.csv) the largest absolute discrepancy in the maximin and box checks was below $2\cdot10^{-16}$. P203 was specified locally. We ran seven unit tests, ran this grid once as a development check and repeated it after fingerprinting the code. This is numerical verification, with no claim of an independent holdout.

* The basic decision is a [weighted median](https://arxiv.org/abs/0912.0902). [Manski](https://arxiv.org/abs/2204.11318) distinguishes identification from estimation. [Hssaine and Sinclair](https://arxiv.org/abs/2412.01763) study a different decision with censored information and a regret objective.
* Sorting by a likelihood ratio and moving probability mass across an ordered decision rule have deep precedents. In particular [Manski and Tetenov, Proposition 7](https://link.springer.com/article/10.1007/s42973-023-00145-2) construct an improving monotone rearrangement for weakly monotone payoffs under likelihood-ratio restrictions. Our absolute loss has a turning point. Our question concerns the exact frontier against a specific reference and permits changing the order across intervals.
* [Taylor and Meng](https://arxiv.org/abs/2305.16735) combine forecast distributions in different coordinates. [Cucuzzella, Izbicki and Lee](https://arxiv.org/abs/2603.11229) estimate conditional corrections of tail probabilities. Here the allocation preserves constrained reference information under a set of possible outcomes. It does not assert that a histogram has been calibrated.

The proposed contribution is the supported solution, the least favorable distributions and the two-class frontier as a whole. The priority assessment is provisional.
