# How many independent sequences could support the next claim?

[Fixed counts](../results/wave/fixed.csv) · [Calculation](../experiments/wave_feasibility.py) · [Exact checks](../tests/test_wave_feasibility.py) · [Current descriptive inference](wave-inference.md)

**1,757 high recordings from 11 sequences and 1,676 from 456 sequences are very different starting points.** Even a perfect repeat of these sample sizes on new data would leave little room for distribution-free confirmation of a small gain in the first case.

This is a planning exercise. It uses public counts only, assumes a fresh independent sample and fixes the method before evaluation. It assigns no p-values to the five historical archives, makes no new independence claim about them and changes none of the [development decisions](wave-controls.md). The calculation applies familiar bounded-mean testing results to the two error objectives.

## Make the unit and scale explicit

For the tail, take independent, identically distributed draws of **sequences containing at least one high recording**. Let $N$ be the number of high recordings in a draw and let $C$ and $B$ be the sums of candidate and baseline absolute errors on those recordings. For overall error use independent sequence draws from the full target population with all their records. A single evaluation stream can supply both sets if the ascertainment and stopping design justify the laws used for each test.

For a prespecified multiplier $u$, write $D=C-uB$. Assume finite expected error sums, $0<E[N]<\infty$ and a positive expected baseline sum for relative gains. Expected recording-weighted MAEs are ratios of expectations with common denominator $E[N]$. Strict improvement in these risks means $E[D]<0$ at $u=1$. Evidence beyond a 5% reduction would use $u=0.95$ on high outcomes. A strict population improvement implies population non-worsening. The observed sample sign is a separate check. Equality at the boundary can be hard to certify.

Assume the design **guarantees** $|D|\le U$ with $0<U<\infty$. For example, both errors might be bounded by a prespecified range and a reporting rule could cap the number of recordings per sequence. Such a rule defines its own population. A historical maximum does not justify a future cap. Give the test no distributional restrictions on $D/U$ beyond this bound. Auxiliary information and stronger justified assumptions may change the limits.

Call $g=-E[D]/U$ the normalized margin. It measures expected saving as a fraction of a maximum possible loss difference. At $u=1$, a relative MAE reduction of $r$ gives $g=r E[B]/U$. The distinction from percentage improvement matters whenever $E[B]$ differs from $U$. At exactly a 5% relative reduction the margin for testing beyond 5% is zero.

## Two useful extremes

Test the null $E[D]\ge0$ at level $\alpha=0.05$ for every law on $[-U,U]$. For one endpoint, one fixed comparison and power 80%, the table gives the first sample sizes where this is possible in a most favorable distribution or guaranteed even in the least favorable distribution at that margin. They need not use the same test.

| Normalized margin $g$ | Earliest possible | Sufficient and necessary for a uniform 80% guarantee |
|---:|---:|---:|
| 0.01 | 279 | 61,824 |
| 0.05 | 57 | 2,471 |
| 0.10 | 30 | 617 |

**Optimistic limit.** Given an alternative $P$ with normalized margin $g$, mix it with a point mass at $U$ in proportions $1/(1+g)$ and $g/(1+g)$. The resulting law is in the null. With $n$ independent draws it generates an entire sample from $P$ with probability $(1+g)^{-n}$ on the branch that never uses the added mass. Thus every valid test has power at most

$$
\min\{1,\alpha(1+g)^n\}.
$$

This ceiling is attainable at the constant alternative $D=-gU$. Reject with probability equal to the ceiling if every observation equals $-gU$, and otherwise never reject. Under the null the probability of that single value cannot exceed $1/(1+g)$. This is a simple contamination argument of the kind used in [nonparametric testing](https://doi.org/10.1111/j.1467-9469.2004.00407.x). Its role is to show what is mathematically possible in the most favorable case.

**Worst-case guarantee.** Independently turn observation $D$ into a one with probability $(1-D/U)/2$, zero otherwise. The resulting count is binomial, with success probability at most one half under the null and $(1+g)/2$ at the alternative mean. Use the exact upper-tail binomial test at one half, randomizing at its boundary to use precisely $\alpha$. For the subclass supported on the two endpoints $-U,+U$, this transformation simply recodes the observation. The likelihood ratio test for these two simple laws is most powerful, so no uniformly valid test can guarantee more. This is a direct instance of [Schlag's binomial transformation and least favorable laws](https://homepage.univie.ac.at/karl.schlag/research/statistics/MinimaxRisk.pdf). Randomization here defines a power benchmark.

| Sequence count copied from | High records | High sequences | Minimum $g$ for 80% to be possible | Power ceiling at $g=0.05$ | Best guaranteed power at $g=0.05$ |
|---|---:|---:|---:|---:|---:|
| Northern Chile | 103 | 8 | 0.4142 | 7.39% | 6.55% |
| GEOFON | 562 | 46 | 0.0621 | 47.17% | 9.57% |
| INSTANCE | 1,757 | 11 | 0.2867 | 8.55% | 6.86% |
| STEAD | 1,676 | 456 | 0.0061 | 100% | 28.20% |
| Taiwan CWA | 82,763 | 103 | 0.0273 | 100% | 12.72% |

The minimum $g$ is $16^{1/n}-1$ before rounding. A ceiling of 100% leaves attainability on a specific population unresolved. The wide gap makes credible distributional assumptions, masking, an explicit reporting population and independent replication more important than collecting another station trace from an already dominant sequence.

## From one endpoint to the proposed claim

* **Every required comparison.** With one prespecified candidate, require a valid one-sided test for every endpoint and comparator in every case to pass. The maximum component p-value tests this single conjunction. Under a false conjunction at least one component null holds. No independence across deadlines is needed. Proving all assertions jointly this way differs from giving each a simultaneous confidence interval. See [the earlier argument](inference.md) and [the project’s test for grouped outcomes](report-evidence.md).
* **At least ten material cases.** For each case take the maximum of the p-values needed to establish a strict gain beyond 5% against the specified references and strict overall improvement. Order the 15 resulting p-values. A valid test for at least ten true claims uses $\min(1,6p_{(10)})$. If the null holds, fix any six true nulls. Ten rejections force at least one of those six, so a union bound suffices even under dependence. This is a [partial conjunction test](https://www.math.tau.ac.il/~yekutiel/eBayes/BH%202008.pdf). It supplies no certificate for naming ten successful cases after inspection.
* **Do not multiply per-case power.** Success on all cases is at most as likely as success on the weakest required test. Marginal power of 80% gives no assurance of 80% joint power. Repeated selection, refitting after examining the prospective outcomes, insufficient grouping, or exchange of nearby events across panels can defeat the assumptions. The two calculations above describe one endpoint with a fixed sample size.

## How an arbitrary joint law can limit even a ten-case claim

Here is a more conservative design model. Allow any dependence between the **complete sample vectors** of the 15 cases, requiring only that the observations within case $i$ have an iid marginal law on its bounded interval. This permits more dependence than would independently collected catalogues. Use one endpoint per case. For specified positive margins $g_i$, sort $A_i=(1+g_i)^{n_i}$ increasingly.

The most favorable power of **any** level-$\alpha$ test for at least ten improvements in this broad class is at most $\min(1,\alpha A_{(6)})$. Start with a joint alternative $P$. In each of the six lowest-exposure cases apply the single-case contamination argument. The new null marginal on its sample vector dominates $qP_i$ as a measure, where $q=1/A_{(6)}$ and $P_i$ is the original sample-vector marginal. Leave the other nine marginals unchanged. Subtract $qP_i$ from each new marginal, divide by $1-q$ and couple those residual probabilities in any way. The mixture with weight $q$ on the entire original joint law and the balance on this residual coupling now has the specified iid marginals, at least six true nulls and mass at least $q$ times the alternative on every event. This proves the bound.

For sharpness fix ten cases with the largest specified exposures **before sampling**. For each form $L_i=\prod_j(1-D_{ij}/U_i)$. Reject with probability $\min(1,\alpha\min_i L_i)$ over this fixed set. At least one of these ten must be null under the partial null, in which case its product has expectation at most one by within-case independence. At the constant alternatives every product equals $A_i$. This procedure need not be attractive for other alternatives.

For a hypothetical new cohort with the sequence counts above repeated at three deadlines, the sixth smallest count is 11. At common normalized margin 0.05 the bound is **8.55%**. This is a mathematical stress case for tests valid over this entire joint class. The construction could violate extra constraints such as independence between catalogues or a shared physical data-generating model. It gives no estimated power for this study, and assigns no probability to whether a candidate is genuinely helpful.

Run `python -B -m experiments.wave_feasibility` from the research directory. It uses the pinned 25-row count table, exact rational powers for the optimistic limits, and survival functions with threshold randomization for the binomial limits. Tests check rational allocations at the five historical sizes and the two sides of all six 80% boundaries. These calculations provide an early reason to decline an underpowered follow-up, even before access to a prospective label file.
