# Did shuffling really break the large-earthquake pairs?

**In two catalogues the quarter-budget control could not change a single high pair in either tree stage.** This matters even if the forecasts are different. Effects on the high test rows can come from learning on smaller earthquakes. A result in those two catalogues cannot establish that the correspondence of rare training views mattered.

This is a [diagnostic](wave-overlap-plan.md) prompted by the [training inventory](../results/wave/pairing.csv) before inspecting the new forecast errors. It does not change the [decision rules](wave-controls.md), introduce another model or select a different permutation. The results count eligible training sets across five refits, with repeats across folds. Neither a pair nor a triple is an independent earthquake. The same assignments are used at 1, 3 and 5 s, so the counts are not multiplied by three.

## How much of the comparison is real?

For each block of the first tree stage, count pairs of distinct stations recording the same earthquake. Look separately at those for which both labels are high. After the shuffle, a pair survives if its two rows are still together, even in a new group. The ceiling is an upper bound on how many could be broken while preserving the specified magnitude bands and group sizes. It can be optimistic because it ignores some constraints.

| Full E, first stage | All pairs broken | High pairs | High pairs broken | Ceiling | High pair weight moved as % of all pair weight |
|---|---:|---:|---:|---:|---:|
| Northern Chile | 99.16% | 20 | 0.0% | 10.0% | 0.000% |
| GEOFON | 94.08% | 11,313 | 70.2% | 76.7% | 1.950% |
| INSTANCE | 99.16% | 529 | 24.6% | 29.7% | 0.073% |
| STEAD | 96.57% | 55 | 14.5% | 27.3% | 0.028% |
| Taiwan CWA | 98.83% | 64,930 | 93.3% | 97.3% | 4.890% |

At full E, the neural contrast uses all fitting sequences together. It breaks 0.0%, 89.6%, 64.5%, 41.8% and 97.6% of high pairs in the same order. The tree distance stage needs a focal station and two peers. All seven eligible high triples in Chile must stay intact. GEOFON, INSTANCE, STEAD and CWA break 81.5%, 20.6%, 25.9% and 98.7% of their high triples respectively.

| First-stage high pairs | Quarter budget | Broken | Ceiling | Same recording counts spread over more sequences | Broken |
|---|---:|---:|---:|---:|---:|
| Northern Chile | 5 | 0.0% | 0.0% | 0 | undefined |
| GEOFON | 2,938 | 36.8% | 41.3% | 456 | 73.7% |
| INSTANCE | 214 | 15.9% | 19.2% | 107 | 20.6% |
| STEAD | 19 | 0.0% | 0.0% | 0 | undefined |
| Taiwan CWA | 18,980 | 81.4% | 87.1% | 11,025 | 83.5% |

At a quarter of rare sequences only **one** eligible high triple remains in Northern Chile and **11** in STEAD. Every one must survive the shuffle. The matched-record experiment has zero such triples in both. The number of available rare events changes both the learning problem and the strength of the control. A shrinking true-versus-shuffled difference alone cannot establish whether more recordings substitute for independent events.

## A checkable upper bound

Work within a fitting partition, a magnitude band and one size class. Let $m_i$ be the number of high rows from event $i$ in this stratum. Permutations keep the number of slots of that stratum in each group. The integer table $x_{ij}$ counting rows from event $i$ assigned to group $j$ therefore has both margins $m$. Write $N=\sum_i m_i$, sort $m$ in decreasing order, and let $S_a$ sum its first $a$ entries.

For any set of $a$ rows and $b$ columns containing the largest margins, the block they define contains at least $S_a+S_b-N$ records. The total of $\max(x_{ij}-k,0)$ over the whole table is consequently bounded below by

$$
D_k = \max_{a,b} [S_a+S_b-N-kab]_+ .
$$

Each cell of size $x$ keeps exactly $\binom{x}{d}$ subsets together at order $d$. By counting layers of the binomial coefficient,

$$
\sum_{ij}\binom{x_{ij}}d
=\sum_{k=d-1}^{\max m_i-1}\binom{k-1}{d-2}
\sum_{ij}(x_{ij}-k)_+
\ \ge\ \sum_{k=d-1}^{\max m_i-1}\binom{k-1}{d-2}D_k.
$$

For pairs the layer weights are one. For triples they are $k-1$. For each $a$, taking the columns with $m_j>ka$ maximizes the cut. Sum the lower bounds over strata, even if they count only same-band subsets. The total number of surviving subsets cannot be smaller. Subtract this sum from the total number of original high subsets to bound the number breakable. The bound need not be attainable jointly across layers, or when enforcing a distinct station in each slot.

For equal margins $m$ in $g$ groups the relaxed bound is sharp. Write $m=qg+r$. Put $q$ in each cell and add one on $r$ cyclic diagonals. The cuts using the whole table attain every nonzero layer bound. For a single group the bound forces all subsets to stay. [Exhaustive tests](../tests/test_wave_overlap.py) enumerate small assignments through seven records and compare balanced constructions for larger margins.

The counting uses familiar partition-comparison and flow ideas. Related work includes the [minimum adjusted Rand index](https://arxiv.org/abs/2002.03677) and [prescribed cluster sizes](https://arxiv.org/abs/2612.17939), the latter studying minimum disagreement. Our concern is how *much* disagreement a negative control can induce. We make no priority claim for the counting identity.

## The objective can also stay unchanged

Before any finite-sample fitting effects, define $G$ eligible groups and $n_g$ stations in group $g$. The equal-event mean of within-event variances equals

$$
\frac1G \sum_g \frac{1}{n_g^2}\sum_{i<j\in g}(r_i-r_j)^2.
$$

For each unordered pair of high rows, define its true weight $w$ by this formula and its shuffled weight $w'$ by the analogous formula, using zero if the pair is absent. The per-group number of high rows and total slots are fixed, so $\sum w=\sum w'$. The transferred mass $M=\sum w-\sum\min(w,w')$ is half the sum of the absolute weight changes. This accounts for surviving pairs moving to groups of a different size. The first table divides the sum of $M$ by total weight on all pairs, summing across fits.

For any fixed residuals in an interval of length $B$, changing high pair memberships can change the high-pair part of this objective by **at most** $B^2 M$. To see this, the positive and negative weight changes each sum in absolute value to $M$, and the squared differences lie in $[0,B^2]$. No particular value of $B$ is needed when $M=0$.

In the distance stage, an average over stations followed by an average over two other peers is an average over unordered triples followed by the three choices of focal station. Replace the weight by $1/(G\binom{n_g}3)$. For fixed residuals and fixed nonnegative distance predictions bounded by $L$, the absolute change in the contribution from high triples to the **linear term** of the two-output squared loss is at most $2LBM$. At most one target direction is positive and its size cannot exceed $B$. This statement covers the linear term only. An earlier change to the fitted nuisance, different weights on individual records and training on lower labels can all change the estimator.

[Code](../experiments/wave_overlap.py) · [All partitions aggregated by outer fold, stage and budget](../results/wave/overlap.csv). The bound on moved weight uses the smallest possible weight in each stratum for every forced surviving subset. These are exposure diagnostics. They do not bound a neural or boosted model's error on a new earthquake.
