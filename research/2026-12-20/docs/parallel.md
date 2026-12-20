# How fast can the ordered repair run?

[Cost theorem](finite-order.md) · [First protocol](protocol-64.md) · [Exact depth](protocol-65.md) · [Schedules](../experiments/gate_schedule.py) · [Optimum](../experiments/optimal_depth.py) · [Tests](../tests/test_optimal_depth.py)

**Result.** In a specific class of local pair updates, a universally valid repair of a list of \(d\) numbers uses at least \(\binom d2\) comparisons. The minimum number of parallel layers is \(d-1\) at powers of two and \(d\) everywhere else. The same construction achieves both minima. These are logical layers. They do not measure hardware speed.

## Scope and why it matters

At positions \(i<j\) leave a nondecreasing pair untouched. If it crosses, set both entries to **one common number between them**. A gate can always choose either endpoint. All comparisons are planned in advance, with disjoint pairs in each layer. Universal means the output must be ordered for every input and every possible assignment of choices, including choices learned on a different sample. Each common value can depend on the data. Our cost argument uses more specific choices made under a single design distribution. Order is the part that transfers without assumptions.

This lower bound does not concern arbitrary sorting, projection, or policies whose gate choices are correlated by design. A standard compare-and-exchange gate can move **two distinct values**. It falls outside this model. We never need to insert artificial values at unobserved positions on the price path.

## Necessary and sufficient order at minimum size

Every pair must occur. If \((i,j)\) is missing, set \(x_i=1,x_j=0\) and choose to keep these coordinates at every comparison involving them. They never meet, hence their order is wrong at the end. The argument allows repeated comparisons of other pairs.

For a schedule containing each pair exactly once, write \(t_{ij}\) for the layer. It succeeds exactly when
\[
 t_{ik}<\max(t_{ij},t_{jk}) \quad \text{for every }i<j<k .
\]
Equivalently every prefix of the list of relations is transitive. The strict comparison is automatic from disjointness if we have the weak comparison. With a common large time for all backwards arcs and zero on the diagonal these are the directed strong triangle inequalities. The connection between transitive threshold relations and quasi-ultrametrics is classical in [hierarchical quasi-clustering](https://www.seas.upenn.edu/~aribeiro/preprints/2014_carlsson_etal.pdf).

* Necessity follows by isolating three binary values. Preserve them against all outside comparisons. If the long edge is last and the short edges are encountered left to right, the possible updates \(100\to110\to100\to101\) violate the middle-to-right order. Going right to left use \(110\to100\to110\to010\) to violate the left-to-middle order.
* For sufficiency, process the layer in any order. An inversion repair at \((i,j)\) can only lower i and raise j. A preceding \(k<i\) already constrained below i must already be constrained below j by the triple inequality. Thus k remains below their new common value. A following \(k>j\) previously constrained above j is treated symmetrically. Every earlier order persists by induction. Introduced orders in the current layer are disjoint.

The criterion does not require the long edge to be the middle comparison. That stronger property will provide one useful construction. All 6 orders at width 3 and all 720 orders at width 4 were checked directly against all binary inputs and endpoint choices. The counts of universally valid orders were 4 and 176. The code also returns an explicit failing input for a bad schedule.

## Lower bound with arbitrary repeated comparisons

A coordinate needs at least \(d-1\) interactions. In exactly \(d-1\) layers each layer is a perfect matching and all pairs are used exactly once. Odd \(d>1\) is already excluded. Read these matchings **backwards** as deletions from a total order. Each deleted edge must be a cover of the remaining order before deletion. A two-step path that obstructs a deletion cannot itself be broken in the same layer because each incident endpoint is busy. Transitivity of every prefix requires this condition.

Initially the current order consists of consecutive blocks of size one. At any stage with equal-sized antichain blocks of size b, with every relation from an earlier block to a later one present, a perfect deletion must connect adjacent blocks. The first block needs all of the second block. Repeat left to right. Hence the number of blocks must be even, pairing them as 1–2, 3–4 and so on. For the following \(b-1\) rounds the same pairings are forced. Indeed after \(0<r<b\) deletions within each designated pair, its remaining bipartite graph is regular of degree \(b-r>0\). The connections between consecutive designated pairs are complete. No edge skipping a block can be a cover, since a two-step path through an intervening block remains. In the case of just one intervening block, one link is complete and the other still has positive degree at every endpoint. For longer spans choose the intervening block so that at least one link is complete. The first block again has to use all vertices of the second, and so on. Once b layers have passed, each pair has merged into a new antichain of size \(2b\). This doubling must continue to one block. Thus \(d\) is a power of two.

An independent search removes every perfect matching of the available covers recursively. From widths 1 to 12, the numbers of possible schedules at depth \(d-1\) are 1, 1, 0, 2, 0, 0, 0, 2304, 0, 0, 0, 0. Disjoint gates in the same layer are unordered.

## Attainment

At a power of two, first compare every pair across equal halves in \(d/2\) cyclic matchings, then recurse on both halves in parallel. When a triple spans both halves the outer pair is earlier than one inner comparison. Recursion covers the other triples. This uses \(d-1\) layers. At general widths a balanced split alone takes
\[
 d-1+\lceil\log_2 d\rceil-\operatorname{popcount}(d-1)
\]
layers by the recurrence \(D(d)=\lceil d/2\rceil + D(\lceil d/2\rceil)\), \(D(1)=0\). For example, writing \(m=d-1\) gives a sum of \(\lfloor m/2^j\rfloor+1\) over positive j up to the bit length of m.

For every other d, write the **column identifiers** left to right. Swap alternating odd and even adjacent pairs for d rounds. Record the two identifiers encountered in each swap as the two indices of a repair. **Do not swap any forecast values** in the actual repair. This uses the familiar [odd-even swap network](https://arxiv.org/abs/1711.04789) used for [all-pairs interactions](https://arxiv.org/pdf/1904.09314#page=7). A token moves in one direction until it reaches an end, waits one round there, and continues in the opposite direction. If it starts at an end pointing outwards the wait comes first. In d rounds each token reaches its reflected position. There are exactly \(\binom d2\) swaps, so every pair crosses once. Restrict to any triple of identifiers. The first meeting has to be one of its initially adjacent pairs. Before the two initially outside tokens can reverse, the remaining pair cannot also have met, since that would require passing the outside token now in the middle. Thus the long edge occurs second, satisfying our criterion. This attains d, completing the proof.

The proposed contribution is the characterization and optimal-depth application to this class of common-value repair gates. Both the swap construction and the strong triangle condition have prior uses. I found no basis for claiming either primitive as new. For two independent portions split at the label threshold, run the same layers on each in parallel. Price protection still requires the cost-minimizing bits from [the cost theorem](finite-order.md).
## Measured consequences

Across the five historical datasets, five folds and three deadlines, lists have 9–44 positions, averaging 25.93. Of the held-out record and deadline pairs, 10,771,351 had at least one adjacent decrease before repair. None did afterwards. The same price risks on the **design** law never increased beyond \(10^{-8}\) in any of the 75 fits. For the held-out test use a \(10^{-9}\) numerical tolerance and the fixed training priors. A fit counts only if every supported endpoint is protected on its own interval.

| Pair order | Mean layers | Fits keeping every price on test | Worst test excess | Mean change with one selected action | High-label change |
|---|---:|---:|---:|---:|---:|
| Decreasing gap | 57.00 | 11/75 | 0.01249 | −2.672% | −27.957% |
| Recursive split | 27.41 | 9/75 | 0.03164 | −2.669% | −27.952% |
| Decreasing exclusive-or | 38.68 | 7/75 | 0.01249 | −2.668% | −27.954% |
| Optimal depth | 25.89 | 11/75 | 0.03164 | −2.670% | −27.953% |

The changes on the right compare the P36 doubled-mean choice with the free mixture median and average the 15 cell percentages equally. Every order passed that point comparison 15/15. The mean risks look similar, but the optimal schedule changed 4,745,424 individual record-deadline predictions by more than \(10^{-8}\) relative to the original order. On independently trained GEOFON, average layers fell from 95.67 to 41.73 and the all-price test count went from 7/15 to 4/15. All three scalar comparisons still passed. The exact depth result can help deploy a menu. It cannot explain the performance of the compact scalar rule, which bypasses the menu entirely.

Example files for one catalogue are [original schedules](../results/schedule_cwa_design.csv), [optimal schedule](../results/depth_cwa_design.csv), [external-to-fit price losses](../results/depth_cwa_test.csv) and [scalar outcomes](../results/ledger_cwa_depth.csv).
