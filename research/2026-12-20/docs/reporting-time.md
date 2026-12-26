# Can a user erase the improvement by choosing when to report?

[Audit plan](protocol-70.md) · [Training plan](protocol-71.md) · [Sweep](../experiments/stop_policy.cpp) · [Certificates](../experiments/stop_policy.py) · [Fitter](../experiments/time_game.py) · [Checks](../tests/test_time_game.py)

The question at each fixed deadline is still the main one. A different user might report as soon as a reading looks large or precise enough, or may wait for confirmation. Improvements at each fixed deadline need not survive this choice. For example, suppose two equally likely records have excess absolute errors
$(+1,-2,-2)$ and $(-2,+1,-2)$. Each column has a negative mean. If the first record has a higher first score, a threshold can stop it immediately and stop the other record at three seconds. The mean excess becomes +1.

We ask how much worse the method can do than a reference when **both are evaluated at the same time**, using just the reference's scores to decide that time. Choose one of five score definitions, fixed across the catalogue. They are the current magnitude estimate, its negative, probability of exceeding the catalogue threshold, negative width of the central 80% interval and the absolute distance of the high probability from one half. The probability and interval use the stored free-mixture histograms with uniform density in each bin. At 1 second the user can act on the first score. If still waiting at 3 seconds, the user may use both the first and second score. Larger scores can only make an earlier exit more likely. At 5 seconds the user must report. This is a large restricted class. It excludes, for instance, arbitrary station-specific rules and changing the reference's clock in response to a new model's estimate.

## What happened on the five historical catalogues

We used the stricter test-input replay, including the prefix crop before any local resampling. Each entry is a **difference in MAE** from the three-network free reference. Negative values favor the correction. Each maximum is taken independently across all five score families, thresholds and admissible two-score decision boundaries. The fixed columns are the largest of the three differences at 1, 3 and 5 seconds. The last two columns instead let an adversary see the errors and select a different deadline for every record.

| Catalogue and high threshold | High events / sequences | P58 fixed all | Adaptive all | P58 fixed high | Adaptive high | Hindsight all | Hindsight high |
|---|---:|---:|---:|---:|---:|---:|---:|
| [GEOFON M7](../results/stopping/prefix/geofon.csv) | 50 / 46 | −.015244 | −.012372 | −.112379 | −.105265 | +.045336 | −.049902 |
| [Chile M6](../results/stopping/prefix/chile.csv) | 12 / 8 | −.005185 | −.005093 | −.327571 | −.309470 | +.020021 | −.208523 |
| [INSTANCE M5](../results/stopping/prefix/instance.csv) | 31 / 11 | −.006550 | −.005454 | −.173286 | −.171214 | +.038284 | −.096023 |
| [STEAD M5](../results/stopping/prefix/stead.csv) | 718 / 456 | −.004910 | −.004245 | −.157396 | −.152949 | +.026956 | −.097090 |
| [Taiwan M5](../results/stopping/prefix/cwa.csv) | 317 / 103 | −.004207 | −.003952 | −.007276 | −.003158 | +.038019 | +.045236 |

The largest loss increase allowed by these users stayed negative for each endpoint and catalogue. P58 also passes when earthquakes are weighted equally. Its smallest high-label margin occurs on Taiwan with a user of the reference high probability. Here the worst policy takes 58 steps to describe. An adversary who can see the final errors can reverse the full-population gains in every catalogue, even when required to choose one common hindsight deadline per event. That is a different, stronger problem.

Of 11 comparisons, nine pass on all five with records weighted equally. With equal weight per event the count drops to six. P36, P41, P49, P58, P66 and P68 pass both ways. The equal pool passes in two and eqdgr in one under either weighting. These are empirical optima on reused test samples. A passer can harm individual earthquakes and is not certified for a new region, an event detector, or a new stream. Every score family's adversarial boundary is constructed using evaluation labels. It is never an input to the model.

## A lift to maximum closure

Let $d_{it}$ denote the already weighted absolute loss of the candidate minus that of the reference on record $i$ at step $t$, with indices $1,2,3$ denoting the three deadlines. For the high objective include only the high rows and renormalize weights. For an arbitrary number $H$ of deadlines, form a point from each nonterminal score prefix,

$$
 x_{it}=(s_{i1},\ldots,s_{it},-\infty,\ldots,-\infty)\in\overline{\mathbb R}^{H-1},
 \qquad b_{it}=d_{it}-d_{i,t+1}.
$$

Scores are finite. Coordinates and the use of minus infinity are part of the construction. Then the empirical worst-user difference is

$$
 W(d)=\sum_i d_{iH}+\max_{U\text{ upper}}\sum_{i,t<H} b_{it}\,1\{x_{it}\in U\}.
$$

**Proof.** An upper set is closed under increase in any coordinate. Entering $U$ is irreversible as the remaining coordinates are filled. Exit at first entry, or report at $H$. Membership only needs scores seen by that deadline and is monotone in them. Conversely, mark every prefix on which a user has already stopped. If a marked point is dominated by another prefix point then the second prefix is at least as long, its initial coordinates are no smaller and it too must be marked. Taking the upward closure of marked points gives the desired representation, including repeated points. Summing the consecutive differences from first entry to the end telescopes to the loss at exit. Mixtures of admissible users cannot give a larger expected value. This proof does not require continuous scores or distinct earthquakes.

**Transport certificate.** Write $B^+$ for total positive mass. Send positive tickets to negative tickets only when the destination dominates the source. A ticket can be split, and both endpoints have capacity equal to the magnitude of their mass. Every unit sent reduces the upper bound $B^+$ on upper-set profit by one, because a selected source forces its destination into the set. A maximum flow on this bipartite order attains that bound. To see equality, put the supplies after a source and demands before a sink, and give each admissible transfer edge capacity larger than total mass. The minimum cut is the least sum of excluded supply and included demand, which is exactly $B^+$ minus maximum profit. This argument also handles a positive and a negative ticket at a tied point. Explicit bipartite graphs can be quadratic in the number of records.

## A three-deadline sweep with two checkable witnesses

Use the first score as the sweep coordinate in increasing order. For the second coordinate let rank 1 be the largest score, and give the virtual prefix at 1 second rank $m+1$, after the $m$ distinct finite scores. An upper set is completely described by a nondecreasing sequence of rank cutoffs $j_b$ for the first-score blocks $b$. Select ranks at most $j_b$. A cutoff of zero waits to the end. A cutoff of $m+1$ exits immediately.

Let $V_b(j)$ be the best through block $b$ with final cutoff exactly $j$ and let $F_b(j)=\max_{k\le j}V_b(k)$. Starting with $F_0=0$,

$$
 V_b(j)=F_{b-1}(j)+\sum_{r\le j}z_{br},
$$

where $z$ is the signed mass of each rank. Store only the positive jumps of the nondecreasing envelope $F$. Within a block process ranks in decreasing rank number. A net contribution $z$ at rank $r$ leaves the envelope below $r$ unchanged and above or at $r$ gives

$$
 F'(j)=\max(F(r-1),F(j)+z).
$$

Indeed, all previously added contributions in this block were at larger rank numbers. The prefix ending below $r$ is untouched. For the part at or above $r$, any earlier maximizing index below $r$ can be replaced by $r$ without reducing its value, since the incoming envelope is nondecreasing up to $r$. A positive $z$ inserts a jump. A negative one consumes jump mass from the nearest rank at or above $r$, continuing to larger rank numbers until exhausted or no jump remains. This is exactly a feasible transfer to a dominating negative ticket. Combine ties by processing positive supplies before negative demands **at the same point**.

The sum of remaining jumps equals the maximum profit. Each arc exhausts a source or a demand. A balanced search tree therefore needs $O(n\log n)$ time overall and $O(n)$ space. Roll back the logged changes in the support of the jumps. At each block choose the largest surviving jump rank no larger than the cutoff of the next block, or zero. That rank attains the required prefix maximum of $V_b$. This recovers a feasible user. Its loss matches the transport upper bound, certifying both. The simple bound by the largest fixed difference from below and by the sum of row-wise maxima from above is checked as well.

The [tests](../tests/test_stop_policy.py) compare to exhaustive enumeration of actual stopping decisions and a separate order-constrained linear program. They include atomic ties, zero masses and corrupted certificates. On the 1,100 strict comparisons both witnesses were verified, with maximum absolute objective discrepancy below $9\times10^{-15}$. Replacing a diagnostic matrix product that had triggered Mac floating-status warnings by an explicit sum changed no decisions or adaptive scores. The largest difference in the hindsight statistic was $1.12\times10^{-16}$ or less. Local files store the maximizing step functions. Published rows include their hashes and action counts. Passing and failing use unrounded values.
## Training a correction with a checkable upper bound

In P71, each expert supplies a trajectory, and all use exactly the allowed prefix at each deadline. Let $x_{it}$ be the vector of the experts' readings, $\theta$ a single vector of nonnegative weights summing to one and $r_{it}$ the first expert. Issue $x_{it}^\top\theta$. At each of the two endpoints $e$, form the worst saving

$$
 G_e(\theta)=\min_{\pi}\sum_i w_{ei}
 \left[\,|r_{i,\pi(i)}-y_i|-|x_{i,\pi(i)}^\top\theta-y_i|\,\right].
$$

Weights include an endpoint-specific positive rescaling by the mean reference MAE over deadlines. A perfect reference uses a scale of one. We maximize $(G_A^2G_H)^{1/3}$ with both savings constrained nonnegative. The minimizers for the two objectives can differ. A perfect reference or no high calibration examples does not support a positive joint gain. When no such action is found we return the original reference. All minimizations use only the training panel. Choosing the first expert is always feasible.

Each saving is a concave function of the weights. At a trial mixture pick a worst timing policy using the sweep. For each selected row replace the negative absolute error by its tangent using the current residual sign, taking zero at a tie. These replacements upper-bound the saving for any mixture. Since the worst saving never exceeds the saving for that selected user, the resulting affine function is an upper plane tight at the trial point. The constant can be absorbed into the coefficients because the weights sum to one.

Any convex combination $a$ of the full-population planes and $h$ of the high planes gives, for any $\rho>0$, the following bound on the optimum,

$$
  \max_j\left[\frac{2\rho}{3}a_j+\frac{1}{3\rho^2}h_j\right].
$$

This follows from the weighted arithmetic–geometric mean inequality and linear optimization over the simplex. The inequality is exact at $\rho=(G_H/G_A)^{1/3}$ for positive gains. The [implementation](../experiments/time_game.py) alternates a small linear program with these two separation steps. It stores the best realized lower bound and the least reconstructed upper bound, choosing $\rho$ from the ratio of the two total dual masses. The upper bound is valid even if a solver returns suboptimal nonnegative multipliers. The gap is a numerical optimization diagnostic. It says nothing about how closely the training distribution matches the evaluation distribution. We checked the method against a separate formulation using all possible stopping decisions and explicit absolute-value epigraphs on small examples.

The 16 columns are prespecified functions of the free and constrained estimates and the pooled distribution. The strongest control here is the identical fitter restricted to fixed deadlines. The randomized control computes expected errors over the experts when fitting. At inference it takes the deterministic mean with the learned weights.

| Method, strict historical replay | Passes / 15 | Mean MAE change | High MAE change | Adaptive passes / 5 | Adaptive, equal events / 5 |
|---|---:|---:|---:|---:|---:|
| P71, worst monotone reporting rule | 15 | −1.788% | −21.842% | 5 | 4 |
| Worst of the three fixed times | 15 | −1.796% | −23.276% | 5 | 4 |
| Equal weight across times | 15 | −1.819% | −23.975% | 5 | 4 |
| Expected randomized losses in fitting | 12 | −1.868% | −21.962% | 4 | 4 |
| Separate worst time on each record | 0 | 0% | 0% | 0 | 0 |

Percent changes are averaged equally over the 15 cells. The maximum normalized gap for P71 was 0.000107 across 25 training panels, with two panels returning the baseline. Hindsight training returned the baseline on all 25. The reported gains elsewhere cover entire held-out catalogues. They do not require every outer model separately to improve. P71 passes the 95–99% residual check in all 15 cells, but beats the equal pool on both main criteria in just two, and the compact rule in none. It is useful to **audit** timing robustness. With this forecast bank the stronger **training** criterion has not established an advantage.

The ledgers, weights, bounds, adaptive analyses and comparisons are in [results/game/prefix](../results/game/prefix). The GEOFON test with three networks illustrates the difference between improving the nearest internal baseline and beating a strong equal-cost control. P71 uses just one free member of the three to fit the correction here. It missed mean non-increase against the separate three-free reference at all three deadlines there.

## Relation to existing work

* [Picard, 1976](https://pubsonline.informs.org/doi/10.1287/mnsc.22.11.1268) gives the classical maximum-closure formulation. The ordered-set objective here is also weighted binary isotonic regression with labels given by the signs of the tickets. [Stout, Algorithmica, Section 4.2](https://web.eecs.umich.edu/~qstout/pap/L1IsoReg.pdf) already solves the arbitrary planar two-level problem in $O(n\log n)$. We claim no new asymptotic bound. Our signed-jump implementation explicitly matches ticket capacities while recovering a user.
* [Multivariate stochastic dominance by optimal transport](https://arxiv.org/abs/2406.06425) compares model outcomes using transport. Here the masses are adjacent **differences in paired loss** placed at incomplete histories. Arbitrary rectangular threshold checks are weaker than optimization over their upper sets.
* [Fast yet Safe](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ea5a63f7ddb82e58623693fd1f4933f7-Abstract-Conference.html) and [Beyond Greedy Exits](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f92ad7a76bb102afab768fd4e675c073-Abstract-Conference.html) study adaptive inference and control of risk when selecting exits. [Nested early-exit prediction sets](https://proceedings.mlr.press/v244/jazbec24a.html) and [selection-safe conformal exits](https://arxiv.org/abs/2610.20773) address sequential uncertainty. These objectives differ from comparing two point predictions at an adversarial, shared exit time.
* [Constrained classification and policy learning](https://arxiv.org/abs/2106.12886) and [dynamic treatment under policy constraints](https://onlinelibrary.wiley.com/doi/full/10.3982/QE2288) give context for optimizing over policies. The specific research question here is the reduction of shared adaptive reporting to signed masses on padded prefixes, with a verifiable upper bound for **training the forecast against those policies**. The precedents warrant a narrow claim. Neither priority nor a conference outcome is established.

### Reproduction

After preparing the prefix and compact-model artifacts in this directory, run the following from the research directory. The numerical audit requires an available C++17 compiler. Substitute one catalogue at a time if desired.

```sh
python -m experiments.stop_policy
python -m experiments.stopping_users geofon chile instance stead cwa --stage prefix
python -m experiments.time_audit geofon chile instance stead cwa --stage prefix
```

For a P69 comparison run the corresponding three-network replay first, then `python -m experiments.three_station "$STUDY" geofon --scale archive` and both checks above with `--stage three-prefix` for that catalogue. For disjoint experiments substitute `pilot` or `full` as the scale, and use it instead of `prefix` in the stage. A single-fold decision for P71 needs only the weights and the three same-time inputs in [time_bank.py](../experiments/time_bank.py).
