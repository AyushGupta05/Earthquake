# Learning from uncertain pairings

[Learning from Sampled Matchings Without Recovering the Links](paper/pooling.pdf) · [Proof guide](paper/pooling.pdf#page=11) · [Source](paper/pooling.tex) · [What is new?](RELATED.md) · [Use the learner and reproduce the comparisons](REPRODUCE.md) · [Public-data results](VALIDATION_RESULTS.md)

An analyst has two lists and a few proposed assignments between them. Can they learn a classifier even if almost every proposed link is wrong? With **two indexed assignments**, follow the first assignment forward and the second in reverse. Every row on the resulting cycle must share a hidden group. Score all cross-pairs in that cycle, including pairs neither sample proposed. A true partner may still lie outside the cycle. The correction uses the number of agreements across both assignments to estimate the common scale.

## What the samples tell us

Suppose there are `G` hidden groups of size `b`. The true assignment and proposals are independent uniform permutations within groups. True feature and label pairs are iid from a common distribution, independent of the groups. The following effective sample sizes give the worst-case excess classification risk up to constants as `min(1, sqrt(d / n_eff))` for VC dimension `d`, or with `log N` in place of `d` for a fixed pool of `N` candidates.

| Observation | Effective sample size |
|---|---:|
| One assignment, even on original positions, known size | `min(G, 1 + G/b)` |
| Two or more, one shuffled file with `K` possible symbols per pair | `min(G, K + G/b)` |
| Two or more indexed assignments | `G` |
| True group membership | `G` |

The provider can choose any partial matching and all its marks together before a private shuffle. This limits distinguishable positions, with no general privacy promise. The proposed two-draw learner needs no knowledge of `b`. For unequal sizes the direct-access rule changes. Its three-draw version attains the known-group rate for any size profile.

For a particular weak binary signal, the paper also gives sharp constants as `G` and `b` both grow. One assignment leaves chance error. Direct access to two preserves half the squared signal available from the groups and a third preserves all of it. Averaging signed scores needs about `b` assignments to match two pooled assignments. Storing the full matrix of assignment frequencies would retain the connections. This is a loss from reducing each assignment to its score.

**When is this useful?** Both sides need stable indices across draws, or the intermediary must mark the cycles first. If the sampler can supply true group numbers, request those. If a strong decision is possible without linkage, test it before acquiring linked data. None of these rates is a guarantee for a fitted linker or a collection of independently shuffled tables of repeated values.

## What held up in the comparisons

* On [controlled signs](results/cycles_sign.csv) at `G=256` and `b=64`, averaging two scores had 43.23% error. The adjusted cycle rule had 24.83%. On [small exact problems](results/cycles_exact.csv) raw pooling missed the best two-draw decision by 1.45–3.84 percentage points. [Imbalanced pools](results/cycles_pool.csv) expose the extra cost of ignoring class proportions. See the [controlled design](GROUPS.md).
* On real [flight records with imposed ambiguity](TRAINING.md), 1.56% of proposed training links were correct at `b=64`. A distance threshold learned with corrected pooling reached 98.30% mean May accuracy versus 94.00% for corrected averaging. An equal-row cycle alternative reached 97.81%. **A fixed cutoff using no links won at 99.07%.** Three of four planned contrasts passed. Only the threshold learner passed both.
* A [separate earlier validation study](VALIDATION.md) compared one assignment plus a count against the first draw or agreements alone. Just **one of four** comparisons passed with time and route keys for flights and author-based linkage for papers. It did not use cycles. The studies have different goals and must be kept separate.

## Research record

[What should a matched file remember?](paper/posterior-draws.pdf) · [Detailed proofs](paper/posterior-draws.pdf#page=13) · [Sources](paper/posterior.tex) · [Simulation supplement](paper/simulation-supplement.pdf) · [Earlier companion](paper/finite-links.pdf) · [Parent study](../README.md)

The rest of this page covers the longer report and its earlier comparisons. It starts from a **different assumption** about certain links. Its Appendix M.19 includes the full count analysis. The [earlier frozen analysis](PROTOCOL.md) is separate again.

## What the longer report proves

Two lists have `m` entries each. A service can sample assignments between them. In the main theorem the actual assignment and the samples are independent draws from the same law, possibly conditional on external information. The service cannot use the task values for selection. Its three private permutations shuffle paired records jointly and the two unused lists separately. The analyst gets no shuffle keys.

For the main binary decision, the same `ceil(m/2)` or more links occur with probability one, but their identities are unknown. The learner estimates the direction of association of fair signs with correlation magnitude `c/sqrt(m)`, for fixed `0 < c <= 1`. The reference uses `ceil(m/2)` genuine pairs. The target is at most the reference error plus `m^(-gamma)` for fixed `0 < gamma < 1`.

### What can two draws tell us?

Keep the same half-certain model. Start with the fixed gap `c/sqrt(m)`. The following table gives **limiting minimax error at `c=1`**. Each error has a remainder of order `1/m`. Both laws over partial matchings and laws over permutations are covered. The analyst can use the values left without partners.

| Observation | Error | A rule attaining the limit |
|---|---:|---|
| One unmarked matching | 25.10093% | Use only pairs common to both draws. |
| One matching with a bit per pair | 24.78326% | Keep the first draw. Give a pair missing from the second weight 0.174377. |
| Original positions and both draws | 24.60160% | Use each disputed edge with weight 0.131712, including both when there are two proposals. |

Common pairs have weight one. Add uniform noise on [−1,1] before taking the sign. For classifier selection with one balanced margin the direct rule also centers a prespecified block of common pairs. The weights above are rounded for display. See [sharp.py](src/sharp.py) and Appendices M.10–M.11. The earlier weight 1/5 gives 24.79371% in the binary limit. Gains in selection probability need to be multiplied by the risk gap to obtain gains in mean fresh risk. A 0.318 percentage point reduction would be worth only 0.00318 percentage points at a one-point gap.

**The lower bound permits arbitrary ways to select the matching, its size and all the bits together.** The hidden shuffle leaves the analyst unable to distinguish the positions within a mark class by their original order. Knowing which half of the links are certain would remove the limiting separation. That information would already provide enough genuine pairs without any samples.

| Target error at exact gap `1/sqrt(m)` | List size | Plain draws | Binary draws | Direct draws |
|---|---:|---:|---:|---:|
| 25% | At least 10,000 | 3 | 2 | 2 |
| 24.62% | At least 50,000 | 3 | 3 | 2 |

These are minimum counts. Both targets were chosen after deriving the bounds to illustrate proved intervals. The first row holds throughout [24.7943%, 25.02692%]. The original 1/5 weight suffices at 25%. The mathematical examples use no empirical outcomes.

**More symbols.** Allow an alphabet of `K` symbols per displayed pair. Every `2 <= K = o(m)` has the same limiting error as a binary field. For growing `K <= m` the gain over binary has order `K/m`. Matching the limiting error of direct access requires `liminf K/m > .4418`. A code with `K = .4505m + O(sqrt(m))` achieves that error to order `1/m`. Exact reconstruction of the two draws on the displayed positions needs at least `floor(m/2) - 1` symbols for `m >= 10` and is possible with `floor(m/2) + O(sqrt(m))`. These count available symbols per mark, with fixed shuffling and no use of task values. Appendices M.12–M.13 leave the exact decision threshold open.

**If none of the links are certain.** In M.15, some unknown `ceil(m/2)` disjoint links have total absence probability at most `m*epsilon`. Truth and samples still follow the same law independently. Each of the three minimax errors increases from its clean limit by between `.49*c*epsilon` and `1.70*c*epsilon` up to additive order `1/m`. At `c=1`, every fixed `epsilon < .00150` suffices to retain both strict separations for large lists. This conservative guarantee puts no upper limit on the range where they actually hold.

### What can go wrong with dependent samples?

Sections M.17–M.18 study the half-certain model. Suppose the second assignment repeats the first with probability `q`, otherwise it is freshly drawn. The copy decision is hidden. At `c=1` the limiting differences between plain, binary and direct formats vanish at `q ≈ 0.384244`. Independent draws can also coincide. The bound on `q` has to come from the sampling mechanism. [refresh.py](src/refresh.py) uses this input. A second result bounds the effect of dependence by the average discrepancy across pairs of rows. Even independent time series in each row and inverse column do not suffice to exclude a loss.

### How much does another assignment help?

One draw gives equal minimax risk under all three variable formats. For any fixed number of draws from two on, the advantage of a flag stays positive as list size grows. The table gives the separate comparison at a shrinking tolerance above the clean reference.

| What the learner sees | Worst-case number of independent matching draws |
|---|---|
| Fixed quota of `ceil(m/2)`, even with flags | Order `m^gamma` |
| Variable quota with no flags | Order `log m` |
| Variable quota and the proposed binary field | Order `log log m` |
| Original positions and every draw | Order `log log m` |

For all sufficiently large `m` the last two thresholds differ by **at most one draw**. They need not have equal risks. The sparse theorem quantifies the extra draws if only some positions can be flagged. Its converse allows arbitrary annotations on those positions. It gives no lower bound on general communication in bits. With eligible reference probabilities at least `1-delta` for fixed `0 < delta <= 0.1`, both of the last two orders become `log m` against the best eligible majority. The paper also treats shrinking error probabilities.

**How much does a bit buy if every row is paired?** In Appendix M.8 a full file with no annotation has limiting minimax error $\Phi(-c/2)$ even with unlimited draws. At tolerance $m^{-\gamma}$ the following comparison uses average error and $0<\gamma<1$.

| Required release | Number of draws |
|---|---|
| Every row paired, any one bit per pair | $(\gamma/2)\log_2 m-\log_2\log m+O(1)$ |
| At least $(1/2+\beta)m$ pairs, any one bit, fixed $0<\beta\le1/2$ | Same count to bounded additive error |
| First assignment intact, flag every disputed link | Same count to bounded additive error |
| Every row paired, three symbols | Order $\log\log m$, eventually within one of direct access |

The binary excess is bounded on both sides by constants times $4^{-t}/t^2$ with additive $O(1/m)$ allowances. In the intact rule a partial first draw stays partial. For a complete file one can pair unused endpoints and mark these pairs as secondary. Three symbols can instead mark filler pairs to be ignored, leaving the original variable binary rule intact. This explains what the ability to discard pairs adds. For conditional shortfall, both full binary and full ternary files cost order $\log m$.

Appendix M.9 gives a count up to bounded additive error uniformly for a minimum of `ceil(m/2) + d` pairs. Requiring on the order of `m^(1-gamma)` extra pairs preserves the leading `log2(log2(m))` count. Multiplying that minimum increment by `(log m)^4` doubles the leading count. An exact quota can prevent keeping useful pairs beyond the prescribed number.

**A restriction on agreement has its own cost.** Suppose every published pair must occur in all but at most one draw. A binary mark indicating one absence then suffices with about `gamma log m / log log m` draws. Even arbitrary annotations on eligible pairs cannot improve that leading term while the unused lists remain independently shuffled. Appendix M bounds signed excess above and below by constant multiples of `t^(-t)` up to additive order `1/m` at `t >= 5` draws. These bounds allow the lower bound to be negative for very large `t`.

**The risk measure matters.** These rates compare errors after averaging over the sampled assignments. If only the shortfall for each draw history counts, even direct access costs order `log m`. A binary flag then saves `log2(log m) + O(1)` draws over a flexible file without flags. This second comparison averages over truth, values, shuffles and procedure coins before charging each shortfall. Neither criterion promises a gain on every file.

**A flag can still lose information.** In a separate example, half the links are fixed. Each remaining pair of rows has two possible alignments chosen by an independent fair coin. For any two or more draws, the best file in this design matches direct access exactly if and only if there are at least `m/4` possible labels, with `m` divisible by four. One whole two-row block can use the two shuffled unused lists. As both list size and draw count grow at `c=1`, optimal error is `21.46%` with a binary field and `19.32%` with direct access. Both beat the `23.98%` clean reference.

The proof also identifies when one Gaussian observation can replace both lists for a known law of partial matchings and a range of local binary correlations. The fraction of links shared by two independent assignments must concentrate. A single fair swap coin shared by every block breaks this condition despite preserving every link probability. Outside concentration even the entire distribution of overlap can miss a difference in sign risk. Appendix K.1 proves this for summaries of every fixed order. Its explicit example has a gap below `2.5e-10` in probability. The Gaussian comparison concerns a different model from the finite MAE study.

### Choosing between two classifiers

Appendix N asks which of two fixed classifiers has lower error on a new, correctly paired observation. Their predictions must disagree in both directions on the feature space. True pairs are iid, unused observations follow the corresponding marginals independently, and the two population errors differ by `c/sqrt(m)`. **Selection error** means the probability of choosing the worse model. Multiply by the gap to obtain expected excess classification error.

* If labels are balanced or the two classifiers predict positive equally often in the population, the draw orders in the table, the one-draw overhead and the finite 25% comparison all apply. Neither classifier needs to be correct everywhere. One balanced margin suffices to reproduce the fair-sign product distribution on a single selected matching.
* Without either promise, the worst-case cost for both criteria rises to order `sqrt(m)` even with direct access. At `c=1` the same square-root order is necessary and sufficient at the fixed 25% target. One plain variable-size file attains this order by using some of the unused values to reduce variance. At `c=1`, `m >= 1,000,000` and `t <= sqrt(m)/500`, even the full-data minimax selection error exceeds **26%**. This is a worst-case statement over unrestricted margins. Some unbalanced laws are easy.
* At one million rows and `c=1` the two fresh errors are only **0.1 percentage points** apart. The difference between the selection bounds does not imply a one-point gain in predictive accuracy. This comparison concerns choosing between two specified rules.
* When the unrelated mean is bounded by a fixed multiple of `1/sqrt(m)`, all three flexible formats retain their balanced draw orders at shrinking tolerance. The binary rule still comes within one draw of direct access for mean selection error, with a wider integer interval. Appendix N.8 uses the number of marked pairs to estimate how much of the weighted vote comes from wrong links. The cancellation is in expectation over draws.
* If the positive prediction sets are strictly nested and the classifiers agree somewhere, the same order `sqrt(m)` applies over unrestricted laws. With balanced labels, one draw suffices for large lists. There is no 10,000-row cutoff proved in this case. Two opposite constant classifiers only require the labels.

**Choosing between the candidates at a fixed target.** Suppose the absolute expected loss difference on an unrelated feature and label is bounded by $\lambda$. The expectation is over the product of their population marginals. For any fixed error target strictly between $\Phi(-c/\sqrt2)$ and a coin flip, fixed half-size files, variable files and direct access require order $1+\lambda\sqrt m$ draws in the worst case. With asymptotically fewer, even full-data minimax error tends to 50%. For example, at $\lambda=m^{-1/4}$ the order is $m^{1/4}$. This result concerns a fixed target. The table of shrinking tolerances above is a separate comparison.

At `c=1`, `m=1,000,000`, the sufficient counts for **25% mean selection error** with one plain file illustrate how the promise matters.

| Bound on the magnitude of the unrelated mean | Sufficient plain draws |
|---|---|
| Zero or 0.000012 | 3, proved minimal |
| 0.001 | 10 |
| 0.01 | 55 |
| 0.1 | 505 |
| No promise beyond binary signs | 1,258 |

The last four entries are upper bounds. With unrestricted margins we have ruled out one and two at this size. The exact minimum in that case remains open. The population bound cannot be validated from the sampled assignments alone.

**Can a different predictor do better?** Appendix N.7 lets the learner return any binary classifier. Measure the average fresh risk in excess of the better candidate, divided by the gap. The resulting quantity can be negative. This matters even in the lower bound for selection. In that example predicting positive everywhere has risk 31.25%, beating both candidates.

* When the two models agree on at least one possible input and disagree in both directions, the fixed-target worst-case order remains $1+\lambda\sqrt m$. A new family makes the better candidate optimal among all classifiers on its support. At `c=1`, `m >= 25,000,000` and `t <= sqrt(m)/2500`, even direct minimax normalized excess exceeds 0.27 without a balance promise.
* If the candidates are complementary everywhere and have both directions of disagreement, the fixed-target order falls to one. For `c=1` at `m >= 10,000`, **55 plain draws suffice** at target 0.25 without any balance assumption. Use the vote on unanimous pairs, switching to a constant when the total label count is sufficiently imbalanced. For shrinking tolerances a randomized switch recovers the one-extra-draw comparison for average excess. Conditional shortfall still costs order `log m`. These orders and the one-draw comparison survive even if we give no credit for beating both candidates, by applying the calibrated vote before the switch.

**Balanced accuracy is a different objective.** Appendix M.16 gives the same sharp two-draw limits and alphabet results for the mean of the two class-conditional accuracies. Both population shares must exceed or equal a fixed `delta > 0`, but their actual values and both prediction rates may be unknown. For a balanced accuracy gap at least `c/sqrt(m)` replace `c` by `2*c*sqrt(delta*(1-delta))`. At `delta=.1` and `c=1` the errors rise to 34.36%, 34.13% and 34.01%. Without a positive floor on both shares the minimax error can be 50% even with truth known. A weighted covariance rule also handles the original ordinary accuracy objective with one balanced margin and a gap *at least* `c/sqrt(m)`. These extensions concern the asymptotic conclusions. They do not extend the finite draw thresholds or combine unknown class proportions with missing reference links.

### Checking a decision when no links are certain

Appendix N.9 holds the clean reference and a fixed selection target unchanged. Let $D=\lceil 1+\lambda\sqrt m\rceil$. Suppose some unidentified set of $k$ disjoint links has mean absence probability at most $\varepsilon$, and the sample law differs from truth by at most $\delta$ in each edge probability. Draws are iid and independent of truth. The order $D$ persists for sufficiently small $D(\varepsilon+\delta)$. For a sufficiently large product even unlimited samples cannot guarantee the target. We do not know the sharp constant. A separate result clips the cost within each draw. It permits dependent corruption affecting a small expected fraction of whole draws, starting from iid draws and without access to truth or task values. A minimum cut gives a variable plain release for this model.

**Identical link probabilities can give different decisions.** At one million rows, unrestricted margins and `c=1`, two permutation laws have the same edge probabilities. Every diagonal has probability 97.900075%. Both laws have full support and give every matching the same expected linkage F-score. Under one law a plain file based on one draw has selection error below **19.4%**. Under the other, even knowing the law and the two means with both lists available leaves minimax error above **36.4%**. Neither law has any certain links. The comparison relaxes the assumption used in the draw-count table.

**What can a provider check on its own?** Appendix N.10 fixes a matching and a nonnegative weighted vote before looking at fresh draws. For each truth, the same two-point population maximizes error over all eligible populations. Simulate signs from that population on independent assignments from the conditional truth law. The number of errors is exactly binomial. No actual labels or features are used.

At the 25% target take one draw as the file. With **400 additional check draws**, certifying on at most 85 simulated errors has false certification probability below 5%. This passes with probability over 95.03% and below 4 in 100 billion respectively on the two laws. A separate shortcut for full unit votes here uses 96 check draws and allows at most five mismatched files. Choose the check and sample count in advance. Failure to certify is inconclusive. This controls false certification for the fixed rule. It cannot verify the sampler, validate a fitted service, or guarantee error on the actual hidden assignment.

### What if the samples come from the wrong distribution?

Appendix L keeps the original certain half and the original clean benchmark. The service draws independently from a second law, still independently of the actual matching and the values at each fixed design. Controlling the probability of each link differs from controlling the probabilities of **all events** in a single draw. The latter is a total variation (TV) bound.

| Variable-size file or direct access | Each link probability within 1/4 | Whole assignment law within 1/4 in TV |
|---|---|---|
| No flags | Order `m^gamma log m` | Order `m^gamma log m` |
| Binary flags | Order `m^gamma` | Order `log m` |
| All draws and positions | Order `m^gamma` | Order `log m` |

The orders in this table apply to both risk criteria. Under a fixed per-link bound above 1/4, the target becomes unattainable even with all draws. Under the joint TV promise a graph of **which links go missing together** gives a larger sharp threshold for binary files and direct access. With $f(z)=\Phi(-cz)$ and $\Phi$ the standard normal cdf it is

$$
\delta_c=\frac{f(1/\sqrt{2})-f(1)}{2(f(1/2)-f(1))}.
$$

For every fixed positive TV radius below this value both need order `log m` draws. At equality they need order `m^gamma` for average error and `m^(2 gamma)` for conditional shortfall. For a fixed radius above it no draw budget suffices as `m` grows. The threshold is about 0.27052833 at `c=1`. This is an error bound on a whole probability distribution. It gives no permissible fraction of bad rows. The constants for the construction at equality are deliberately impractical.

For maximum link probability error `delta <= 0.1`, binary and direct signed thresholds have order `log log m + log m / log(1/delta)`, with the fraction set to zero at zero error. Conditional shortfall needs order `log m` in all three rows. If the sum over edges of absolute probability errors beyond `delta` is at most `m*rho`, a fixed quota incurs worst-case excess of order `delta + rho + 1/t` up to an additive order `1/m` for `rho <= 0.1` and `t >= 4`. A fixed positive `rho` can hide a set of links permanently even with direct access. These promises concern unknown distributions. Observed assignments alone cannot verify them.

### Eight calculations under specified laws

* The [six-by-six comparison](src/exact_two.py) uses 5,008 certain pairs and 312 groups of sixteen at 10,000 rows. Each row in Appendix M.14 uses the same law for all six rules. Frequency wins with support size two. The 1/5 rule beats the optimized binary weight at size five. Unanimity beats both flagged votes at size sixteen. The minimax ordering allows all three reversals.

* For two draws without a flag, unanimity achieves the minimax risk up to order `1/m`. The limit is $\Phi(-.52c/\sqrt{.6})$. At `c=1` and `m >= 10,000` the lower and upper errors around that limit are `-7.4/m` and `+1.1/m`. On [1,000 independent ten-row groups](src/exact_groups.py) in the lower bound, the 1/5 agreement vote gives **24.73207%**, unanimity **25.09997%**, raw frequency **25.11717%** and the first draw alone **27.42579%**. Every plain strategy has prior-average error above **25.02692%** here. The four fixed-rule values are enclosed to within `1e-12` in probability.

* At eight rows, eight draws and correlation magnitude `1/4` in the swap example, optimal binary and direct errors are both `27.7607%`. The best unflagged error is `28.6832%`. [Enumeration](src/exact_swap.py) covers all 1,441,729 partial matchings in the fully identified case through 4,638 symmetry representatives. The optimal unflagged choice there keeps the four fixed pairs and one complete block.

* In the sixteen-row, eight-draw example the implemented flagged vote gives `24.2999%` sign error. Unit voting on exactly those pairs gives `24.3156%`. Raw frequency using all the draws wins at `23.0818%`. A decoder that knows the law and uses both arrays reaches `23.7911%` with flags erased and `23.7513%` with flags visible. The erased optimum beats the implemented flagged vote. The optima refer to one selector.

* At 64 rows and eight draws with a uniform permutation on the uncertain half, [exact calculation and bounds](src/exact_uniform.py) give `24.7965%` for raw frequencies. The rounded direct and binary rules and simple unanimity are all within `0.00004` percentage points of `24.0599%` clean error. The rounding and count adjustment leave essentially no advantage over unanimity on this example.

* In the deletion model with a hidden base permutation, a known exchangeable optional-subset law and no competing partners, a different binary release preserves minimax risk exactly for all bounded target-parameter losses. In the six-row example, optimal flagged error at two draws is `21058337/67108864`. The best unflagged release even with its design known has error `329121/1048576`. The margin is small. A simpler two-to-one vote needs three draws to beat that oracle.

* In the eight-row cyclic example raw frequencies win three rows and tie the fourth on both sign error and squared excess. The nonlinear rule optimizes a worst-case bound. It can lose on an individual design. The squared example uses a known conditional mean and does not fit a regression.

* At 64 rows and `c=1` a [shared sampler](src/exact_joint.py) within 0.30 in TV of two different truths yields full-data Bayes error `24.3765%`, above the clean `24.0599%`, for every draw budget. This uses a fair prior over the two designs and signs. At 4, 16 and 36 rows the corresponding Bayes errors are still below the clean references.

These are deterministic bounds and calculations on constructed problems. These eight calculations give no empirical accuracy or privacy guarantee and no new earthquake forecast.

## Reproduce the mathematical checks

Keep the parent directory intact and install the [full dependencies](requirements.txt) into a compatible environment. The replay here used Python 3.10.20. From the parent directory run

~~~sh
shasum -a 256 -c SHA256SUMS
python -B -W error -m unittest discover -s src
cd finite
shasum -a 256 -c SHA256SUMS
python -B -W error -m unittest discover -s src
python -B -W error src/exact_flags.py
python -B -W error src/exact_groups.py
python -B -W error src/exact_joint.py
python -B -W error src/exact_learning.py
python -B -W error src/exact_release.py
python -B -W error src/exact_swap.py
python -B -W error src/exact_uniform.py
python -B -W error src/verify_labels.py
python -B -W error src/verify_learning.py
python -B -W error src/verify_sampling.py
python -B -W error src/verify_mismatch.py
python -B -W error src/verify_few.py
python -B -W error src/verify_unanimity.py
python -B -W error src/verify_choice.py
python -B -W error src/verify_quota.py
python -B -W error src/verify_sharp.py
python -B -W error src/verify_symbols.py
python -B -W error src/verify_absence.py
python -B -W error src/verify_ratio.py
python -B -W error src/verify_balanced.py
python -B -W error src/exact_two.py
python -B -W error src/verify_stable.py
python -B -W error src/verify_vote_audit.py
python -B -W error src/verify_refresh.py
python -B -W error src/verify_dependence.py
python -B -W error src/verify_validation.py
python -B -W error src/check_selection.py
python -B -W error src/verify_cycles.py
python -B -W error src/verify_training.py results
~~~

For M.9–M.16, `verify_quota.py` checks the count and pooled weights. `verify_sharp.py` checks the two minimizers, supporting polynomials, finite error constants and likelihood identities. `verify_symbols.py` tests directed paths, cycles, recoveries and permutations on small cases. `verify_ratio.py` verifies the inequalities bounding the leading alphabet constant. `verify_absence.py` checks the effect of restoring missing pairs. `verify_balanced.py` checks the class objective, biased likelihoods, limiting percentages and relative validation sizes. `exact_two.py` encloses each of the 36 common-design risks with integer arithmetic.

Leave assertions enabled. These commands require no trial files or network services. `exact_flags.py` sums all 13,327 selections and 4,096 sign arrays per selection, then computes the two risk polynomials. `exact_release.py` computes the eight-draw vote errors and optimal risks on the same selection. `verify_learning.py` uses ordered ballots to reproduce the paper's histogram calculation, checks both signs, the printed numbers, integer coefficient identities and the tilted prior, and enumerates decoder support. It also checks the flagged rule on all 256 ordered ballot patterns and the 128 level tickets. `verify_labels.py` checks the mean matrices, orbit bounds, full and partial cycle identities, identical marginals with different overlap variances, 1,536 exact coefficient and decision calculations, all 1,024 joint relative probabilities for the five-group construction and the printed normal limits. `verify_sampling.py` exercises 1,792 small matching laws and 7,088 quota cases. `verify_mismatch.py` checks 8,000 draw histograms, 85,400 fixed-quota deficit terms and 43,505 flag counts using exact arithmetic. `exact_joint.py` encloses the critical radius for `c=1` and sums the two-design lower bound using integer likelihoods. `verify_few.py` checks the finite inequalities, 1,414 edge laws, 131,966 quotas, 65 shuffle orbits and 185,760 small group configurations. `verify_unanimity.py` checks the polynomial certificates and 11,462 small matching laws. `exact_groups.py` uses integer convolutions on a common family. `verify_choice.py` checks the product law, variance, posterior histories, two likelihood expansions, 1,836 lattice differences and rational certificates for the finite draw budgets and 26% lower bound. `verify_stable.py` checks the same-probability example and clipped-loss estimates. `verify_vote_audit.py` checks 3,060,752 increasing-event derivatives and 2,032 path moments, plus a counterexample outside the signal range, the two audit designs and the intact-file weights. Finite checks can expose errors. The asymptotic results depend on the proofs.

For the focused article run `tectonic pooling.tex` inside [paper](paper). It uses the included rendered references from [the bibliography](paper/pool-references.bib). See [REPRODUCE.md](REPRODUCE.md) for all ten new tables. To build the long report, [supplement](paper/simulation.tex) and earlier companion, run `tectonic posterior.tex`, `tectonic simulation.tex` and `tectonic main.tex` from [paper](paper). The distributed copies are named `posterior-draws.pdf`, `simulation-supplement.pdf` and `finite-links.pdf`. Dates in PDF metadata can change between builds.

## Use the learning code

A block of draws is an integer array shaped `(draws, m)`. Each row maps left positions to zero-based right positions, with `-1` for a missing partner. This deterministic example illustrates the deletion interface. Use fresh private randomness for actual shuffles. Never supply generator states with a release.

~~~sh
PYTHONPATH=src python -B - <<'PY'
from fractions import Fraction
import numpy as np
from erasure import erasure_file, sign_likelihoods

x = [1, -1, 1, 1, -1, 1]
y = [-1, -1, 1, 1, -1, 1]
draws = [[0, 1, 2, -1, 4, -1], [0, 1, 2, 3, 4, -1]]
released = erasure_file(x, y, draws, np.random.default_rng(11))
law = [Fraction(n, 8) for n in (1, 3, 3, 1)]
negative, positive = sign_likelihoods(released, 3, Fraction(1, 4), law)
print(negative, positive)
PY
~~~

| Input promise | Producer and matching decoder |
|---|---|
| Fixed gap, two draws | [sharp.py](src/sharp.py) exports `two_file(left, right, draws, rng, binary=...)` and `two_vote(file, rng)` on signs. For classifiers use `binary_choice(file, plus, minus, rng)` on the binary file. Compute both prediction arrays in the released left order. For direct access use `direct_choice(plus, minus, labels, draws, rng)` in original order. |
| Two draws with imperfect reference links | Use `two_vote` or `direct_vote(left, right, draws, rng, allow_misses=True)`, after `disagreement` for classifier selection. For a file replace its left field by the disagreement signs, keeping its shuffles and marks. A low agreement count activates padding. The strict classifier wrappers assume certain links. |
| More symbols at two draws | [symbols.py](src/symbols.py) pairs `selected_file` with `selected_vote` at the same public `s`, using at most `3 + 12*s` symbols. Use `compressed_file` with `compressed_vote` at `compressed_size(m)` for the .4505 limit, `profile_file` with `restore_profile` at `profile_size(m)` to recover the two draws on new positions, or `complete_file` with `restore` using `8*m` symbols. Set `center=False` only for fair signs. |
| Balanced accuracy or unknown gap | [balanced.py](src/balanced.py) exports `balanced_file_choice(file, plus, minus, rng)` for `two_file` and `balanced_direct_choice(plus, minus, labels, draws, rng)`. Use `balanced_marked_choice(file, plus, minus, rng)` for `compressed_file` or pass the public `s` as a keyword for `selected_file`. |
| Moving minimum quota | [quota.py](src/quota.py) pairs `pooled_file` with `pooled_vote` at fixed `d,r` in the range specified in M.9. Use the complete literal rule for its fallback cases. `count_index(r0, ratio)` gives the center of an asymptotic bound with an unknown additive constant. |
| Two fixed classifiers, fixed 25% target | For `m >= 10,000`, `c=1` use [choice.py](src/choice.py) with `unanimous_draws(m, max_unrelated)` for the plain count. An exact `Fraction` specifies the bound. Omit it to use only the binary support constraint. Use those draws with `hard_file(..., rule="unanimous")` and `choose_unanimous(file, plus, minus, rng)`. |
| Two fixed classifiers, unrestricted margins, shrinking tolerance | Use `hard_file(..., rule="unanimous")` with the features on the left and binary labels on the right. Compute both prediction vectors on the entire released left array, in that order. Call [choice.py](src/choice.py) with `choose(file, plus, minus, rng)` for `m >= 8`. A positive sign selects the first classifier. |
| Two fixed classifiers, balanced margin | Use `choose_agreement(file, plus, minus, t, rng)` with `agreement_file`. Use `t=2` for the finite result. For another matching-based decoder use `disagreement(plus, minus, rng)` to replace the released features by signs. Keep the same shuffled labels, count and flags. |
| Selection with bounded `sqrt(m)*abs(ab)` | Use uncapped `flagged_file` and `choose_calibrated(file, plus, minus, t, rng, scale=K)`. The mixed vote in Appendix N.8 corrects the average bias using the flag count. |
| Arbitrary prediction with complementary candidates | Use `predict_complements(file, plus, minus, rng)` on the plain unanimous file for the finite 55-draw guarantee. Supplying `product_threshold=H` instead uses the asymptotic rule. For mean excess with uncapped `flagged_file` use `predict_flagged_complements(file, plus, minus, t, rng, scale=K, product_threshold=H)`. Use `clip_excess=True` in the flagged case for loss clipped at zero. Both functions return a pair indicating a candidate index or a constant label. |
| Strictly nested positive prediction sets with a point of agreement, balanced labels | Use `hard_file(..., draws[:1], rng, rule="unanimous")` and `choose_nested(file, plus, minus, rng)`. The first classifier's positive set must contain the second's. |
| Half certain, original positions | [learning.py](src/learning.py) supplies `vote` and `responses`. Supply known centered means for prediction. For rational output use `rational=True`. |
| Half certain, agreement flag | [few.py](src/few.py) supplies `agreement_file` and `agreement_vote` with public draw count `t`. For the three-draw unflagged comparison use `hard_file` with `rule="unanimous"` and prefix majority with fair ties. |
| Half certain, unflagged | `hard_file` in [learning.py](src/learning.py) with `rule="fixed"` or `"variable"`. Sum paired prefix products and use a fresh fair coin at zero. |
| Half certain, binary field | [flagged.py](src/flagged.py) pairs `flagged_file` with `flagged_vote`. Give both the same public `cap` and the decoder the draw count. False means unanimous. The service adjusts the secondary count to encode the level. Unanimity alone is the small-budget fallback. |
| Positive conditional shortfall | Pair `shortfall_file` with `shortfall_vote` in [flagged.py](src/flagged.py). The service applies a public optional cap and the decoder uses weight 1/128 on secondaries. |
| High-probability reference | Pair `near_file` with `near_vote` in [flagged.py](src/flagged.py). The primary threshold is 7/8. Below 64 draws only primary edges are sent. |
| Inaccurate sampler, unflagged | [mismatch.py](src/mismatch.py) pairs `plain_file` with `plain_vote`. Use `rule="fixed"` for a quota. The variable rules are `"small"` (7/8), `"subcritical"` (3/4) and `"boundary"` (supply the promised radius, at least 1/4). |
| Inaccurate sampler, binary | Use `near_file` and `near_vote` for the small-error signed result. At or above 1/4 under the per-edge promise use `boundary_file` and `boundary_vote` with the same radius and the public draw count. |
| Whole-law TV below the sharp threshold | Use `joint_file` with a rational `cutoff` strictly between the radius and the threshold and `joint_vote` in [mismatch.py](src/mismatch.py). The default 0.26 covers 1/4 for every allowed signal. The graph test can take quadratic time in the number of ambiguous retained links per draw. |
| Whole-law TV at or above the threshold | Pair `endpoint_file` with `endpoint_vote` in [endpoint.py](src/endpoint.py) using the same public `c` and draw count. This is proof code. For accessible sample sizes it uses a graph vote on the first group with an adjustment to make any positive flag count odd. Tests check the second vote using integer counts and an artificial small grid, without materializing huge histories. |
| Intact first draw or all rows paired | `literal_file` and `literal_vote` in [few.py](src/few.py). The optional `complete=True` supplies filler pairs for a full binary file. Only the no-fill two-draw option has the original finite guarantee for partial assignments. Use `complete_three` and `unpack_three` around a shuffled binary file to mark filler separately. |
| Selection with imperfect links | Pair `stable_choice` in [stable.py](src/stable.py) with `stable_file` for the minimum cut or `clipped_quota_file` for exhaustive fixed-size examples. Under the iid edgewise promise `quota_file` uses empirical frequencies. |
| Check a fixed vote | [vote_audit.py](src/vote_audit.py) takes the chosen matching in provider order, fresh assignments, the known gap, and independent coins. Supply exact fractions, integer weights and integer jitter width. `audit_vote` returns a one-sided binomial p-value. The two-draw vote uses weights 5 and 1 with jitter width 5. `audit_repeats` is a separate check at one million rows and gap 1/1000. |
| Deletion model only | Pair `erasure_file` with `erasure_vote` in [erasure.py](src/erasure.py). Give the decoder the permanent count, correlation magnitude and optional count law. It averages over possible completions. |

Compute predictions on the released features after shuffling. With a two-draw `agreement_file` the analyst can use

~~~python
from choice import choose_agreement

plus = classifier_one.predict(file.left)
minus = classifier_two.predict(file.left)
decision = choose_agreement(file, plus, minus, 2, analyst_rng)
~~~

The parameters `K` and `H` for the asymptotic rules must be sufficiently large and fixed before observing the data. Appendix N gives existence proofs. The implementation checks the weight bounds used for rounding and adjacent counts. Passing these checks does not certify a finite draw guarantee. Use the finite rules above when a certified budget is needed.

Both predictors return either −1 or +1 per input. The analyst uses independent randomness. The sign +1 chooses the first classifier. The unrestricted rule `choose` needs a plain unanimous file and rejects a flagged one.

Use the decoder for the chosen release. The same bits can mean different things. A sample can contradict the promise but cannot certify it. The recursive integer votes use a downward grid of denominator `384*t*m**3` with a proved allowance. The default response calculation sums weighted binary64 inputs using integer numerators before a final conversion. Unrounded reference fractions can have exponentially many bits.

## The training-file comparison

The [earlier companion](paper/finite-links.pdf) establishes the forward rate for arbitrary partial sources and a two-way rate for fully matched sources. Forcing the output anchor law can increase the optimum. The [simulation supplement](paper/simulation-supplement.pdf) extends the two-way result to partial matches and measures residual dependence when both endpoints remain unused. It gives competitive bounds for a common forward algorithm. The reverse simulator knows the linkage law. The comparison takes a supremum over task families with unknown marginals. Formulas give rates up to constants.

* [sampling.py](src/sampling.py) takes draws shaped `(draws, blocks, m)` in `posterior_files`. Draw the entire tuple jointly each time. Choose fixed quotas or omit them for adaptive counts. Set `full=True` only under a full-permutation promise.
* [directional.py](src/directional.py) enumerates tiny problems with `best`. The [polynomial approximation](src/oracle.py) uses a cut and assignment. Its `summary` returns the root score, capped uncertainty, majority count and cut cost. The `marks` mask indicates which edges of a sampled truth qualify in the reverse proof.
* Call `transport` in each direction separately. Divide positive plan rows by their source masses to sample a whole target count vector, skipping zero rows. Apply `convert` with its block entries. [flow.py](src/flow.py) uses integer flows for normalized decimal input masses and the supplied binary64 costs. Square roots and final outputs remain numerical. [shuffled.py](src/shuffled.py) retains the earlier full-source routines. Its older root-count comparison can be loose in one direction.

## Replay the frozen evidence separately

* [Ideal replacement](results/replacement.csv) gives deterministic brackets with reversal at 4/4 sizes. The [original simulation](../results/verdict.csv) certified it at 0/4. Replacement changes the Broad Global decision at all sizes.
* [Distances](results/distances.csv) gives both directions for 16 panels. [Transfer](results/transfer.csv) certifies the four Broad Split passes. Twelve intervals contain zero. See the companion for simultaneous confidence and numerical caveats.
* The [secondary check](results/secondary.csv) reuses all eight original samples. Seven exploratory crossings cannot change the frozen decisions.

Trial arrays are excluded. See the [parent instructions](../README.md) for recreating them. From the finite directory with an unused output directory run

~~~sh
python -B -W error src/enclose.py ../work/finite
python -B -I -W error src/crosscheck.py ../work/finite/replacement.csv
python -B -W error src/audit.py ../work/trials ../work/finite
for t in replacement distances transfer secondary
do
    cmp "results/$t.csv" "../work/finite/$t.csv" || exit 1
done
~~~

The audit checks all eight digests and stops on mismatch. Byte comparisons target the original environment. Floating results can vary by platform. The earlier study has no new operating points or trials.

These research drafts and implementations used substantial generative AI assistance for derivation, literature review, writing and testing. Human mathematical review and verification of attribution remain necessary.
