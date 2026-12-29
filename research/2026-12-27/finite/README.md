# Learning from sampled record linkages

[Research paper](paper/posterior-draws.pdf) · [Proof sources](paper/posterior.tex) · [Prior work](RELATED.md) · [Simulation supplement](paper/simulation-supplement.pdf) · [Earlier companion](paper/finite-links.pdf) · [Parent study](../README.md)

Can a single file of paired records retain enough evidence for learning? The first eight pages of the [new paper](paper/posterior-draws.pdf) give the main results. Page 10 links to the proofs. The new work is mathematical. The [earlier frozen analysis](PROTOCOL.md) remains a separate study.

## What the new paper proves

Two lists have `m` entries each. A service can sample assignments between them. In the main theorem the actual assignment and the samples are independent draws from the same law, possibly conditional on external information. The service cannot use the task values for selection. Its three private permutations shuffle paired records jointly and the two unused lists separately. The analyst gets no shuffle keys.

For the main binary decision, the same `ceil(m/2)` or more links occur with probability one, but their identities are unknown. The learner estimates the direction of association of fair signs with correlation magnitude `c/sqrt(m)`, for fixed `0 < c <= 1`. The reference uses `ceil(m/2)` genuine pairs. The target is at most the reference error plus `m^(-gamma)` for fixed `0 < gamma < 1`.

**At two draws, an ordinary agreement flag already helps.** For `c=1` and every integer `m >= 10,000`, the minimum number of draws to guarantee at most 25% average sign error in the worst case is **two with flags or direct access, three without flags**. This holds for both partial and full assignments. The flag needs no extra message in the count. Keep the first assignment, give each pair absent from the second a weight of 1/5 and each other pair weight one, then add independent uniform noise on [−1,1] before taking the sign. With three draws and no flags, keep just the unanimous pairs. The proof works for every target from 24.997% to 25.02692% inclusive. We chose 25% after deriving these bounds. It is a mathematical illustration, separate from the frozen data study.

One draw gives equal minimax risk under all three variable formats. For any fixed number of draws from two on, the advantage of a flag stays positive as list size grows. The table gives the separate comparison at a shrinking tolerance above the clean reference.

| What the learner sees | Worst-case number of independent matching draws |
|---|---|
| Fixed quota, even with quality flags | Order `m^gamma` |
| Variable quota with no flags | Order `log m` |
| Variable quota and the proposed binary field | Order `log log m` |
| Original positions and every draw | Order `log log m` |

For all sufficiently large `m` the last two thresholds differ by **at most one draw**. They need not have equal risks. The sparse theorem quantifies the extra draws if only some positions can be flagged. Its converse allows arbitrary annotations on those positions. It gives no lower bound on general communication in bits. With eligible reference probabilities at least `1-delta` for fixed `0 < delta <= 0.1`, both of the last two orders become `log m` against the best eligible majority. The paper also treats shrinking error probabilities.

**A restriction on agreement has its own cost.** Suppose every published pair must occur in all but at most one draw. A binary mark indicating one absence then suffices with about `gamma log m / log log m` draws. Even arbitrary annotations on eligible pairs cannot improve that leading term while the unused lists remain independently shuffled. Appendix M bounds signed excess above and below by constant multiples of `t^(-t)` up to additive order `1/m` at `t >= 5` draws. These bounds allow the lower bound to be negative for very large `t`.

**The risk measure matters.** These rates compare errors after averaging over the sampled assignments. If only the shortfall for each draw history counts, even direct access costs order `log m`. A binary flag then saves `log2(log m) + O(1)` draws over a flexible file without flags. This second comparison averages over truth, values, shuffles and procedure coins before charging each shortfall. Neither criterion promises a gain on every file.

**A flag can still lose information.** In a separate example, half the links are fixed. Each remaining pair of rows has two possible alignments chosen by an independent fair coin. For any two or more draws, the best file in this design matches direct access exactly if and only if there are at least `m/4` possible labels, with `m` divisible by four. One whole two-row block can use the two shuffled unused lists. As both list size and draw count grow at `c=1`, optimal error is `21.46%` with a binary field and `19.32%` with direct access. Both beat the `23.98%` clean reference.

The proof also identifies when one Gaussian observation can replace both lists for a known law of partial matchings and a range of local binary correlations. The fraction of links shared by two independent assignments must concentrate. A single fair swap coin shared by every block breaks this condition despite preserving every link probability. Outside concentration even the entire distribution of overlap can miss a difference in sign risk. Appendix K.1 proves this for summaries of every fixed order. Its explicit example has a gap below `2.5e-10` in probability. The Gaussian comparison concerns a different model from the finite MAE study.

### Choosing between two classifiers

Appendix N asks which of two fixed classifiers has lower error on a new, correctly paired observation. Their predictions must disagree in both directions on the feature space. True pairs are iid, unused observations follow the corresponding marginals independently, and the two population errors differ by `c/sqrt(m)`. **Selection error** means the probability of choosing the worse model. Multiply by the gap to obtain expected excess classification error.

* If labels are balanced or the two classifiers predict positive equally often in the population, the draw orders in the table, the one-draw overhead and the finite 25% comparison all apply. Neither classifier needs to be correct everywhere. One balanced margin suffices to reproduce the fair-sign product distribution on a single selected matching.
* Without either promise, the worst-case cost for both criteria rises to order `sqrt(m)` even with direct access. At `c=1` the same square-root order is necessary and sufficient at the fixed 25% target. One plain variable-size file attains this order by using some of the unused values to reduce variance. At `c=1`, `m >= 1,000,000` and `t <= sqrt(m)/500`, even the full-data minimax selection error exceeds **26%**. This is a worst-case statement over unrestricted margins. Some unbalanced laws are easy.
* At one million rows and `c=1` the two fresh errors are only **0.1 percentage points** apart. The difference between the selection bounds does not imply a one-point gain in predictive accuracy. This comparison concerns choosing between two specified rules.
* Approximate balance can still help. When the product of the two marginal means in Appendix N is bounded in magnitude by a constant divided by `sqrt(m)`, one plain file needs only order `log m` draws at the shrinking tolerance.
* If the positive prediction sets are strictly nested and the classifiers agree somewhere, the same order `sqrt(m)` applies over unrestricted laws. With balanced labels, one draw suffices for large lists. There is no 10,000-row cutoff proved in this case. Two opposite constant classifiers only require the labels.

**Between those cases.** Suppose the absolute expected loss difference on an unrelated feature and label is bounded by $\lambda$. The expectation is over the product of their population marginals. For any fixed error target strictly between $\Phi(-c/\sqrt2)$ and a coin flip, all three variable formats require order $1+\lambda\sqrt m$ draws in the worst case. With asymptotically fewer, even full-data minimax error tends to 50%. For example, at $\lambda=m^{-1/4}$ the order is $m^{1/4}$. This result concerns a fixed target. The table of shrinking tolerances above is a separate comparison.

At `c=1`, `m=1,000,000`, the sufficient counts for **25% mean selection error** with one plain file illustrate how the promise matters.

| Bound on the magnitude of the unrelated mean | Sufficient plain draws |
|---|---|
| Zero or 0.000012 | 3, proved minimal |
| 0.001 | 10 |
| 0.01 | 55 |
| 0.1 | 505 |
| No promise beyond binary signs | 1,258 |

The last four entries are upper bounds. With unrestricted margins we have ruled out one and two at this size. The exact minimum in that case remains open. The population bound cannot be validated from the sampled assignments alone.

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

### Seven calculations under specified laws

* For two draws without a flag, unanimity achieves the minimax risk up to order `1/m`. The limit is $\Phi(-.52c/\sqrt{.6})$. At `c=1` and `m >= 10,000` the lower and upper errors around that limit are `-7.4/m` and `+1.1/m`. On [1,000 independent ten-row groups](src/exact_groups.py) in the lower bound, the agreement flag gives **24.73207%**, unanimity **25.09997%**, raw frequency **25.11717%** and the first draw alone **27.42579%**. Every plain strategy has prior-average error above **25.02692%** here. The four fixed-rule values are enclosed to within `1e-12` in probability.

* At eight rows, eight draws and correlation magnitude `1/4` in the swap example, optimal binary and direct errors are both `27.7607%`. The best unflagged error is `28.6832%`. [Enumeration](src/exact_swap.py) covers all 1,441,729 partial matchings in the fully identified case through 4,638 symmetry representatives. The optimal unflagged choice there keeps the four fixed pairs and one complete block.

* In the sixteen-row, eight-draw example the implemented flagged vote gives `24.2999%` sign error. Unit voting on exactly those pairs gives `24.3156%`. Raw frequency using all the draws wins at `23.0818%`. A decoder that knows the law and uses both arrays reaches `23.7911%` with flags erased and `23.7513%` with flags visible. The erased optimum beats the implemented flagged vote. The optima refer to one selector.

* At 64 rows and eight draws with a uniform permutation on the uncertain half, [exact calculation and bounds](src/exact_uniform.py) give `24.7965%` for raw frequencies. The rounded direct and binary rules and simple unanimity are all within `0.00004` percentage points of `24.0599%` clean error. The rounding and count adjustment leave essentially no advantage over unanimity on this example.

* In the deletion model with a hidden base permutation, a known exchangeable optional-subset law and no competing partners, a different binary release preserves minimax risk exactly for all bounded target-parameter losses. In the six-row example, optimal flagged error at two draws is `21058337/67108864`. The best unflagged release even with its design known has error `329121/1048576`. The margin is small. A simpler two-to-one vote needs three draws to beat that oracle.

* In the eight-row cyclic example raw frequencies win three rows and tie the fourth on both sign error and squared excess. The nonlinear rule optimizes a worst-case bound. It can lose on an individual design. The squared example uses a known conditional mean and does not fit a regression.

* At 64 rows and `c=1` a [shared sampler](src/exact_joint.py) within 0.30 in TV of two different truths yields full-data Bayes error `24.3765%`, above the clean `24.0599%`, for every draw budget. This uses a fair prior over the two designs and signs. At 4, 16 and 36 rows the corresponding Bayes errors are still below the clean references.

These are deterministic bounds and calculations on constructed problems. There is no new earthquake forecast, empirical accuracy claim, privacy guarantee or validation of any fitted linkage model.

## Reproduce the mathematical checks

Keep the parent directory intact and install the [parent dependencies](../requirements.txt) into a compatible environment. The replay here used Python 3.10.20. From the parent directory run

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
~~~

Leave assertions enabled. These commands require no trial files or network services. `exact_flags.py` sums all 13,327 selections and 4,096 sign arrays per selection, then computes the two risk polynomials. `exact_release.py` computes the eight-draw vote errors and optimal risks on the same selection. `verify_learning.py` uses ordered ballots to reproduce the paper's histogram calculation, checks both signs, the printed numbers, integer coefficient identities and the tilted prior, and enumerates decoder support. It also checks the flagged rule on all 256 ordered ballot patterns and the 128 level tickets. `verify_labels.py` checks the mean matrices, orbit bounds, full and partial cycle identities, identical marginals with different overlap variances, 1,536 exact coefficient and decision calculations, all 1,024 joint relative probabilities for the five-group construction and the printed normal limits. `verify_sampling.py` exercises 1,792 small matching laws and 7,088 quota cases. `verify_mismatch.py` checks 8,000 draw histograms, 85,400 fixed-quota deficit terms and 43,505 flag counts using exact arithmetic. `exact_joint.py` encloses the critical radius for `c=1` and sums the two-design lower bound using integer likelihoods. `verify_few.py` checks the finite inequalities, 1,414 edge laws, 131,966 quotas, 65 shuffle orbits and 185,760 small group configurations. `verify_unanimity.py` checks the polynomial certificates and 11,462 small matching laws. `exact_groups.py` uses integer convolutions on a common family. `verify_choice.py` checks the product law, variance, posterior histories, two likelihood expansions, 1,836 lattice differences and rational certificates for the finite draw budgets and 26% lower bound. Finite checks can expose errors. The asymptotic results depend on the proofs.

To build the learning paper, [supplement](paper/simulation.tex) and earlier companion, run `tectonic posterior.tex`, `tectonic simulation.tex` and `tectonic main.tex` from [paper](paper). The distributed copies are named `posterior-draws.pdf`, `simulation-supplement.pdf` and `finite-links.pdf`. Dates in PDF metadata can change between builds.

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
| Two fixed classifiers, fixed 25% target | For `m >= 10,000`, `c=1` use [choice.py](src/choice.py) with `unanimous_draws(m, max_unrelated)` for the plain count. An exact `Fraction` specifies the bound. Omit it to use only the binary support constraint. Use those draws with `hard_file(..., rule="unanimous")` and `choose_unanimous(file, plus, minus, rng)`. |
| Two fixed classifiers, unrestricted margins, shrinking tolerance | Use `hard_file(..., rule="unanimous")` with the features on the left and binary labels on the right. Compute both prediction vectors on the entire released left array, in that order. Call [choice.py](src/choice.py) with `choose(file, plus, minus, rng)` for `m >= 8`. A positive sign selects the first classifier. |
| Two fixed classifiers, balanced margin | Use `choose_agreement(file, plus, minus, t, rng)` with `agreement_file`. Use `t=2` for the finite result. For another matching-based decoder use `disagreement(plus, minus, rng)` to replace the released features by signs. Keep the same shuffled labels, count and flags. |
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
| Deletion model only | Pair `erasure_file` with `erasure_vote` in [erasure.py](src/erasure.py). Give the decoder the permanent count, correlation magnitude and optional count law. It averages over possible completions. |

Compute predictions on the released features after shuffling. With a two-draw `agreement_file` the analyst can use

~~~python
from choice import choose_agreement

plus = classifier_one.predict(file.left)
minus = classifier_two.predict(file.left)
decision = choose_agreement(file, plus, minus, 2, analyst_rng)
~~~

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
