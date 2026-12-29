# Learning from sampled record linkages

[Research paper](paper/posterior-draws.pdf) · [Proof sources](paper/posterior.tex) · [Prior work](RELATED.md) · [Simulation supplement](paper/simulation-supplement.pdf) · [Earlier companion](paper/finite-links.pdf) · [Parent study](../README.md)

Can a single file of paired records retain enough evidence for learning? The first eight pages of the [new paper](paper/posterior-draws.pdf) give the main results. Page 10 links to the proofs. The new work is mathematical. The [earlier frozen analysis](PROTOCOL.md) remains a separate study.

## What the new paper proves

Two lists have `m` entries each. A service can sample assignments between them. The actual assignment and the samples must be independent draws from the same law, possibly conditional on external information. The service cannot use the task values for selection. Its three private permutations shuffle paired records jointly and the two unused lists separately. The analyst gets no shuffle keys.

For the main binary decision, the same `ceil(m/2)` or more links occur with probability one, but their identities are unknown. The learner estimates the direction of association of fair signs with correlation magnitude `c/sqrt(m)`, for fixed `0 < c <= 1`. The reference uses `ceil(m/2)` genuine pairs. The target is at most the reference error plus `m^(-gamma)` for fixed `0 < gamma < 1`.

| What the learner sees | Worst-case number of independent matching draws |
|---|---|
| Fixed quota, even with quality flags | Order `m^gamma` |
| Variable quota with no flags | Order `log m` |
| Variable quota and the proposed binary field | Order `log log m` |
| Original positions and every draw | Order `log log m` |

For all sufficiently large `m` the last two thresholds differ by **at most one draw**. They need not have equal risks. The sparse theorem quantifies the extra draws if only some positions can be flagged. Its converse allows arbitrary annotations on those positions. It gives no lower bound on general communication in bits. With eligible reference probabilities at least `1-delta` for fixed `0 < delta <= 0.1`, both of the last two orders become `log m` against the best eligible majority. The paper also treats shrinking error probabilities.

**The risk measure matters.** These rates compare errors after averaging over the sampled assignments. If only the shortfall for each draw history counts, even direct access costs order `log m`. A binary flag then saves `log2(log m) + O(1)` draws over a flexible file without flags. This second comparison averages over truth, values, shuffles and procedure coins before charging each shortfall. Neither criterion promises a gain on every file.

**A flag can still lose information.** In a separate example, half the links are fixed. Each remaining pair of rows has two possible alignments chosen by an independent fair coin. For any two or more draws, the best file in this design matches direct access exactly if and only if there are at least `m/4` possible labels, with `m` divisible by four. One whole two-row block can use the two shuffled unused lists. As both list size and draw count grow at `c=1`, optimal error is `21.46%` with a binary field and `19.32%` with direct access. Both beat the `23.98%` clean reference.

The proof also identifies when one Gaussian observation can replace both lists for a known law of partial matchings and a range of local binary correlations. The fraction of links shared by two independent assignments must concentrate. A single fair swap coin shared by every block breaks this condition despite preserving every link probability. Outside concentration even the entire distribution of overlap can miss a difference in sign risk. Appendix K.1 proves this for summaries of every fixed order. Its explicit example has a gap below `2.5e-10` in probability. The Gaussian comparison concerns a different model from the finite MAE study.

Five exact calculations put those theorems in perspective.

* At eight rows, eight draws and correlation magnitude `1/4` in the swap example, optimal binary and direct errors are both `27.7607%`. The best unflagged error is `28.6832%`. [Enumeration](src/exact_swap.py) covers all 1,441,729 partial matchings in the fully identified case through 4,638 symmetry representatives. The optimal unflagged choice there keeps the four fixed pairs and one complete block.

* In the sixteen-row, eight-draw example the implemented flagged vote gives `24.2999%` sign error. Unit voting on exactly those pairs gives `24.3156%`. Raw frequency using all the draws wins at `23.0818%`. A decoder that knows the law and uses both arrays reaches `23.7911%` with flags erased and `23.7513%` with flags visible. The erased optimum beats the implemented flagged vote. The optima refer to one selector.

* At 64 rows and eight draws with a uniform permutation on the uncertain half, [exact calculation and bounds](src/exact_uniform.py) give `24.7965%` for raw frequencies. The rounded direct and binary rules and simple unanimity are all within `0.00004` percentage points of `24.0599%` clean error. The rounding and count adjustment leave essentially no advantage over unanimity on this example.

* In the deletion model with a hidden base permutation, a known exchangeable optional-subset law and no competing partners, a different binary release preserves minimax risk exactly for all bounded target-parameter losses. In the six-row example, optimal flagged error at two draws is `21058337/67108864`. The best unflagged release even with its design known has error `329121/1048576`. The margin is small. A simpler two-to-one vote needs three draws to beat that oracle.

* In the eight-row cyclic example raw frequencies win three rows and tie the fourth on both sign error and squared excess. The nonlinear rule optimizes a worst-case bound. It can lose on an individual design. The squared example uses a known conditional mean and does not fit a regression.

These are exact calculations on constructed problems. There is no new earthquake forecast, empirical accuracy claim, privacy guarantee or validation of any fitted linkage model.

## Reproduce the mathematical checks

Keep the parent directory intact and install the [parent dependencies](../requirements.txt) into a Python 3.11 or newer environment. From the parent directory run

~~~sh
shasum -a 256 -c SHA256SUMS
python -B -W error -m unittest discover -s src
cd finite
shasum -a 256 -c SHA256SUMS
python -B -W error -m unittest discover -s src
python -B -W error src/exact_flags.py
python -B -W error src/exact_learning.py
python -B -W error src/exact_release.py
python -B -W error src/exact_swap.py
python -B -W error src/exact_uniform.py
python -B -W error src/verify_labels.py
python -B -W error src/verify_learning.py
python -B -W error src/verify_sampling.py
~~~

Leave assertions enabled. These commands require no trial files or network services. `exact_flags.py` sums all 13,327 selections and 4,096 sign arrays per selection, then computes the two risk polynomials. `exact_release.py` computes the eight-draw vote errors and optimal risks on the same selection. `verify_learning.py` uses ordered ballots to reproduce the paper's histogram calculation, checks both signs, the printed numbers, integer coefficient identities and the tilted prior, and enumerates decoder support. It also checks the flagged rule on all 256 ordered ballot patterns and the 128 level tickets. `verify_labels.py` checks the mean matrices, orbit bounds, full and partial cycle identities, identical marginals with different overlap variances, 1,536 exact coefficient and decision calculations, all 1,024 joint relative probabilities for the five-group construction and the printed normal limits. `verify_sampling.py` exercises 1,792 small matching laws and 7,088 quota cases. These are reproducibility checks on the mathematics, never a substitute for proof.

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
| Half certain, original positions | [learning.py](src/learning.py) supplies `vote` and `responses`. Supply known centered means for prediction. For rational output use `rational=True`. |
| Half certain, unflagged | `hard_file` in [learning.py](src/learning.py) with `rule="fixed"` or `"variable"`. Sum paired prefix products and use a fresh fair coin at zero. |
| Half certain, binary field | [flagged.py](src/flagged.py) pairs `flagged_file` with `flagged_vote`. Give both the same public `cap` and the decoder the draw count. False means unanimous. The service adjusts the secondary count to encode the level. Unanimity alone is the small-budget fallback. |
| Positive conditional shortfall | Pair `shortfall_file` with `shortfall_vote` in [flagged.py](src/flagged.py). The service applies a public optional cap and the decoder uses weight 1/128 on secondaries. |
| High-probability reference | Pair `near_file` with `near_vote` in [flagged.py](src/flagged.py). The primary threshold is 7/8. Below 64 draws only primary edges are sent. |
| Deletion model only | Pair `erasure_file` with `erasure_vote` in [erasure.py](src/erasure.py). Give the decoder the permanent count, correlation magnitude and optional count law. It averages over possible completions. |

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
