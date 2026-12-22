# Does the same forecast solve all the price problems?

[Construction and proof](universal-rank.md) · [Limits](universal-limits.md) · [Protocol](protocol-217.md) · [Source](../experiments/universal_checks.py)

Run `python -m experiments.universal_checks` from the research directory. These checks assume known games. [The earthquake comparison](rank-results.md) instead uses models estimated from data, and uses the earlier per-price solver. Neither type of evidence substitutes for the other.

## Direct numerical comparison

The [864 instances](../results/universal_checks/direct.csv) use two, three or five classes. Every class has a separate band of uncertain rank distributions. Some maps have tied labels or a single gap. Some rows have zero probability on one of two classes. Some classes have unrestricted ambiguity. Other examples include identical score ratios, known rank distributions and arbitrary intervening probability bounds. A reference may lie outside the full label range.

We computed the proposed distributions once on each instance, then used four price vectors per instance. For the first 48 seeds of each of six settings we separately minimized an ordinary linear program at every price vector. It uses the physical actions as variables. For each signal and rank it bounds an auxiliary error above both signs of the difference to the corresponding label. For each window it pays the maximum total increase in those errors over the reference across permitted ranks. Private terms have an absolute error at the projected reference. This program uses neither the order of the signals nor a precomputed rank opponent. We also evaluated the primal decisions against the original losses.

| Check | Cases | Largest discrepancy |
|---|---:|---:|
| Price optimum against the linear program, including evaluation of the returned action | 1,152 | $5.69\times10^{-14}$ |
| Price optimum against separate [P209](rank-game.md) optimizations | 3,456 | $5.69\times10^{-14}$ |
| Equality of individual class gains at the surrogate median | 3,456 vectors | $1.00\times10^{-15}$ |
| Lower bound at the reference, reversed reference and another point | 2,592 vectors | $6.11\times10^{-16}$ violation |
| Refit after permuting signals | 864 | $2.23\times10^{-16}$ |
| One row applied separately | 864 | 0 |

The checks are numerical and these bounds are rounded up. In 567 of the 864 instances, at least one of the three arbitrary actions had a sum of true gains exceeding the surrogate bound by more than $10^{-10}$. Tightness is special to the supported solutions.

## Price selection and limits

The [frontier check](../results/universal_checks/frontier.csv) used 144 two-class problems at each of four private fractions. For every segment we checked both endpoints and a random interpolation against the original loss. The largest error was below $6\times10^{-16}$. We also checked support at the two end breakpoints when present. The focused tests include a price tie involving two rows, checked with the linear program at prices 2.99, 3 and 3.01.

Using the whole frontier improved the modeled product of the two gains, with the ordinary one squared, by over $10^{-10}$ on **48 of 576** tests against the convex hull of the earlier finite price list applied to the same laws. The largest increase was .00197 in the units of these artificial examples. Many instances had no relevant price change or no positive product. This measures the objective used for choosing a point, not subsequent test MAE.

Across [128 ordered examples](../results/universal_checks/subsets.csv) we enumerated all subsets and pairs of subsets. The largest submodularity violation was below $5\times10^{-16}$. For the unordered examples all 128 violated submodularity by more than $10^{-10}$ and 127 failed the particular greedy bound. The ordering of bits used for the greedy chain was reversed in the first development check. We corrected the comparison and repeated it. The [crossed-action examples](../results/universal_checks/crossed.csv) give strict contradictions for private fractions .001 through .499 and for three classes with a likelihood-ratio reversal.

## Scale

The [timings](../results/universal_checks/timing.csv) are medians over three local CPU runs on synthetic cases during other work. At 24,000 signals, 32 gaps, two classes and 24,000 different scores, fitting took .107 s, issuing all the distributions .186 s and constructing and optimizing the frontier .146 s. The rule recorded 252 rank changes across 130 windows. The complete price path had 415,398 segments. With five distinct scores the same dimensions gave 225 rank changes and 53 segments. These figures illustrate that the stored rule and the full list of break prices have different sizes. They exclude waveform prediction, neural training and fitting the probability bands.

## Novelty audit

Several adjacent ideas are established. A defensible paper needs to distinguish them.

* [Utkin and Destercke](https://doi.org/10.1016/j.ijar.2009.02.004) study expectations under probability boxes. The window decomposition is background. [Topkis](https://doi.org/10.1287/opre.26.2.305) studies submodular minimization on lattices. [Bach](https://arxiv.org/abs/1111.6453) covers the greedy base and Lovász extension, and [his later work](https://arxiv.org/abs/1511.00394) treats continuous domains. We use those tools to derive the joint reduction.
* Robust testing has a long history of reductions to favourable or unfavourable distributions. [Fauß, Zoubir and Poor](https://arxiv.org/abs/2105.09836) review the role of least favourable distributions for binary and multiple hypotheses. Here the surrogate need not belong to the ambiguity set, and the result is about gains in ordered-target absolute loss relative to a specified point.
* [Omnipredictors](https://arxiv.org/abs/2109.05389) and [outcome indistinguishability](https://arxiv.org/abs/2210.08649) ask how one predictor can support many losses. The current calculation makes an exact statement for one particular family of ambiguous marginal distributions and class prices. It says nothing by itself about learning an accurate posterior from observations or competing against general predictor classes.
* [Minimax Pareto fairness](https://proceedings.mlr.press/v119/martinez20a.html) already addresses objectives on multiple groups. [Distributionally robust regret minimization](https://arxiv.org/abs/2412.15406) studies regret under distributional uncertainty for another loss and ambiguity model. Neither the existence of a Pareto frontier nor optimizing improvement over a reference is the proposed contribution.

The candidate claim is the **same classwise additive lower bound, tight for every positive price, with a rule for tied and unseen signals**, plus the two sharp universality limits. A targeted search including robust estimation, ordered classes, common ranks, comonotonicity, imprecise probabilities, competition with a reference, submodularity, robust testing and prediction for multiple losses did not identify this exact statement. That is a search result, not priority verification. Replication and independent review remain important.
