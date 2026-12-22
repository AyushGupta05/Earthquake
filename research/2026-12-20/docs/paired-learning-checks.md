# How much can pairing help?

[Plan](protocol-249.md) · [Proposed bounds and proof](paired-learning.md) · [Estimator](../experiments/paired_learning.py) · [Generator](../experiments/paired_learning_checks.py) · [All tables](../results/paired_learning)

We estimate the change in the mean of the worst p fraction of losses. The members of this fraction can change. The calculations below use a known upper bound d on each paired change and 95% nominal coverage. They do not certify the earthquake fits. In particular, they investigate the uncertainty of a **fixed** comparison, including examples where a bound offers little information.

## Can we compute the contrast?

On [4,096 random examples](../results/paired_learning/crossings.csv) with 2–13 records, half from discrete distributions, three computations agreed. The largest discrepancy between the centered threshold method and integration across every crossing of ranks was $6.67\times10^{-16}$ or less. The largest discrepancy from independently sorting both endpoints was below $1.23\times10^{-15}$. The enumeration uses the ordering at an interior point of each linear segment and accounts for fractional observations at its boundary.

Absolute shortfalls are sometimes poor numerical intermediates. In [one example](../results/paired_learning/cancellation.csv) the paired losses are $(H,2,0)$ and $(H,1,0)$ and the tail covers two observations. Subtracting two separately computed sums before dividing by two gave 1 for $H=10^{16}$ and 0 for $H=10^{20}$. Canceling shared terms first gave the correct .5 for every H tested through $10^{120}$. This cannot recover inputs that have already lost their low digits.

## Known finite laws

With probability q take $(A,B)=(4,3)$ and otherwise $(0,1)$. Then $d=1$ and the contrast is $-1+2\min(1,q/p)$. For n independent groups, each containing identical copies of its pair, replace q by a binomial proportion. We evaluated the **exact probability** of exceeding each margin via the binomial tails. The 80 configurations cross five group counts from 64 to 1,048,576, four tail fractions from .01 to 1, and four values of q/p from .25 to 1.

| Bound | Narrower than the trivial 2 | Largest exceedance | Cases above 5% |
|---|---:|---:|---:|
| Fixed pair and p | 68/80 | .214% | 0 |
| Whole band starting at p, tested at this p | 36/80 | below $10^{-148}$ | 0 |
| Fixed pair, mistakenly treating 64 copies as independent | 80/80 | 100% | 75 |

The [binomial table](../results/paired_learning/binomial.csv) makes the clustering problem concrete. At $n=4096$, $p=.05$, $q=.0475$, the fixed margin was .428 and its failure probability .040%. Counting copies separately gave a margin .052 and failure probability **71.34%**. This result also shows substantial conservatism of the valid bounds. Testing the band margin at its left endpoint is a check at a single p.

In a separate [heterogeneous example](../results/paired_learning/groups.csv) eight independent groups have weights proportional to 1 through 8. Each has two possible states with different probabilities and three dependent rows per state. We computed the population contrast and enumerated all 256 realized panels. At p = .05 the population change was **+.310** but the expected empirical change was **−.116**. At p = .01 the corresponding numbers were +1 and −.116. At p = 1 they agreed to rounding. A paired comparison does not in general remove finite-sample bias. All five fixed margins were trivial.

## Infinite marginal means

For uniform U on $(0,1)$ let $B=U^{-2}$ and $A=B\pm d$ with an independent fair sign and $d=.25$. At $p\le .5$ let $b=p^{-2}$ and choose a satisfying
\[
 \tfrac12(a-d)^{-1/2}+\tfrac12(a+d)^{-1/2}=p.
\]
Integrating the survival functions to a common upper cutoff and sending the cutoff to infinity yields
\[
 C_p=a-b+\{2\sqrt b-\sqrt{a-d}-\sqrt{a+d}\}/p.
\]
Each marginal mean diverges. We used rationalized differences of square roots and checked the result separately by integrating on a fine grid of coupled observations.

[Simulations](../results/paired_learning/pareto.csv) used 256 repetitions for each of 12 combinations. At p = .01 the root mean squared error fell from .1252 for 400 observations to .0177 for 20,000. At p = .5 it fell from .0191 to .00246. There were no violations in 3,072 trials. At 20,000 and p = .01 the 95th percentile of absolute error was .0306, compared with a .1083 bound. These examples support the possibility of estimating a **change** even when the absolute risks are infinite. They are limited checks of the argument, with no claim of tight coverage.

## Reproduction

~~~sh
python -m unittest discover -s tests -p test_paired_learning.py
python -m experiments.paired_learning_checks
~~~
