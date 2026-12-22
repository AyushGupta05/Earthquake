# How often does increasing the cost of a large miss lower the prediction?

[Plan](protocol-236.md) · [Proposed size limits and line theorem](regret-reversals.md) · [Implementation](../experiments/ordered_regret.cpp) · [Repair](repair-results.md)

In one three-second STEAD example the report fell from **5.0000 to 4.5784** as the relative price on labels of at least 5 went from 192 to 256. This occurred when minimizing the sum of the two largest regrets among five different neural predictions, after normalizing each law by total price weight. The effect appeared in every catalogue, typically for fewer than 1% of the evaluated inputs.

## Real signals

Use one test station prefix, one deadline and the five different P67 head distributions, each an average across its three seeds. Treat the distribution as mass at the centers of the magnitude bins. In a separate check replace these five distributions by five equally spaced mixtures of just the first and last. No true label enters the optimization or the reversal counts. These are changes in a **menu** of decisions for the same signal, as distinct from updates when more seconds of a waveform arrive.

We used 2,048 randomly selected positions for each of five outer folds and three deadlines, giving 30,720 input menus per catalogue. At a fixed high threshold we compared adjacent reports for 17 price ratios from 1 to 256. The table gives **affected menus / count of decreases / largest decrease**. A decrease must exceed $10^{-7}$ magnitude. One menu can have several. The two columns use either the original weighted losses or each law's loss divided by its total weight.

| Small retraining | High threshold | Raw | Normalized |
|---|---:|---:|---:|
| [GEOFON](../results/ordered_regret/pilot/geofon.csv) | 7 | 116 / 194 / .0752 | 113 / 180 / .1000 |
| [Chile](../results/ordered_regret/pilot/chile.csv) | 6 | 101 / 324 / .1623 | 135 / 370 / .1000 |
| [INSTANCE](../results/ordered_regret/pilot/instance.csv) | 5 | 354 / 855 / .2914 | 506 / 1,062 / .3904 |
| [STEAD](../results/ordered_regret/pilot/stead.csv) | 5 | 165 / 532 / .1455 | 209 / 599 / .4216 |
| [Taiwan CWA](../results/ordered_regret/pilot/cwa.csv) | 5 | 107 / 177 / .2068 | 99 / 135 / .1000 |
| All five | | 843 / 2,082 / .2914 | 1,062 / 2,346 / .4216 |
| [Full GEOFON fits](../results/ordered_regret/full/geofon.csv), separate | 7 | 114 / 178 / .0635 | 135 / 202 / .0899 |

Among 2,457,600 adjacent comparisons per column on the smaller fits, decreases larger than .01 occurred **559** and **839** times. They affected 457 and 704 menus. Using the other 12 high cutoffs on a half-unit grid from 1 to 7 added 29,491,200 comparisons per column. There were 25,475 and 23,511 decreases including 5,345 and 6,727 above .01. The largest raw drop was .54946 on a five-second STEAD signal with a cutoff of 2.5. Multiple prices, thresholds and signals can reflect the same earthquake.

**Controls.** There were zero decreases above tolerance under either the maximum or the sum of all five regrets, for both sets of laws. There were also zero using the worst two of the five mixtures on one line. This includes the alternate cutoffs and full GEOFON tests. [P235](regret-results.md) works along a single line and uses the maximum over its endpoints.

## Numerical checks

For each combination of catalogue, fold, time, cutoff, source, normalization and method, we independently solved both problems at the positions giving the largest drop, including when below tolerance. We enumerated all crossings and knots. The largest absolute distance from an optimal interval was under $8\times10^{-12}$ magnitude, and the largest positive objective discrepancy under $1.41\times10^{-11}$ in bin units.

* [2,048 discrete examples](../results/ordered_regret/checks.csv) tested five unconstrained laws and five mixtures, ties and changes in price. Maximum absolute objective disagreement was below $8.82\times10^{-13}$. Raw and normalized worst-two decisions went backwards by more than $10^{-7}$ of the interval in 65 and 70 trials. On a line we saw no such change, including the separate checks with arbitrary decreasing rank weights and intermediate exponents.
* In [1,080 sharpness examples](../results/ordered_regret/sharp.csv) the difference between predicted movement and the minimum drop across all optimizer pairs was at most $5.49\times10^{-8}$ of the range. The largest observed fractions for k equal to two, three and seven were .49875, .99750 and .99784. Tiny slopes near indifference make the examples sensitive to numerical precision. They should not be interpreted as typical sizes in actual waveforms.

## Reproduce

The real study requires the [P67 caches](fresh.md) and a C++17 compiler. The numerical study can run without waveforms.

~~~sh
python -m experiments.ordered_regret
python -m experiments.ordered_regret_checks --trials 2048
python -m experiments.ordered_regret_audit geofon chile instance stead cwa --scale pilot
python -m experiments.ordered_regret_audit geofon --scale full
~~~
