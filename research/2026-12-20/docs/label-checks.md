# Can the worst-case split actually be removed?

[Plan and theorem statement saved before testing](https://github.com/AyushGupta05/Earthquake/blob/cb305988715f9d4162618815717337dbc9f98b26/research/2026-12-20/docs/protocol-258.md) · [Classification](label-spectra.md) · [Quantitative bound and finite algorithm](label-gap.md) · [Code](../experiments/label_spectrum.py) · [Results](../results/label_spectrum)

The [one-uncertain-row example](label-spectra.md#a-counterexample-with-one-uncertain-row) changed from **−.01 to +.04**. We evaluated every possible deterministic label in the interval by checking rank changes. The finite program then computed the best randomized label for the average of the 1% and 5% tail means. It attained +.04 and direct ranking gave the same answer. Putting .001 or .002 of the .004 mass at 6 and the rest at zero both work. This is a constructed reversal, separate from the earthquake scores.

## Replace each random label in turn

In [2,048 problems](../results/label_spectrum/replace.csv) we started with three possible labels per observation and replaced them sequentially. At each replacement we kept the current remaining atoms fixed. For a deterministic label v, both reports can change rank whenever their loss at v equals a fixed atom's loss. Between such labels and the reports, the paired spectral difference is monotone or flat. When the two losses move in the same direction, they use the same increment in their shared directional coordinate. When they move in opposite directions the monotonicity is immediate. It suffices to check endpoints, reports and these rank changes. The solver uses integrated layers, and we check the chosen labels by sorting the resulting atom losses directly.

| Spectrum | Problems | Individual replacements | Choices outside the three original labels |
|---|---:|---:|---:|
| Ordinary mean | 410 | 1,846 | 447 |
| Linear decreasing | 410 | 1,787 | 184 |
| Exponential | 410 | 1,859 | 183 |
| Single tail mean | 409 | 1,812 | 267 |
| Truncated linear | 409 | 1,852 | 186 |

All 9,156 replacements avoided a deterioration greater than numerical rounding. The largest check discrepancy was below $1.8\times10^{-15}$. Outcomes included absolute error, asymmetric costs and distinct nonlinear transformations in the two directions. In 1,267 replacements the chosen value was outside the original three-point support, while still inside the allowed interval. This count includes ties. Testing just the finite support would be a different question.

A separate [arbitrary-menu check](../results/label_spectrum/menus.csv) gave three unrestricted pairs of losses to each of two to four rows. With exponential weights the random assignments never beat the best deterministic assignment in 512 problems and 21,024 total deterministic assignments enumerated.

## Optimize a split directly

The [single-row program](../results/label_spectrum/allocation.csv) searches all labels in a continuous interval and all conditional probabilities when the spectrum is a finite combination of tail means. It compares the resulting optimum against deterministic labels, the sharp matching bound and five unrelated randomizations per problem. In the 256 smallest cases it also enumerated all 2,854 ordered allocations across their finite grids and scored the resulting pairs directly.

| Tail levels | Problems | Splitting improved the maximum by more than $10^{-8}$ | Largest increase |
|---:|---:|---:|---:|
| 1 | 683 | 0 | < $10^{-15}$ |
| 2 | 170 | 0 | < $10^{-15}$ |
| 4 | 1,195 | 7 | .005174 |

The largest check error was below $7.2\times10^{-15}$. The sizes of the rows and the other losses differ across these experiments. The counts are algorithm checks. In particular, failing to draw a two-level counterexample at random is perfectly compatible with the explicit reversal above.

## Why each condition matters

Two [constructed smooth weights](../results/label_spectrum/examples.csv) break different parts of the theorem. Here H denotes the integral of the weight.

* For $H(t)=(2t-t^2/2-t^4/4)/1.25$ the weight is log-concave, but the density of its drops is log-convex near zero. The first construction in the proof produced an increase of .00022150.
* For $H(t)=(t+(1-e^{-4t})/4)/(1+(1-e^{-4})/4)$ the drop density is log-linear, but the weight is strictly log-convex. The plateau construction gave an increase of .00192951.

The first test with the 1% and 5% mixture achieved the entire positive variation available after removing the deterministic gain. In the second construction with only .0001 weight on the 5% tail, a split with .000001 upper mass achieved a fraction .99975 of the available variation. The absolute gain was only about .000008. This illustrates why the [sharp relative bound](label-gap.md) needs to be read with its denominator.

The [squared error example](interval-tail.md#which-outcomes-admit-this-simplification) also changed from $10/3$ to $11/3$ in the regression test. Its exact calculation is in the proof. None of these finite checks proves the classification. Both the theory and the relevance of these adversaries to real label uncertainty require independent review.

## Reproduce

~~~sh
python -m experiments.label_spectrum_checks
python -m unittest discover -s tests -p 'test_label_spectrum*.py'
~~~

Only NumPy and pandas are needed for the simulation. The [generation code](../experiments/label_spectrum_checks.py) specifies the seeds and uses the same examples in all reruns.
