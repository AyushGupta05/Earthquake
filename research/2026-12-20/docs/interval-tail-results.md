# How much can the worst errors change with the labels?

[Plan saved before scoring](https://github.com/AyushGupta05/Earthquake/blob/39ce65d9bef4578227e740a86b66cd7564dae061/research/2026-12-20/docs/protocol-256.md) · [Derivation](interval-tail.md) · [Further theory](label-spectra.md) · [Main MAEs](grid-results.md) · [Tables](../results/interval_tail)

**A shared label makes a large difference.** Allow ±.05 magnitude per recording. On the smaller fits P248 kept the mean of the worst errors no higher than the equal pool in **12 of 15** comparisons. Letting the two forecasts see different labels in that same interval would certify just **2 of 15**. On the historical models the corresponding counts were **3** and **0**. These results concern **upper residual tails**, separate from both primary MAEs.

For each deadline, take every tail size between 1% and 5%, evaluate the two largest-fraction means on the same underlying data and maximize their difference. Each forecast can have different recordings in its worst fraction. We allow the shared label to vary adversarially within an interval. We also test every mixture between equal mass per recording and equal mass per earthquake sequence, uniform within a sequence. Each observation's label can move separately. A pass therefore covers the narrower case where all stations share a magnitude. A miss under independent row movements need not apply in that narrower case.

## Original five catalogues

Each cell counts the comparisons out of 15 in which the worst change was nonpositive. The last column requires this separately against both forecasts.

| Fits | Label radius | Weights | Three mixtures | Equal pool | Both |
|---|---|---|---:|---:|---:|
| Smaller | 0 | Recordings | 15 | 15 | 15 |
| Smaller | Half step | Recordings | 14 | 12 | 12 |
| Smaller | .05 | Recordings | 14 | 12 | 12 |
| Smaller | 0 | All mixtures | 14 | 11 | 10 |
| Smaller | Half step | All mixtures | 12 | 9 | 8 |
| Smaller | .05 | All mixtures | 10 | 8 | 6 |
| Historical | 0 | Recordings | 15 | 5 | 5 |
| Historical | Half step | Recordings | 12 | 5 | 5 |
| Historical | .05 | Recordings | 12 | 3 | 3 |
| Historical | 0 | All mixtures | 11 | 3 | 3 |
| Historical | Half step | All mixtures | 9 | 3 | 3 |
| Historical | .05 | All mixtures | 4 | 3 | 3 |

Half step uses the coarsest common grid observed within .000002 magnitude in that evaluation catalogue. The radius is .05 for INSTANCE, .005 for STEAD and CWA, .0005 for Chile, and **zero** for GEOFON, which did not have one of the three tested grids. This is an evaluation sensitivity, unrelated to the use of calibration labels inside the method. The constant .05 stress applies to all five. At a constant .005, the number passing against both stayed equal to the unperturbed count in each row of the comparison by fit and weighting scheme.

At the half step all three smaller misses with recording weights were on [INSTANCE](../results/interval_tail/pilot/instance.csv). The largest increases against the pool were .00566, .00944 and .00886. On historical models every mixture of the two weighting schemes passed against both references with .05 uncertainty only for [GEOFON](../results/interval_tail/archive/geofon.csv). Mixed weights can matter even within one catalogue. In [historical CWA](../results/interval_tail/archive/cwa.csv) at one second and .05 uncertainty the largest deterioration against the three mixtures was .03792 at a 5% tail and a sequence share of about .715.

## Two estimates outside those counts

Numbers below give the **largest increase** in mean absolute residual in the worst 1–5%, in magnitude units, allowing all weight mixtures and .05 label movement. Negative numbers favor P248.

| Fits | Reference | 1 s | 3 s | 5 s |
|---|---|---:|---:|---:|
| [Full GEOFON](../results/interval_tail/full/geofon.csv) | Three mixtures | −.07696 | −.10022 | −.09661 |
| Full GEOFON | Equal pool | −.06079 | −.07727 | −.07734 |
| [Earlier USGS](../results/interval_tail/earlier/earlier.csv) | Three mixtures | −.00745 | −.02818 | +.04430 |
| Earlier USGS | Equal pool | +.04643 | +.03705 | +.11511 |

On full GEOFON, giving the two forecasts separate labels instead would give +.01465, +.00336 and +.00121 against the pool, reversing all three signs. On earlier USGS the [ordinary and M6+ errors improved](earlier.md), but the original worst-error comparison already failed against the pool without moving any labels. The sensitivity results cannot rescue it.

## Numerical checks

The [independent comparison](../experiments/interval_tail_checks.py) ran [4,096 cases](../results/interval_tail/checks.csv). The largest discrepancy was $2.59\times10^{-13}$ or less. In 512 cases we compared against a linear program at each reference knot and extra midpoints. The LP permits different labels on the mass selected for the candidate tail and the unselected mass. It does not impose the single-label solution in advance. In 256 small integer cases we evaluated all 4,141 integer label vectors across the cases, sufficient because an optimal threshold and the corresponding projected endpoints can be integers. No corner-only miss occurred in those 256 cases. The [three-row counterexample](interval-tail.md#a-finite-set-of-s) deliberately tests this failure separately.

On a [synthetic million-row timing case](../results/interval_tail/timings.csv) the two-population calculation with pruning took about 1.18 seconds on this Mac, retaining 72,346 rows and aggregating the remainder at zero with unchanged total mass. This is a single timing with other work running. It includes reconstruction of a maximizing scenario. It excludes waveform inference. On all 456 earthquake comparisons above, independently integrating the returned witnesses on uncompressed recordings gave errors below $1.3\times10^{-11}$. The supplied tables include the maximizing mixture, tail size, threshold, realized two risks, numerical errors and compute time. They exclude individual labels and forecasts.

## Reproduction

Use the [prepared forecasts](grid-run.md) and [earlier outputs](earlier.md) with one BLAS thread. A C++17 compiler is required.

~~~sh
python -m experiments.interval_tail
python -m experiments.interval_tail_checks
python -m experiments.interval_tail_audit --scale pilot geofon chile instance stead cwa
python -m experiments.interval_tail_audit --scale archive geofon chile instance stead cwa
python -m experiments.interval_tail_audit --scale full geofon
python -m experiments.interval_tail_audit --scale earlier earlier
~~~

The [input reader](../experiments/label_panels.py) checks the labels, event identities and the previous matched MAE differences. Reproduction requires the private forecasts. The simulations and compiled algorithm can run without them. [USGS explains](https://www.usgs.gov/faqs/why-do-usgs-earthquake-magnitudes-differ-those-published-other-agencies) why reported magnitudes can differ between agencies. The chosen intervals describe sensitivity to small changes and carry no probabilistic interpretation.
