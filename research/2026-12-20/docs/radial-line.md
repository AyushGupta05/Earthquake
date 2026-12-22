# Which parts of the fitted step matter?

[Plan before fitting](https://github.com/AyushGupta05/Earthquake/blob/50f4463b7ede6ed2efd53d5c895f8d4e5901fbc4/research/2026-12-20/docs/protocol-265.md) · [Rules](../experiments/step_policy.py) · [Replay](../experiments/radial_line.py) · [All paired results](../results/radial_line)

A simpler fit keeps the entire pass count. Use [the same rounded quarter step and high-cost proposal](radial-fit.md), protect the below-threshold records, allow each sequence's weight to vary by a factor of 1.25, and take the reported magnitudes literally. This is **nominal** below. The label uncertainty calculation has very little incremental benefit here.

## Evidence

We tested 23 rules on 165 assignments, or 3,795 decisions. Every P264_direct coefficient and forecast matched the earlier run. On the 75 smaller and 75 historical assignments, switching from the central probability bound to the recorded labels changed the fitted coefficient by .00443 and .00379 on average in absolute value. Allowing every label inside the hard interval instead moved it by .00692 and .00363. Giving each station a separate uncertain label moved it by .00108 and .00061. All three alternatives still passed all 30 comparisons.

Removing the sequence stress moved the coefficient by .03600 on the smaller retraining and **.25303** on the historical bank. The mean historical step grew from .323 to .576. It improved the average high result, but overall MAE rose by .000043 against the equal pool in Chile at 3 seconds. Even the factor 1.10 missed by .000003. Allowing more variation than 1.25 kept every comparison at the expense of smaller average high gains. We have no independent estimate of an optimal multiplier.

Starting at the **unrounded** quarter step instead lost historical INSTANCE at 1 and 3 seconds against the equal pool. Starting at the equal pool itself passed just eight historical comparisons. Even when a scalar coefficient hardly changes, rounding can decide a close comparison. Protecting overall in place of the below-threshold MAE lost Taiwan at 1 and 3 seconds. Those losses in overall MAE were .000032 and .000069 respectively.

## All 23 rules

Passes require nonincreasing overall MAE and lower high-magnitude MAE against **both** the three-network mixture and the 15-network pool. Percentages are equal-cell means against the three-network mixture, counted separately in each 15-cell panel. A negative value is better. Columns use the unrounded errors before averaging. Both panels reuse the same records.

| Rule | Smaller passes | Overall | High | Historical passes | Overall | High |
|---|---:|---:|---:|---:|---:|---:|
| P264_direct | 15 | -5.24% | -39.60% | 15 | -3.15% | -17.93% |
| nominal | 15 | -5.24% | -39.68% | 15 | -3.15% | -18.00% |
| hard | 15 | -5.24% | -39.48% | 15 | -3.16% | -17.87% |
| equal | 15 | -5.28% | -40.07% | 14 | -3.13% | -21.89% |
| equal_nominal | 15 | -5.28% | -40.13% | 14 | -3.13% | -21.96% |
| equal_hard | 15 | -5.27% | -39.99% | 14 | -3.14% | -21.76% |
| gamma110 | 15 | -5.27% | -39.91% | 14 | -3.16% | -20.48% |
| gamma150 | 15 | -5.17% | -38.95% | 15 | -3.16% | -16.56% |
| gamma200 | 15 | -4.82% | -35.55% | 15 | -3.07% | -15.04% |
| separate | 15 | -5.24% | -39.60% | 15 | -3.15% | -17.92% |
| all | 15 | -5.31% | -40.21% | 13 | -3.15% | -18.51% |
| nominal_all | 15 | -5.33% | -40.43% | 11 | -3.10% | -22.24% |
| from_pool | 14 | -5.28% | -40.11% | 8 | -3.04% | -17.59% |
| from_raw | 15 | -5.24% | -39.60% | 13 | -3.06% | -18.00% |
| from_rounded | 14 | -5.28% | -40.11% | 11 | -3.13% | -17.61% |
| from_eighth | 14 | -5.26% | -39.82% | 15 | -3.15% | -17.71% |
| from_half | 15 | -5.22% | -39.45% | 14 | -3.16% | -20.07% |
| from_prior | 15 | -5.39% | -35.45% | 15 | -3.16% | -17.74% |
| start | 15 | -2.90% | -16.68% | 15 | -2.56% | -12.97% |
| proposal | 15 | -5.48% | -42.31% | 8 | -2.82% | -26.51% |
| mid | 15 | -4.84% | -30.46% | 11 | -2.85% | -20.64% |
| least_squares | 15 | -5.40% | -39.13% | 14 | -3.10% | -19.25% |
| absolute | 15 | -5.24% | -39.66% | 13 | -3.16% | -20.21% |

For the exact settings see the [plan](protocol-265.md) and [rule definitions](../experiments/step_policy.py). Equal removes the sequence stress while retaining the label bound unless a suffix specifies otherwise. Nominal_all removes both forms of uncertainty and protects overall. From_prior starts at P248. From_rounded rounds the pool itself. Start stops at the rounded quarter step. Proposal always takes the whole step. Mid takes half of what remains.

## Why keep any fit?

Compared **directly** with stopping at the rounded quarter step, P264_direct improved both errors in 14 smaller and six historical comparisons. It reduced high MAE in the remaining smaller comparison, Chile at 1 second, but increased overall MAE by .001049. In the historical panel eight forecasts were identical across all records. The historical mean coefficient by catalogue was 1 for GEOFON, .610 for Chile, .003 for STEAD and zero for INSTANCE and Taiwan.

Taking the entire proposal was even better than P264_direct on both metrics in 12 smaller comparisons and matched within $1.4\times10^{-17}$ on every recording of the other three. It also improved both metrics in all three full-size GEOFON comparisons. However, the whole proposal passed against both neural references in just eight historical comparisons. The fitted step trades away some potential gain for a more consistent result across model banks.

The two reference tests are easier than the [matched boosted trees](tree-reference.md). These are follow-up comparisons on familiar samples. Differences of a few hundredths of a percentage point do not establish a practically useful advantage. The [full GEOFON table](../results/radial_line/full/geofon_scores.csv) is a separate partial panel. For every alternative the tables include paired changes against P264_direct, below-threshold MAE, movement, label stress and the upper-residual check. The nominal rule and P264_direct also tie on passes under the hard label stress, at 15 smaller and 11 historical, and when adding the 1–5% upper-residual condition, at 12 and four.

~~~sh
for scale in pilot archive
do
  python -m experiments.radial_line geofon chile instance stead cwa --scale "$scale"
done
python -m experiments.radial_line geofon --scale full
~~~
