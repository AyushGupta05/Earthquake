# Can any weighting of the neural forecasts recover the lower errors?

[Design](protocol-255.md) · [Earlier four-point check](hindsight.md) · [Forecast](grid-results.md) · [Reconstruction](../experiments/hull_replay.py) · [Comparison](../experiments/hull_audit.py) · [Tables](../results/hull)

**For the smaller STEAD and GEOFON fits, even a rule that knew the true magnitude of each recording and could pick different weights each time could not match the corrected forecast on high-magnitude MAE.** That holds at 1, 3 and 5 seconds. It also holds at 1 and 5 seconds in Chile. Increasing the GEOFON training budget retained the result at all three deadlines, with a substantially smaller gap. The historical GEOFON fits gave a different answer at 1 second.

The comparison helps separate two explanations. One is that the forecasting rule picks among the experts more effectively. The other is that it sometimes needs to **move beyond every expert's median**, even if the weights can change with every recording. It says nothing about how well a new backbone could do.

## Give the selector the true magnitude

Take the five distributions made by averaging the three neural seeds within each family. On each row let $[l_i,u_i]$ be the range of their lower medians. The lower median of any convex mixture lies in this interval. Below $l_i$ every CDF is below one half and at $u_i$ all are at least one half. The same interval contains every convex blend of the five point reports.

Give the selector every point in this interval, even when some are unattainable as mixture medians. Its best choice is the true magnitude clipped to the interval. This minimizes the error of **every** row simultaneously. If it loses on either MAE, no selector of this kind can match both. If it succeeds, we have only a hindsight result.

Each entry below is the difference in high-magnitude MAE, selector minus P248 in magnitude units. Positive entries rule out matching P248. For every comparison shown the selector wins on all-record MAE.

| Fits and catalogue | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| [Smaller GEOFON](../results/hull/pilot/geofon_interval.csv) | +.07828 | +.10599 | +.10187 |
| [Smaller Chile](../results/hull/pilot/chile_interval.csv) | +.01065 | −.04982 | +.07013 |
| [Smaller INSTANCE](../results/hull/pilot/instance_interval.csv) | −.08405 | −.11923 | −.14687 |
| [Smaller STEAD](../results/hull/pilot/stead_interval.csv) | +.18687 | +.14618 | +.15527 |
| [Smaller CWA](../results/hull/pilot/cwa_interval.csv) | −.10046 | −.09364 | −.07446 |
| [Full GEOFON](../results/hull/full/geofon_interval.csv) | +.02492 | +.01950 | +.03194 |
| [Historical GEOFON](../results/hull/archive/geofon_interval.csv) | −.01820 | +.04082 | +.03461 |
| [Historical Chile](../results/hull/archive/chile_interval.csv) | −.09532 | −.16681 | −.17181 |
| [Historical INSTANCE](../results/hull/archive/instance_interval.csv) | −.17941 | −.17974 | −.16481 |
| [Historical STEAD](../results/hull/archive/stead_interval.csv) | −.12986 | −.12972 | −.12838 |
| [Historical CWA](../results/hull/archive/cwa_interval.csv) | −.10860 | −.10403 | −.10076 |

On the smaller fits, clipping **P248** to the median range increased high MAE in all 15 comparisons. It also increased all-record MAE in 14, with the exception of Chile at 5 seconds. In STEAD, 83.0%, 77.9% and 77.0% of the high reports exceeded the upper endpoint. In CWA the corresponding proportions were 14.5%, 19.9% and 30.7%. These are conditional frequencies given the catalogue label. A deployed forecaster would not know that label.

### How far outside is necessary?

Write $d_i$ for the distance of the true magnitude to the interval. Widening the interval by $r$ on each end reduces its minimum loss to $(d_i-r)_+$. For a target MAE $m$ on a set of size n, sort the distances from largest to smallest. The minimum required widening is
\[
 \max\left\{0,\ \max_{1\le k\le n}\frac{\sum_{j=1}^k d_{(j)}-nm}{k}\right\}.
\]
The sum of positive parts is the largest prefix sum after subtracting r from each distance, allowing the empty prefix. Take the larger required widening for the two MAEs. In smaller STEAD the values are .2134, .1746 and .1823. Full GEOFON needs only .0252, .0198 and .0329. These are necessary allowances for an oracle and are unsuitable as recommended shifts.

Including a sixth point from 15 ordinary networks preserves all 8 smaller and 3 full GEOFON separations. The verdict also holds for the stored float32 medians. We use double precision for the interpolated medians of the saved histograms. Saving point reports in float32 moved the differences and radii by less than .000001 on these fits.

## Give the blender weights and shifts by outer fold

A second test learns coefficients **on the test labels**, constant within each of five outer folds, and minimizes the larger excess MAE in magnitude units. It can use all five family medians and the equal-pool median. The coefficients are nonnegative and sum to one in each fold. Allowing an additional free additive offset per fold still left the best maximum excess strictly positive in all 15 smaller comparisons. The smallest verified lower bound was .00388 or more. All three full GEOFON comparisons and all three historical GEOFON comparisons also gave positive lower bounds. In [historical Chile](../results/hull/archive/chile_ledger.csv) this held only at 1 second. At 3 and 5 seconds even a blend without an intercept could beat both MAEs by at least .00047 and .00092 respectively. These are very small margins, with 103 high recordings from eight sequences. On [historical INSTANCE](../results/hull/archive/instance_ledger.csv), every fold-specific blend without offsets missed in all three comparisons, by at least .00097. Allowing a separate offset for each fold let the blender beat both MAEs at each deadline. In [historical STEAD](../results/hull/archive/stead_ledger.csv), adding offsets still left positive lower bounds of .00191, .00131 and .00096. An oracle allowed to choose separately for every record had room to beat P248 on both errors in all three comparisons.

In [historical CWA](../results/hull/archive/cwa_ledger.csv), without offsets the lower bounds were .00744, .00664 and .00703. With offsets a feasible blend beat both errors by .00118, .00051 and .00044 or more. Only .61–.64% of high reports in this panel exceeded the five-family upper endpoint. Across all 15 historical comparisons the row-wise oracle was ruled out in **two**, the blender without shifts in **13**, and the blender with shifts in **seven**. The broad separation on smaller retrainings weakens substantially here.

Add both the 15-ordinary-network median and the ordinary fitted correction to this second comparison. The blender still loses in **14 of 15** smaller comparisons and all three full GEOFON comparisons. In [one-second CWA](../results/hull/pilot/cwa_ledger.csv), a feasible blend beats P248 on both by about .0011. The [previous comparison](hindsight.md) gives the blender different options, including intermediate steps from P248's own construction. Those can be much stronger.

Each ledger comes with achieved weights, supporting hyperplanes and a verification file. The [fold-specific solver](protocol-118.md) uses a lower bound and a feasible upper bound. Replaying the saved weights and signs checked both bounds. Adding P248 to the menu always allowed the blender at least to match P248. These are numerical comparisons on reused data. They neither establish generalization nor identify a unique causal mechanism.

## Reproduction

Use the [same prepared inputs](grid-run.md) and P248 outputs, with Python on the study path. For historical fits first reconstruct all five families from the exact waveform prefixes. Supply the original study and checkpoint directories as the first two arguments. Run one or more catalogue names at a time. For example

~~~sh
python -m experiments.hull_replay "$study" "$EEW_WEIGHTS" geofon --device mps --check-only
python -m experiments.hull_replay "$study" "$EEW_WEIGHTS" geofon --device mps
python -m experiments.hull_audit --scale archive geofon
python -m experiments.hull_audit --scale pilot geofon chile instance stead cwa
python -m experiments.hull_audit --scale full geofon
~~~

Reconstruction checks the original mixture, pool and a separate family median on the same inputs. The original full-window model outputs cannot replace these prefix forecasts. Historical runs use the [receipts](../results/hull/inputs) produced with the original device and precision. Exact hashes need not agree on other hardware. Individual forecasts remain local.
