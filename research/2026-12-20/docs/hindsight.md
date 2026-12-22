# How well could a blend do if it already knew the answers?

[Plan deposited before the optimization](https://github.com/AyushGupta05/Earthquake/blob/d9a4fb717e8b4655f13873b30ec6bed8170e7432/research/2026-12-20/docs/protocol-254.md) · [P248](grid-results.md) · [Earlier USGS](earlier.md) · [Continuous search](shortfall-library.md) · [Results](../results/blend_audit)

**No fixed convex blend of the four baseline point forecasts matched P248 on both primary MAEs in any of the 15 smaller retraining comparisons.** The same held at all three deadlines on the earlier USGS sample. We even allowed the blend to know all the test labels. The closest it came on the five catalogues was in one-second CWA, still 2.74% worse on at least one error.

**The attribution changes when we add the method's own simpler components.** A fixed blend of this expanded set beat P248 on both errors in eight of the 15 comparisons and at one deadline on the earlier USGS data. In seven of the original 15, a single unblended member already achieved this. The evidence is stronger for the family of corrections than for the particular way we kept or discarded parts of the correction.

## What counts as a blend?

An action uses the same nonnegative coefficients summing to one on every recording of a catalogue and deadline. The base set consists of the original three mixtures, the heterogeneous equal pool, the 15 ordinary mixtures and the three distance-supervised equivariant networks. These are four **point forecasts**. An [earlier P58 analysis](blend-results.md) allowed offsets and separate weights by fold. This study uses different candidates, normalized losses and a new shortfall comparison. The expanded set adds P248's corrected ordinary median, unprotected report and rounded quarter step. The comparison does not cover pooling arbitrary probabilities before computing medians, using other networks, using different coefficients by fold, or learning the coefficients from the signal.

The oracle minimizes the larger of two **percentage changes relative to P248**, one for all-record MAE, one for MAE above the magnitude cutoff. The optimization runs separately per cell. A positive optimum means that *any* allowed blend increases at least one error by at least that amount. A negative feasible value means we have one blend that reduces both. These are numerical statements about the issued forecasts and labels. Sampling uncertainty and test-set reuse remain.

| Catalogue | 1 s base / expanded | 3 s | 5 s |
|---|---:|---:|---:|
| [GEOFON](../results/blend_audit/geofon_primary.csv) | +11.440 / −.814 | +15.667 / −.609 | +15.919 / −.397 |
| [Chile](../results/blend_audit/chile_primary.csv) | +8.018 / −.117 | +8.885 / +.127 | +22.712 / −.702 |
| [INSTANCE](../results/blend_audit/instance_primary.csv) | +7.665 / +.209 | +8.222 / +.242 | +8.322 / +.544 |
| [STEAD](../results/blend_audit/stead_primary.csv) | +43.111 / +.0035 | +47.812 / +.0033 | +47.814 / +.0011 |
| [CWA](../results/blend_audit/cwa_primary.csv) | +2.741 / −1.621 | +3.646 / −1.150 | +6.197 / −1.335 |
| [Earlier USGS](../results/blend_audit/earlier_primary.csv) | +2.500 / −.513 | +3.841 / +.242 | +4.433 / +.098 |

Values show achieved percentages, within .0002 percentage points of the respective lower bounds before display rounding. All signs were resolved numerically. The expanded STEAD differences are exceptionally small. For example, the best five-second blend there placed about 99% on the unprotected action. It essentially reproduces P248's two errors. These results exclude the historical fits.

## Let the blend change with the tail

Consider the average of the worst p fraction of absolute errors for **every p from 1% to 5%**. At each p, give the blend the test labels and allow a separate choice of the best coefficients. Also allow the recording distribution to vary continuously between recording weights and equal mass per earthquake sequence, uniform inside each sequence. Both forecasts are compared with the same weights. Test whether P248 is ever worse. A single violation fails the test.

| Evaluation, out of 15 | Base, P248 passes | Expanded, P248 passes |
|---|---:|---:|
| Recording weights, all p | **15** | 0 |
| All weight mixtures, all p | **10** | 0 |

On the [earlier USGS sample](../results/blend_audit/earlier_summary.csv) both columns gave **0 of 3** passes with either weighting rule. Even a single base forecast exposed an increase. For every one of the 18 cells some single expanded action exposed an increase at recording weights. This is a different comparison from a single action winning both primary MAEs.

The five mixed-weight misses against the base set on the smaller retraining are below. Each interval bounds the maximum shortfall increase in magnitude units. The last columns give one realizing scenario for the lower endpoint. The share is the fraction on the equal-sequence law.

| Miss | Lower | Upper | Tail size | Sequence share |
|---|---:|---:|---:|---:|
| [CWA 1 s](../results/blend_audit/cwa_summary.csv) | .00658 | .00759 | .05 | .492 |
| CWA 3 s | .00962 | .01063 | .05 | 1 |
| CWA 5 s | .01208 | .01309 | .05 | .632 |
| [INSTANCE 1 s](../results/blend_audit/instance_summary.csv) | .00385 | .00486 | .01134 | 1 |
| [STEAD 5 s](../results/blend_audit/stead_summary.csv) | .00878 | .00979 | .01 | 1 |

For CWA at five seconds, even the **upper** bound on deterioration at the two pure distributions and two endpoint fractions was .00995 or less. An interior mixture had an attained deterioration above .01207. For INSTANCE at one second the strongest observed gap involved an interior tail fraction. Testing only the four corners understated the maximum by over .001 in three of 15 base comparisons. It did not change their pass counts.

## Optimization checks

The [small optimizer](../experiments/blend_bound.py) works with residual vectors of the constituent forecasts. At any blend, take the signs of its residuals. Average the signed constituent residuals under the selected weights. This produces a valid linear lower bound on absolute risk at every blend, tight at the current one. For expected shortfall, first allocate the largest possible mass to the largest errors up to the allowed capacities, splitting the last tie as needed. This again gives a tight lower bound. Use both normalized cuts at once in the two-MAE problem.

At each iteration minimize an upper bound on all accumulated linear forms over the simplex. The best actual blend is an upper bound on the unknown optimum. Any convex combination of the linear forms gives a valid lower bound by taking its smallest coordinate. We use the normalized nonnegative part of the dual solution for this purpose. Each residual oracle also discards rows that cannot be in a worst tail. For each row its possible blended residual lies between the smallest and largest signed residuals. If its largest absolute endpoint is below the smaller of the two populations' upper 5% quantiles of the **minimum** possible absolute residual, it cannot contribute. We enlarge the tail slightly before pruning.

The [audit](../experiments/blend_audit.py) retained **508 of 494,994** distinct candidate scenarios across the 18 comparisons. At each retained point it solved the two separate blend problems. The 1,016 solves took 7,627 iterations. The largest attained inner gap was below .000002. Adding the worst permitted chord error gave an outer width below .001003. Each signed interval uses the strongest achieved lower witness, including the best individual action found independently by the [reference-side calculation](paired-shortfall.md). All individual comparisons agreed within their chord allowances. Some displayed numerical gaps in the raw outputs are slightly negative, down to $-1.7\times10^{-14}$, from evaluating the same optimum two ways.

The [tests](../tests/test_blend_audit.py) include 96 comparisons of each objective to direct full linear programs. After the experiment, recomputing all 36 primary blends and all 72 worst-gap witnesses from the saved weights and original estimates recovered the reported values to better than $10^{-11}$. This is a numerical audit of finite-sample optimizations. No efficacy claim for an oracle on future labels is intended.

## Reproduce

Obtain the matched pilot archives from [P251](grid-run.md) and the verified issued predictions from [P252](earlier.md). The code checks the recorded hashes of the original inputs and predictions. The local run used a separate work folder called .cache/serve-check. With the default P251 work folder specify the grid path as follows.

~~~sh
python -m unittest discover -s tests -p test_blend_audit.py
python -m experiments.blend_audit geofon chile instance stead cwa earlier \
  --grid-path .cache/reproduction/grid/pilot/matched/geofon-chile-instance-stead-cwa
~~~

The primary and summary files contain the witnesses. The single files give the P240 controls, and the queries files preserve every requested p and mixture with both optimization bounds. All weights are retrospective diagnostics.
