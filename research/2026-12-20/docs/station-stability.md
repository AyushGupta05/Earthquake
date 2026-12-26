# Does a batch comparison survive one-station inference?

[Single-record plan](protocol-275.md) · [Refit plan](protocol-276.md) · [Earlier numerical test](stability.md) · [Larger-fit comparison](decision-scale-results.md) · [Reproduction](decision-release.md)

**P248 still missed the Chile pool at one second.** The increase in overall MAE was 0.00002175 for batched inputs, 0.00001954 for single-record inputs passed through the original correction and 0.00000983 after refitting on single-record inputs. The high MAE fell in all three. The previously specified quarter step with the exceedance feature omitted passed both criteria at each deadline in both larger catalogues. The ordinary quarter step already did the same. Both lost two of three Chile comparisons under deletion of one sequence. The experiment isolates an implementation problem. Its remedies have no standing as new finalists in the [decision study](decision-protocol.md).

## What was replayed?

The same network states were used throughout. Predict each prefix independently on one CPU thread, passing the waveform, amplitude conversions, available station predictors and deadline to the fitted 15-network model. Preserve the five three-network histograms as float32. Include **every** assigned calibration and test prefix. Each saved chunk has at most 2,048 rows, a role hash, a source identity and an output hash. The first record in each chunk was also run through the original station entry point. Maximum absolute difference at these checks was zero.

| Catalogue | Calibration prefixes | Test prefixes | Total | Verified chunks |
|---|---:|---:|---:|---:|
| [GEOFON](../results/solo_prefix/full/geofon.csv) | 93,054 | 93,060 | 186,114 | 99 |
| [Chile](../results/solo_prefix/full/chile.csv) | 360,000 | 1,516,998 | 1,876,998 | 924 |

Counts include repeated calibration roles and three deadlines. Each test recording occurs once per deadline. We verified all 1,023 chunks against their assignment and source fingerprints. The comparisons separate three operations.

1. **Batch** uses the original batched forecasts and calibration fits. The original P251 test vectors reproduced exactly on the five pilots and both larger catalogues. The earlier fitted scalar coefficients also matched.
2. **Fixed** keeps each batch correction and evaluates it using single-record CPU inputs. The references use their own CPU inputs. This includes any differences from device, batch shape and arithmetic together.
3. **Refit** uses single-record CPU inputs for both calibration and test. Small changes to tree fitting or the chosen coefficient can affect many records. All waveform weights stay fixed.

The four treatments of residual-tree coordinate 8 are original, direct integration of the upper bins in float64, resolution at 32 float32 epsilons with shifted clipping, and omission. Each refit includes every calibration step. Every observed prefix and deadline remains in the primary evaluation. We tested six pre-existing outputs per treatment, including the ordinary and high endpoints and two one-coefficient rules. This check covers A's family. There is no full single-record refit of B.

## How much did the issued magnitude move?

For **fixed** fits only, each table cell shows the largest absolute change relative to batch and the number of test recording and deadline pairs with absolute change **greater than 0.001**. Totals are over 93,060 GEOFON and 1,516,998 Chile predictions per method.

| Rule | GEOFON max / count | Chile max / count |
|---|---:|---:|
| Original mixture | 0.00000143 / 0 | 0.00000811 / 0 |
| Equal pool | 0.00000048 / 0 | 0.084119 / 5 |
| P248 | 0.023946 / 7 | 0.097604 / 184,327 |
| Quarter step | 0.006414 / 7 | 0.097000 / 118,072 |
| Quarter step, direct | 0.006414 / 7 | 0.097000 / 110,899 |
| Quarter step, resolution floor | 0.006414 / 7 | 0.099000 / 313 |
| **Quarter step, omission** | **0.00003418 / 0** | **0.099000 / 61** |
| P248, omission | 0.00003649 / 0 | 0.098882 / 34 |

In Chile the first differing split within at least one fitted tree involved the original exceedance feature on 433,086 test prefixes. Some tree path changed on 433,105. The resolution treatment reduced those two counts to 494 and 522. Omitting the coordinate left 32 prefixes with a changed path. Tree paths can change without changing a rounded point. Conversely, a rounded point can change while the tree stays fixed.

All five Chile pool changes above 0.001 occurred on all-zero inputs. The omitted-feature quarter step had 61 changes above 0.001, including 13 on all-zero inputs. Both changes above 0.01 occurred on those inputs. On the unflagged subset the fixed quarter step with omission changed by at most 0.003. Thus the frequency of large changes fell sharply while the maximum on the original cohort did not.

For **refits** the maximum change in P248 rose to 0.4206 on GEOFON and 1.7082 in Chile. Omitting the probability feature reduced these to 0.1274 and 0.8731. The omission quarter step had corresponding maxima of 0.0348 and 0.3070. On unflagged Chile rows the latter maximum was 0.166. Relearning the correction is materially different from querying a fixed tree, even when aggregate signs stay stable.

[Chile fixed changes](../results/clean_step/full/chile/cross/changes.csv) · [Chile refit changes](../results/clean_step/full/chile/cpu/changes.csv) · [Chile feature diagnostics](../results/clean_step/full/chile/cross/features.csv) · [GEOFON fixed](../results/clean_step/full/geofon/cross/changes.csv) · [GEOFON refit](../results/clean_step/full/geofon/cpu/changes.csv)

## Paired error changes in Chile

Entries give **overall / high** MAE relative to the equal pool. Negative is better. Decisions use the unrounded values. The last column counts deadlines that still pass after every single-sequence deletion, out of three.

| Rule | Implementation | 1 s | 3 s | 5 s | Deletion |
|---|---|---:|---:|---:|---:|
| P248 | Batch | +0.00002175 / −0.15723 | −0.00020001 / −0.09342 | −0.00029847 / −0.18297 | 1 |
| P248 | Fixed | +0.00001954 / −0.15723 | −0.00020110 / −0.09342 | −0.00030516 / −0.18297 | 1 |
| P248 | Refit | +0.00000983 / −0.15175 | −0.00020437 / −0.09523 | −0.00036814 / −0.16712 | 1 |
| Quarter | Batch | −0.00001169 / −0.14359 | −0.00016481 / −0.09827 | −0.00028105 / −0.10082 | 1 |
| Quarter | Fixed | −0.00001410 / −0.14359 | −0.00016604 / −0.09827 | −0.00028358 / −0.10082 | 1 |
| Quarter | Refit | −0.00001185 / −0.14122 | −0.00016494 / −0.09820 | −0.00025769 / −0.09957 | 1 |
| Quarter, omit | Batch | −0.00001124 / −0.13965 | −0.00017079 / −0.09692 | −0.00026145 / −0.10011 | 1 |
| Quarter, omit | Fixed | −0.00001123 / −0.13965 | −0.00017078 / −0.09692 | −0.00026141 / −0.10011 | 1 |
| Quarter, omit | Refit | −0.00001348 / −0.13996 | −0.00017015 / −0.09738 | −0.00026667 / −0.10013 | 1 |

The P248 pass that survives is at 3 seconds. The quarter-step pass that survives is at 5. All three displayed rules lose at 1 second after equal-event weighting for each implementation. No Chile comparison with the pool among these 24 outputs met both simultaneous upper limits, computed with the earlier 30-comparison convention. Every output passed against the original three-network mixture.

Only one paired decision among the 288 method, reference, deadline and catalogue combinations changed across implementations. In Chile at 1 second the direct-integration P248 against the pool went from a loss of 0.00000098 to a gain of 0.00000247 with the original correction, then a loss of 0.00002804 on refit. High MAE fell each time. The resolution-floor and omitted-coordinate P248 both passed at all three Chile deadlines, with neither protected against sequence deletion at one second.

[Chile batch](../results/clean_step/full/chile/batch/paired.csv) · [Fixed](../results/clean_step/full/chile/cross/paired.csv) · [Refit](../results/clean_step/full/chile/cpu/paired.csv) · [GEOFON batch](../results/clean_step/full/geofon/batch/paired.csv) · [Fixed](../results/clean_step/full/geofon/cross/paired.csv) · [Refit](../results/clean_step/full/geofon/cpu/paired.csv)

## What was inside the flagged subset?

**Post hoc, after the 100-row P67 sensitivity changed the overall sign.** We checked all 505,666 native Chile waveforms for nonzero entries. Exactly 36 had all three channels zero through all five seconds, matching the existing flags at every deadline. They came from 28 sequences. All were below six. The remaining 64 flags come from the broader screen. The table changes only the scored subset and keeps the P248 and pool forecasts fixed on it.

| 1-second P248 minus pool | All rows | Exclude 36 zero signals | Exclude all 100 flags | Maximum after deleting a sequence from nonzero set |
|---|---:|---:|---:|---:|
| Batch | +0.00002175 | −0.00005384 | −0.00005406 | +0.00012302 |
| Fixed | +0.00001954 | −0.00005607 | −0.00005627 | +0.00012120 |
| Refit | +0.00000983 | −0.00009707 | −0.00009740 | +0.00009377 |

On the 36 zero signals alone the batch mean paired change was **+1.06166**. On the other 64 flags it was +0.00164. Removing zero signals did not change the high average. Even on that restricted cohort, removing one of 7,774 sequences reversed the apparent overall gain in each implementation. This is a failure analysis. No after-the-fact exclusion changes the principal result.

## Remaining checks

All 24 pre-existing outputs passed against the two waveform references in GEOFON at each deadline in each implementation. P248, the quarter step and its omission version retained all three GEOFON wins against the pool under event weighting, sequence deletion and both simultaneous upper limits. In the five pilot catalogues all 24 outputs passed all 15 cells against both waveform references in batch. The omission quarter step passed only 4 against the plain P266 tree, zero against the LDS tree and 2 against DenseWeight. A pass against both neural references alone therefore provides weak evidence of a method-specific effect.

The stored [one-coefficient fit records](../results/clean_step/full/chile/cpu/fits.csv) include fallback flags. For example, the original-feature P264 direct rule retained its starting point for all three deadlines on fold 0 of Chile, both at the original larger fit and on refit. The P276 test never selects a replacement after seeing results. A separate calculation using compensated sums and sorting by group checked the overall and high MAEs, paired changes and maximum differences after deleting one sequence in all 864 larger-fit comparisons. Discrepancies were below $5\times10^{-16}$ and no paired decision changed.

## Checking the zero-signal comparison locally

Use after generating the larger Chile station banks. The arrays in the private cache stay local. This computes the overall difference, its restricted counterpart and the largest restricted difference after deleting a sequence. Full numerical precision is retained until printing.

~~~python
from pathlib import Path
from math import fsum
import numpy as np

root = Path(".cache")
raw = np.load(root/"chile/raw_pick.npy", mmap_mode="r")
zero = np.concatenate([~raw[i:i+8192].any(axis=(1, 2)) for i in range(0, len(raw), 8192)])
with np.load(root/"chile/overlap.npz") as checks:
    assert np.array_equal(checks["zero"], np.repeat(zero[:, None], 3, axis=1))
with np.load(root/"chile/meta.npz") as data:
    y, group = data["mag"].astype(float), data["cluster"]
assert zero.sum() == 36 and not np.any(y[zero] >= 6)
_, index = np.unique(group[~zero], return_inverse=True)
for mode in ("batch", "cross", "cpu"):
    with np.load(root/"clean_step/full/chile"/mode/"answers.npz") as a:
        d = abs(a["old_P248"][:, 0]-y) - abs(a["pool"][:, 0]-y)
    r = d[~zero]
    leave = (fsum(r)-np.bincount(index, weights=r))/(len(r)-np.bincount(index))
    print(mode, d.mean(), r.mean(), leave.max())
~~~
