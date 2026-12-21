# What did estimating residual transfer actually add?

[Method and derivation](exchange.md) · [Fixed rule](protocol-145.md) · [Strict archives](../results/exchange/archive) · [Smaller retraining](../results/exchange/pilot) · [General regression](exchange-numeric.md)

**P145 passed both error targets at all 15 combinations of catalogue and deadline in each experiment.** The same menu of forecasts with a selector using observed labels alone passed all 15 in each experiment too. The strongest evidence concerns the set of predictors and the decision problem. The benefit from estimating how much to transfer is smaller.

In the first experiment we reopened historical checkpoints and enforced the waveform deadline. The calibration sets can overlap data used to train those checkpoints. In the second, we used the [675 separately retrained smaller networks](pilot-results.md) with distinct training, calibration and test roles. The two experiments reuse the same 3,882,597 test recordings including 86,861 high labels. Development on these catalogues informed the choice of methods. Neither experiment is a fresh discovery test.

## What the method does

Use mixtures over possible magnitudes from one station to form a menu of point estimates. Compare each estimate with the original mixture median on other sequences. To get more evidence about high magnitudes, try taking the standardized error from one earthquake and asking what magnitude it would imply for another. Recompute whether the new label counts as high. Estimate how much that substitution helps measure a **difference between forecasts**. Account for a sequence contributing to both sides of many substitutions. Select a forecast or an interpolation of two forecasts. The test earthquake supplies just its prefix and allowed station information. All test scores use the actual labels.

## Reductions relative to the original three mixtures

Each entry gives **high / overall MAE reduction in percent**, rounded after scoring. Positive numbers mean improvement. The high cutoff uses the unrounded catalogue magnitude. We require strictly smaller high MAE and nonincreasing overall MAE separately in every cell.

| Catalogue | Cut | Archive 1 s | Archive 3 s | Archive 5 s | Pilot 1 s | Pilot 3 s | Pilot 5 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| GEOFON | 7 | 16.35 / 5.22 | 19.40 / 7.04 | 21.98 / 7.52 | 20.11 / 3.89 | 28.72 / 4.89 | 35.83 / 3.82 |
| Chile | 6 | 33.08 / 2.51 | 52.60 / 3.58 | 59.20 / 4.66 | 36.58 / 0.41 | 68.79 / 4.28 | 73.04 / 6.21 |
| INSTANCE | 5 | 31.27 / 1.15 | 40.28 / 1.95 | 42.56 / 2.83 | 36.92 / 3.78 | 42.18 / 5.61 | 45.13 / 7.24 |
| STEAD | 5 | 29.34 / 2.05 | 36.10 / 2.44 | 36.78 / 2.47 | 45.68 / 7.14 | 52.71 / 8.47 | 58.55 / 9.51 |
| CWA | 5 | 6.06 / 0.39 | 9.43 / 0.49 | 9.66 / 0.97 | 7.34 / 1.85 | 8.92 / 2.54 | 9.72 / 3.56 |
| Mean | | 23.22 / 2.26 | 31.56 / 3.10 | 34.04 / 3.69 | 29.33 / 3.41 | 40.26 / 5.16 | 44.46 / 6.07 |

Equally averaging the 15 relative reductions gives **29.61% / 3.02%** in the archive and **38.02% / 4.88%** in the pilot. Pooling the absolute errors before taking the ratio gives **9.54% / 1.63%** and **11.18% / 4.74%**. CWA contributes 82,763 of the 86,861 high records. Chile contributes 103 from only eight sequences. An equal-catalogue mean gives Chile the same weight as CWA.

## Which comparison changes the conclusion?

| Comparison or stricter criterion for P145 | Archive / 15 | Pilot / 15 |
|---|---:|---:|
| Original mixture reference | 15 | 15 |
| Equal probability pool of the same 15 networks | 7 | 15 |
| Fifteen ordinary mixtures | unavailable | 15 |
| P58 | 3 | 10 |
| P66 | 3 | 7 |
| P58 tilted endpoint | 5 | 8 |
| P133 supervised selector | 3 | 6 |
| Same 41 candidates, observed labels alone | 1 | 4 |
| Same candidates, full substitution | 9 | 15 |
| Same candidates, fixed half substitution | 7 | 11 |
| Same candidates, fixed design distribution | 6 | 8 |
| Original reference, equal weight per event | 15 | 14 |
| Original reference, every single sequence deletion | 15 | 14 |
| Original reference, simultaneous upper limits | 10 | 5 |
| Original reference, also control average worst errors across the 95–99% band | 13 | 15 |

These are joint point comparisons except where a stricter check is specified. A missed comparison may be a tie or a tradeoff. The paired upper limits use the study's sequence uncertainty calculation with correction across 30 endpoints. They omit method search, overlapping training sets, dependence across catalogues and repeated use of these test panels. They are descriptive. In the [Chile 1 s pilot](../results/exchange/pilot/chile_ledger.csv) the overall improvement per record is .00101 magnitude units. Giving each event equal weight increases error by .000627. Deleting one influential sequence can increase it by .000302.

The average can hide substantial harm. Of 260,583 high recording–deadline observations, 80,100 had worse errors in the archive and 52,629 in the pilot. In the pilot P145 added 24,485 correct and 28,825 false upward crossings of the high cutoff and removed 1,376 correct and 2,487 false ones. In the archive it added 27,409 correct and 40,339 false ones and removed 395 correct and 668 false ones. These are changes relative to the reference at catalogue P picks. Operational warnings require a separate decision rule and a separate study.

## The strongest alternative explanation

Across 75 fold–deadline choices in each experiment the two selectors differed in constituent order, identity or weight in 48 cases each. With observed labels alone the reductions were 29.48% / 3.05% and 37.62% / 4.67%. Relative to that control P145 won both errors in one archive comparison and lost both in two. It won both in four pilots and lost both in one. Tuning the high substitution fraction at the final threshold alone gave 38.01% / 4.87% in the pilot. Those differences are too small and inconsistent to credit the new component with the headline improvements.

In the [USGS primary test](usgs-results.md) with no high calibration label, tuning on the target alone forces zero borrowing for the high comparison. The easier thresholds changed the mean borrowing coefficient to .0468. P145 improved high MAE by 7.26% versus 3.48% with observed labels, at an overall reduction of 3.51% versus 3.91%. These comparisons were fixed before seeing USGS scores. In [chronological Japan](../results/exchange/time/knet_ledger.csv), already known during development, P145 gave 40.23% / 24.91% and the observed control gave 37.64% / 26.31%. Neither dominates the other.

[Full-size GEOFON](../results/exchange/full/geofon_ledger.csv) gave 25.55% / 2.90% with all 15 networks. The [three-network version](../results/reduced/full/geofon_ledger.csv) reduced M7+ MAE by 19.28% at one second but raised overall MAE by .001701, or 0.306%. That misses the target. Each network budget needs its own assessment. Full-size retraining across all five remains open.

The [numerical regression comparison](exchange-numeric.md) also challenges a general advantage of learned borrowing. The [statistical follow-up](block-guard.md) asks how accurate gain estimation can be when the exchange assumption is uncertain. Its bounds apply to fixed gains under explicit sampling assumptions. They give no guarantee that P145 will make better predictions.

## Reproduction

After [preparing each panel](fresh.md) and running the [supervised comparison](yardstick.md), run the following with the historical study directory in STUDY. Each directory contains the decisions, paired comparisons with the original forecasts, direct substitutions, control scores and threshold effects.

```sh
for scale in archive pilot
do
    python -m experiments.exchange_audit geofon chile instance stead cwa --scale "$scale" --study "$STUDY"
done
```
