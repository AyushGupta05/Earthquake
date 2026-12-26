# Three neural evaluations at one station

[Budget definition](protocol-99.md) · [Assignment check](seeds.md) · [Later comparison design](https://github.com/AyushGupta05/Earthquake/blob/40ad73513b45610a6b78b7279f3d59d4e0317f57/research/2026-12-20/docs/protocol-146.md) · [Policy](../experiments/matched_rule.py) · [External and reduced-budget code](https://github.com/AyushGupta05/Earthquake/blob/00a8161a540c06264f2d927d1bd20d6800ddc338/research/2026-12-20/experiments/reduced_audit.py)

The original forecast takes three networks trained with the same free mixture likelihood, averages their probabilities and returns the median. **ABE keeps two ordinary networks A and B and uses a distance-supervised, amplitude-equivariant network E for the third.** The distance label is used only at training. The estimator has access to the earlier station waveform and permitted static inputs. A alone gives the internal reference, E provides evidence about moving and the full three-member probability pool supplies the distribution. The [P58 correction](protocol-58.md) then uses the calibration earthquakes to blend a station-adjusted forecast with a tilted one. The corrected rule's trees and signal calculations cost extra. Equal numbers of networks do not establish equal latency or energy.

One assignment of the three seeds, 012, was fixed for this comparison. It met the two requirements in all 15 historical comparisons using strict waveform prefixes and all 15 smaller retraining pilots. In both settings every comparison also passed when each event received equal weight and after deleting any one sequence. **The same rule failed all three chronological Japan comparisons.**

## Primary three-member assignment

Entries are percent changes in overall MAE / high-label MAE relative to the three ordinary mixtures. A pair of negative values favors ABE on both. All point checks use the underlying unrounded errors. An event with more stations contributes more rows to the principal comparison.

| Fit and catalogue | Cutoff | 1 second | 3 seconds | 5 seconds |
|---|---:|---:|---:|---:|
| [Historical GEOFON](../results/seeds/archive/geofon_ledger.csv) | 7 | −2.89 / −9.68 | −2.99 / −14.12 | −3.32 / −17.43 |
| [Historical Chile](../results/seeds/archive/chile_ledger.csv) | 6 | −1.19 / −31.81 | −1.86 / −44.89 | −2.53 / −50.57 |
| [Historical INSTANCE](../results/seeds/archive/instance_ledger.csv) | 5 | −0.87 / −15.30 | −1.46 / −24.85 | −2.01 / −26.71 |
| [Historical STEAD](../results/seeds/archive/stead_ledger.csv) | 5 | −0.86 / −19.46 | −1.16 / −25.25 | −1.29 / −26.36 |
| [Historical CWA](../results/seeds/archive/cwa_ledger.csv) | 5 | −0.28 / −1.03 | −0.58 / −1.51 | −0.86 / −1.76 |
| [Pilot GEOFON](../results/seeds/pilot/geofon_ledger.csv) | 7 | −3.86 / −15.44 | −5.43 / −24.26 | −5.76 / −28.45 |
| [Pilot Chile](../results/seeds/pilot/chile_ledger.csv) | 6 | −0.44 / −46.09 | −2.60 / −68.33 | −3.39 / −70.99 |
| [Pilot INSTANCE](../results/seeds/pilot/instance_ledger.csv) | 5 | −2.55 / −36.26 | −3.85 / −45.65 | −5.31 / −47.80 |
| [Pilot STEAD](../results/seeds/pilot/stead_ledger.csv) | 5 | −4.25 / −40.10 | −5.34 / −48.83 | −6.60 / −53.15 |
| [Pilot CWA](../results/seeds/pilot/cwa_ledger.csv) | 5 | −0.86 / −4.34 | −1.31 / −4.63 | −1.43 / −5.45 |
| [Japan 2005–06](../results/reduced/time/knet_ledger.csv) | 6 | −8.61 / **+4.31** | −10.43 / **+7.26** | −10.25 / **+3.20** |

The high-label subsets of the five contain 46, 8, 11, 456 and 103 sequences. They comprise 562, 103, 1,757, 1,676 and 82,763 records respectively. The archive and the pilots reuse the same earthquakes. Network training and calibration roles overlap in the historical study. The pilots separate these roles and use smaller networks. The postprocessing design was developed on these catalogues. Japan has seven high test sequences.

## What is driving the result?

| Measurement | Historical | Retrained pilot |
|---|---:|---:|
| Equal weight per catalogue and deadline, overall / high | −1.61% / −20.71% | −3.53% / −35.98% |
| Pool all recording–deadline errors, overall / high | −1.04% / −2.55% | −2.96% / −7.56% |
| Point passes, 012 | 15/15 | 15/15 |
| Descriptive family check, 012 | 12/15 | 11/15 |
| Worst-residual CVaR band check, 012 | 13/15 | 8/15 |
| All six assignments against original mixtures | 90/90 | 90/90 |
| All six against their own probability pools | 75/90 | 90/90 |
| High record–deadlines harmed by more than 10⁻⁷, 012 | 114,528 | 83,782 |
| New false / true high crossings, 012 | 8,990 / 8,722 | 24,847 / 18,134 |
| Removed false / true high crossings, 012 | 3,974 / 3,196 | 2,068 / 1,510 |

The family check missed historical Italy at all three deadlines and pilot Taiwan at all three plus Chile at 1 s. These are uncertainty checks after extensive development. The six assignments share the same six available networks. Treating them as independent replications would be wrong. Taiwan has 95% of all high recordings. Averaging equally gives the much smaller Chilean high subset the same influence. In historical Chile at one second, changing the high label to M4+ reversed the sign of the change, increasing MAE by .00742. Error also increased immediately below the chosen high threshold in nine historical and two pilot cells. Overall MAE and MAE on the non-high records each decreased in all 30 comparisons.

## What survives a different information budget?

[P69](fresh-results.md) used three different likelihoods. It passed 15/15 historical and 14/15 smaller pilots against the original mixture. Its Chile 1 s pilot increased overall MAE by .002751. Correcting just the three free members passed 8/15 and 15/15. Averaging two corrected three-member predictions with a shared network uses five distinct neural evaluations and [passed both sets of 15](five-results.md). [P66](pilot-results.md) uses fifteen distinct members and passed every pilot comparison against six controls. These choices trade average improvement for compute, stability and support.

On Japan the [uncorrected ABE pool](../results/reduced/time/knet_seeds.csv) had high MAEs 1.52640, 1.08837 and 1.05493. The original mixture achieved 1.40128, .93874 and .93581. Correcting ABE improved the pool but left errors above those of the original mixture. The tilted endpoint alone reached 1.24650, .56509 and .47335. The alternative [gain estimator](exchange.md) restricted to ABE passed all three, with average changes of −26.67% overall and −33.25% on M6+. The ordinary supervised selector on the same inputs also passed, with −25.91% / −34.97%. This is a tradeoff. Japan time informed this analysis.
## Does replacing residuals add anything at the same budget?

The [reduced P145 selector](protocol-146.md) uses the same ABE 012 inputs. On [historical GEOFON](../results/reduced/archive/geofon_ledger.csv) it reduced overall and M7+ errors by 6.25% and 20.75% averaged over the three times. It beat P58, P66 and their tilted endpoint on both endpoints three times each. The [GEOFON pilot](../results/reduced/pilot/geofon_ledger.csv) gave 5.54% and 29.21%. There, P58 and its tilted endpoint each lost both to it at only one deadline. [Japan time](../results/reduced/time/knet_ledger.csv) and the [USGS test](usgs-results.md) both passed against the original three mixtures at all three times. A residual regressor without borrowing also passed on both. The proposed estimator's value relative to simpler supervised controls is still an open question.
## Completed reduced comparison

Replacing residuals with just three networks missed the strict project criterion. P145_3 passed **14/15** smaller tests and **11/15** historical tests. All 30 improved high MAE against the original three mixtures. The misses were all on ordinary MAE. It rose .000544 for [Chile at 1 second](../results/reduced/pilot/chile_ledger.csv), .000475 for [historical INSTANCE at 1 second](../results/reduced/archive/instance_ledger.csv) and .003881, .001957 and .000619 across [historical Taiwan](../results/reduced/archive/cwa_ledger.csv). It also rose .001701 for [fully retrained GEOFON at 1 second](../results/reduced/full/geofon_ledger.csv).

| Test | Equal cell overall / high | Pooled record overall / high | Simultaneous passes | Direct wins / losses vs ABE 012 |
|---|---:|---:|---:|---:|
| Smaller | −4.45% / −37.69% | −4.05% / −12.90% | 7/15 | 9 / 1 |
| Historical | −1.68% / −30.79% | −0.19% / −11.09% | 9/15 | 3 / 0 |

The direct counts compare both errors with the original ABE 012 using the same three networks. The remaining cells made tradeoffs. The larger reduction in record-weighted high error in the smaller study comes with 67,832 increases in individual high errors over the three deadlines. The [chronological Japan](../results/reduced/time/knet_ledger.csv), [rotated Japan](../results/reduced/rotate/knet_ledger.csv), [capped USGS](../results/reduced/primary/mlaapde_ledger.csv) and [uncapped USGS](../results/reduced/uncapped/mlaapde_ledger.csv) comparisons passed all three point tests vs three ordinary mixtures, with mean high MAE changes of −33.25%, −27.99%, −8.70% and −13.88% respectively. These comparisons do not undo the five misses on the original catalogues.
