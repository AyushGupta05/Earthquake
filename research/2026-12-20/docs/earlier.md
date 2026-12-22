# Earlier USGS evaluation with fixed forecasts

[Plan on GitHub before retrieval](https://github.com/AyushGupta05/Earthquake/blob/ac55033ca03fc93d074832c5badfd1f214f6e9f5/research/2026-12-20/docs/protocol-252.md) · [Main method](grid-results.md) · [Training data](usgs-data.md) · [New sample](../results/earlier)

## What this tests

Use the USGS [MLAAPDE release by Cole and Yeck](https://doi.org/10.5066/P96FABIB) via the [SeisBench mirror](https://seisbench.gfz-potsdam.de/mirror/datasets/mlaapde/). The original uncapped experiment trained on 2019–20 recordings and calibrated on the first half of 2021. The 90,113 neural training recordings included 14 M6+ examples and 21,206 calibration recordings included three M6+ examples from two sequences. P252 transports the same fixed predictors to 2014 through November 2015. This tests an earlier recording population without using its labels for adaptation. It cannot establish forecasting into the future.

[Monthly selection](../results/earlier/selection.json) started from the rules in [P139](protocol-139.md), retained every eligible station arrival after the additional exclusions and checked seven earlier origin tables. Among 16,541 candidate events, the primary screen removed 4,255 possible repeats, all with STEAD. A stronger screen additionally removes 56 events. Proximity in space and time is an imperfect indication of a common earthquake. It can exclude genuinely distinct events and miss some repeats. The same USGS data provider, station networks and magnitude conventions partly persist across years.

[Window retrieval](../results/earlier/windows.json) used checked byte ranges at the reported P, Pg or Pn. Each deadline is cropped at 40 Hz before conversion to 100 Hz. The inputs are waveform counts in billions and station metadata. The known picks, eventual availability of 5 seconds of signal and catalogue inclusion can depend on later data. None of the periods tests detection, telemetry or alert safety.

The [final cohort](../results/earlier/inputs.json) has 55,588 recordings from 12,286 earthquakes, 5,303 sequences and 478 stations. There were no exact waveform repeats across the gap of at least 1,127 days. Inside the test, four repeated pairs at each deadline were retained in the same groups. Among 151 stations missing from training, just eight recordings belong to M6+ events. Those seven events also occur on stations used for training. This subgroup is especially uncertain.

| Threshold | Records | Events | Sequences | Station known, records | Station new, records |
|---|---:|---:|---:|---:|---:|
| M5 | 945 | 425 | 282 | 780 | 165 |
| M6 | 74 | 37 | 34 | 66 | 8 |
| M7 | 17 | 6 | 6 | 16 | 1 |

## What happened on the unused months?

**P248 cleared the primary test at all three deadlines.** The [prediction and scoring code](https://github.com/AyushGupta05/Earthquake/tree/9d6c93979c87681254eacd1e0bbac3bb9cc78397/research/2026-12-20/experiments) was deposited before computing these test errors. The two simpler alternatives, the rounded quarter step and the full unprotected change, also cleared the primary test. The projection improved both errors directly over the quarter step at each deadline. The unprotected forecast made **smaller M6+ errors** and **larger overall errors** than the projection throughout.

Here and below, the high group consists of **recordings** of events reported at M6 or above. Each cell gives **all / high MAE**. Percentages are relative to that row's reference, negative for an improvement. The last two columns use unrounded estimates.

| Deadline | Three mixtures | Equal pool | P248 | Change vs three | Change vs pool |
|---|---:|---:|---:|---:|---:|
| 1 s | .33659 / 2.18049 | .33593 / 2.09821 | .32850 / 2.03825 | −2.41% / −6.52% | −2.21% / −2.86% |
| 3 s | .32550 / 2.04437 | .32607 / 1.91889 | .31708 / 1.79088 | −2.59% / −12.40% | −2.76% / −6.67% |
| 5 s | .32516 / 2.00826 | .32565 / 1.86950 | .31626 / 1.70560 | −2.74% / −15.07% | −2.88% / −8.77% |

The average percentage changes over the deadlines were **−2.58% overall and −11.33% high** against the three networks and **−2.62% and −6.10%** against the equal pool. The [primary decisions](../results/earlier/joint.csv), [all 1,026 comparisons](../results/earlier/comparisons.csv) and [hashes](../results/earlier/evaluation.json) include the numerical controls. A second calculation on the issued estimates recovered the absolute errors and worst shortfall differences for the 21 full-sample comparisons of P248 at cutoff 6 to within $10^{-12}$.

| Other reference | 1 s change vs reference | 3 s | 5 s | Both improved |
|---|---:|---:|---:|---:|
| Rounded quarter step | −1.15% / −.24% | −1.74% / −1.61% | −1.74% / −4.38% | 3/3 |
| Unprotected | −.04% / +8.69% | −1.02% / +15.35% | −.53% / +11.45% | 0/3 |
| Corrected ordinary median | +.77% / −6.20% | −.01% / −8.93% | +.20% / −12.35% | 1/3 |
| 15 ordinary networks | −2.20% / −6.23% | −2.71% / −12.30% | −2.52% / −14.83% | 3/3 |
| Three equivariant networks with distance supervision | −8.63% / +5.34% | −9.41% / +10.21% | −10.04% / +11.47% | 0/3 |

## Where the gains break down

* The primary comparisons also passed for MAE below 6, for event and sequence averages of both MAEs and after deleting any one sequence. Applying the earlier descriptive upper limits to both errors gave three passes against the mixture and just **one against the pool** at three seconds. For example, at one second the paired M6+ difference against the pool was −.05995, with upper limit +.01966. Against the quarter step the joint descriptive limits also passed only at three seconds. All 34 high sequences can share important causes of dependence.
* The largest increase in the mean of the worst p fraction of errors over $p$ from .01 to .05 was **+.03806, +.02834 and +.10220** magnitude units versus the equal pool. The maxima against the three mixtures were −.01818, −.04053 and **+.02712**. The residuals most affected can come from small earthquakes. A decrease for the high labels does not imply a decrease for this tail.
* For the mixture, respectively 57, 70 and 67 of the 74 M6+ recordings improved, leaving 17, 4 and 7 worse. Against the equal pool, 40, 56 and 46 improved, leaving 34, 18 and 28 worse. P248 never reported M6+ at 1 or 3 seconds. At 5 seconds **one true and 28 false** crossings appeared. The three mixtures, equal pool and quarter step never crossed 6 at any deadline. The unprotected report produced 12, 21 and 19 true crossings and 101, 130 and 105 false crossings. These counts concern individual recordings of known earthquakes. They cannot estimate an operational false alarm rate.
* In 2014 and separately in the first 11 months of 2015, both MAEs improved versus both references at each deadline. The stricter overlap screen retained 55,224 recordings and all 74 high records, with all six paired comparisons still passing. The secondary M5 and M7 cutoffs each passed all six as well. The latter involves just six M7+ events.
* On the 45,714 recordings from stations used for training both errors decreased throughout. On 9,874 recordings from other stations, one-second high MAE **rose .29% against the equal pool**, even as overall MAE fell 2.29%. Only eight recordings from seven high events support that estimate.

The primary finding concerns a fixed method on unused waveforms. This experiment provides no evidence of prospective alert safety. At five seconds, for instance, a high MAE of 1.71 magnitude units remains a large error. Any further method development informed by these results must count these months as development data.

## Reproduction

Start from the same private prepared inputs as [the earlier USGS study](usgs-data.md#reproduction), including the original verified event tables, the uncapped waveform inputs, the trained P142 state files and the uncapped P248 forecast archive from [the ablation route](grid-results.md#reproduce). The older decisions supply a check on matching earlier estimates. They have no role in fitting. The first two scripts require h5py and the original study package, as in the training guide.

~~~sh
python -m experiments.earlier_windows --metadata-only
python -m experiments.earlier_windows
python -m experiments.earlier_data --study ../../tailrisk
python -m experiments.earlier_forecast --study ../../tailrisk --device mps --check-only
python -m experiments.earlier_forecast --study ../../tailrisk --device mps
python -m experiments.earlier_score
~~~

The published manifest is the expected collection. Omit the initial recording option during replication. With the saved monthly data, both collection commands can use the offline option. In the original collection, all 23 monthly metadata files and every selected five-second window were checked. Preprocessing re-created the entire later set from the archived windows and recovered the 803 training station identities. The new input generator checks identical raw and individually centered prefixes at all three deadlines in native and model units. Any earlier event containing an exact copy from later fitting or calibration is removed. Sequence grouping also links copies in model inputs within the earlier set.

[Network and policy replay](../experiments/earlier_forecast.py) checks the identities of all 27 neural networks, the three-state mixture bank, the equal pool of all 15 primary states and the ordinary 15-state control that shares three mixture networks. The first 1,024 original outputs matched the saved probabilities exactly at every deadline on this Mac. Decisions from P248 and the quarter step also matched the original on 512 sampled evaluation examples per deadline. [Paired scoring](../experiments/earlier_score.py) is separate and checks prediction and input hashes before comparing the forecasts. We keep unrounded differences for decisions, including the requirement of strictly smaller high MAE. The 30-endpoint sequence jackknife adjustment inherited from the five-catalogue experiment is descriptive here.
