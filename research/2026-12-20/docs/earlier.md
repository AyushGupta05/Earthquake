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
