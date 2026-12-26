# P132. Japanese scoring code and reproduction

21 December 2026, 11:26 UTC. [P130](protocol-130.md) specified the scientific questions and [P131](protocol-131.md) fixed the data and training. A synthetic end-to-end trial with random forecasts, random waveforms and simulated outcomes tested the analysis. I have seen the Japanese split counts. There are no Japanese fits or forecasts yet.

## Comparisons and reporting

The primary comparison remains P58 at M6 against the original three-mixture median on 2005–06 for all three deadlines simultaneously. Also retain component comparisons with its ordinary anchor, the tilted decision, a halfway interpolation and an unwarped version, together with the original controls. These are exploratory. In the two secondary M5 and M7 evaluations, hold every decision fixed, including thresholds used in fitting. Each deadline is evaluated independently. Count every sign change using the unrounded error differences. In addition to the ordinary test report strict harm on individual high labels, coverage, protected decisions, paired uncertainty by sequence and station, alarms and per-event MAE.

Training and corrections share the original study code. Decision fitting sees only predictions, features and labels for the disjoint calibration role. The audit checks up to 32 test records per fold and deadline by recomputing P58 from their own histograms, local features and site key. P122 and P127 have independent single-record and serialized-parameter checks. These do not test live P picks or end-to-end performance on streaming instruments.

## Reproduction from a clean checkout

Use the environment in the [P67 guide](fresh.md) including the original repository and native helper builds. Install PyMongo 4.18.3 for its BSON reader in the research environment. No server or standalone bson package is needed. Run from research/2026-12-20. Download the [Mendeley version 1 ZIP](https://data.mendeley.com/datasets/s7rk7bj3zn/1) into .cache/knet/japan.zip, respecting the source terms. The archive has 3,657,866,414 bytes. Use the release ZIP as supplied, without recompression. The following commands assume the Mac training backend.

~~~sh
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m experiments.fresh_files constants --study ../../tailrisk
python -m experiments.knet_data ../../tailrisk
for split in time rotate
do
  python -m experiments.knet_fit ../../tailrisk "$split" --device mps
  python -m experiments.knet_score ../../tailrisk "$split"
done
~~~

The constant file is needed by the original library on import, with no normalization of Japanese data by another catalogue's amplitudes. The [reader](../experiments/knet_data.py) fails on a different ZIP or a populated output cache. Reuse the verified cache by omitting that step. The [training code](../experiments/knet_fit.py) rechecks the source and training manifests. No test labels enter optimizer steps or checkpoint selection. A fresh run on different hardware can differ numerically. Use a clean research checkout when switching environments. The [scorer](../experiments/knet_score.py) writes aggregate outputs under results/knet/time or results/knet/rotate. The unaggregated waveform, checkpoints and prediction files remain private.
