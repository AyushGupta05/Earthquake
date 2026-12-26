# Did a GPT-style waveform model help?

The experiment was [specified here](decoder.md). I trained all five readouts at three random initializations in five sequence folds, a total of **75 training runs** on GEOFON. The rows below are changes in mean absolute error in magnitude units. Each triple is 1, 3 and 5 seconds, respectively. The reference uses the smaller convolutional mixture, three seeds and strictly cropped inputs. Its overall errors are 0.52567, 0.45911, 0.43200. Its M7+ errors are 1.51382, 1.26014, 1.15110. Negative differences are favorable. The blend averages the reference point and the other model's median after tripling the posterior mass above M7.

| Model | Change on all recordings | Change on M7+ recordings |
|---|---|---|
| Free decoder alone | +0.01873, +0.01670, +0.02289 | +0.0701, +0.0674, +0.0837 |
| Ordered decoder alone | +0.01120, +0.00618, +0.01101 | +0.0554, −0.0278, −0.0568 |
| Ordered decoder blend | −0.00167, −0.00758, −0.00627 | −0.0558, −0.1202, −0.1404 |
| Coupled growth blend | −0.00204, −0.00782, −0.00673 | −0.0558, −0.1164, −0.1412 |
| State-only growth blend | −0.00182, −0.00796, −0.00692 | −0.0659, −0.1180, −0.1423 |
| Unrestricted growth blend | −0.00123, −0.00654, −0.00594 | −0.0538, −0.1102, −0.1351 |
| Free decoder blend | +0.00467, −0.00106, +0.00089 | −0.0527, −0.0618, −0.0506 |
| Ordered convolutional blend P7 | −0.00163, −0.00770, −0.00908 | −0.0703, −0.1523, −0.1624 |

The ordered amplitude readout is worth further study. The standalone decoder lost on mean error at every deadline. With the reference included, the coupled and state-only tasks each succeeded at all three deadlines on both measures. The convolutional blend reduced high-label error further at every deadline. The smaller decoder mean improvements at 1 s do not establish a clear architectural advantage. These are development results on 31,020 recordings, including 562 high-label recordings from 50 earthquakes. There is no independent language-model result or transfer claim.

Two further checks matter.

* Removing tokens from the future after constructing the independently resampled blocks changed a held-out probability by at most \(8.65\times10^{-7}\) across the 75 runs. This tests implementation of the attention mask. It does not validate catalogue detection time, and the original GEOFON historical processing used a different resampling procedure.
* The RMSE predicting change in log10 amplitude until 5 s was 0.2675 and 0.1111 for the coupled version at 1 and 3 s. The simpler state-only version achieved 0.2643 and 0.1103. An improved magnitude estimate cannot be attributed to the proposed growth curve.

See [paired results](../results/decoder_geofon.csv), [growth targets](../results/decoder_growth_geofon.csv), [deletion checks and parameter counts](../results/decoder_runs_geofon.csv) and [implementation](../experiments/decoder.py). The [tiny language model study](https://doi.org/10.1029/2026JH001578) uses different inputs. Interpreting several time-dependent forecasts as calibrated conditional probabilities would require other tests, including the kind of [forecast sequence calibration](https://arxiv.org/abs/2606.31621) considered by Wilkinson and Ferro. This experiment tests a predictive mechanism and prefix dependence only.
