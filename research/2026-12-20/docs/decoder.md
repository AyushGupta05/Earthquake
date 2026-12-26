# Can later growth identify weak early evidence?

I specified this development experiment on 20 December 2026 at 13:16 UTC, before training the decoder. It tests another hypothesis on GEOFON. The earlier heads and all GEOFON postprocessing results influenced this design. It cannot independently confirm their performance. There are no language-model weights, text, coordinates of the event or observations from other stations. A GPT-style decoder here means a stack of causal self-attention blocks applied to waveform patches.

## Construction

Each 0.25 s token contains three normalized waveform components, the offset of its component means relative to the running means, ratios of patch and running RMS, and within-patch channel RMS and peak ratios. Features use only that block and prior blocks *of the resampled waveform*. For the first 1 s, resample only those first data. At 3 s retain the original tokens and append seconds 1 to 3 from the independent 3 s crop, then do the same at 5 s. Resampling may mix samples inside a crop. This is a test of **these three deadlines**, with no subsecond streaming claim. The scalar RMS and eight invariant summaries are each freshly computed from that deadline's independently resampled crop. The model sees station features, elapsed time, and the latest and average attended states. The log amplitude bypasses attention. Only the free control uses it as an unconstrained input to its readout.

The idea under test concerns how much magnitude information disappears when an earthquake is observed too early. Use the [static response](response.md) at every deadline. Let \(A_t\) be log RMS of the prefix, \(M\) the label, \(z_t\) the normalized state and \(g_t(m;c)\) the concave response with knee \(c\), positive slope and residual slope fraction predicted by the early state. For \(t=1,3\) use the training observation \(U_t=A_5-A_t\). Make its conditional mean

\[
 a(z_t)+g_t(m;c+2\log_{10}(5/t))-g_t(m;c).
\]

The gap term is zero at magnitude 3.5. Its derivative is the positive difference of two sigmoid curves times the slope drop. Therefore it is nondecreasing, nearly flat at small and large magnitudes, and increases mostly where an extra few seconds could reveal a difference. Adding this gap to the early conditional mean yields the late response with the new knee exactly, up to a state-dependent intercept. This is a restricted conditional-mean hypothesis given an *early* state, quite different from forcing a moving knee on the actual 5 s predictor after seeing 5 s. There is no assertion that RMS obeys a displacement scaling law. The relation can fail due to path effects, S arrivals, sampling or pick errors.

Use a Gaussian working score on \(U_t\) with a learned standard deviation. Add 0.15 times its mean negative log density over the first two deadlines to the ordered objective. **At prediction time the growth output is discarded.** Its only route to the early forecast is through shared parameters learned on training records. No future residual enters a test prediction. The Gaussian scores are objectives for the first two moments. In particular the observed difference can have a lower bound under nested energy sampling.

## Falsification

Train the same 3-layer, 64-wide, four-head decoder with five readouts.

* **mix** is the unconstrained six-component density.
* **ordered** uses the static response without the growth task.
* **growth** uses the expression above.
* **flat** predicts future change from state alone.
* **flexible** makes the extra response a free spline in the magnitude label, anchored at 3.5.

Match training folds, seeds, AdamW schedule, batch 1,024, epochs and station features to protocol 03. Use CPU float32 training. Compare median and P7 readout against the small convolutional free mixture. Use uniform pooling of the three seeds before extracting the median. Include the free decoder, static convolutional head and 15-seed free baseline. Compare the coupled version to the other ordered decoders at 1, 3 and 5 s. Test whether predicted growth helps out-of-sample conditional expectation of the observed change. Report negative controls. Quantify the largest probability change after removing all future tokens on every held-out example. The input tests also perturb the future waveform.
