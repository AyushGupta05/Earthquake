# P16. One original forecaster with a learned correction

20 December 2026, 16:26 UTC. P15 on the historical GEOFON set suggests learning the probe correction and taking a protected ordinary median is a particularly important control. I have not inspected the end of the corresponding local run or any other P15 results. I have seen earlier historical comparisons and four of the five CWA archived heads. This test is exploratory.

**Question.** Does learning a discrepancy for a single finite upward action help at the original network count, with no second neural predictor? This isolates the question from probability pooling and from price allocation. The extra tree and signal processing still have costs.

Use only the three previously trained **mix** networks, the same causally available waveform and the original inference metadata. Obtain the 101-bin probability vector on exactly the original training panel using the original models. Verify that each saved reference median is recovered. For the two retrained catalogues use the panel’s existing three-network histograms. Never use posterior vectors from another type of network. The primary prediction uses the probe, model, features, clipping and half correction from P15 followed by the median of that updated one-forecaster distribution clipped between \(r\) and the same P11 ceiling.

Controls on the identical input and fit budget:

* Substitute the sign target, drop only the projected contrasts, drop all new features except the projected contrasts, or use only the eleven distribution-derived features. Probe the contribution of station inputs with a station-only addition and of waveform descriptors with a waveform-only addition.
* Compare with the same tree learner targeting ordinary residuals and median residuals. Report a protected and an unprotected version of each. Also evaluate the same protected residual controls with a half step to isolate simple shrinkage.
* Measure the full error curve for scaling each of the protected directions. For the primary proposed warp compare the ordinary protected median, a conservative 47th percentile and the original rank-based decision on the same updated distribution. Preserve all negative results.
* Score all three deadlines, both strict primary errors, changes under event weighting, high-label harm, continuous CVaR and threshold changes. Include the five historical datasets and both local experiments separately. Check selected directions with the earlier strict evaluation inputs and check uncertainty on the paired errors.

Treat other results as development follow-ups. In particular this protocol does not reinstate untouched historical tests.
