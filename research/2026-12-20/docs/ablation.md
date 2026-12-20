# Does the amplitude likelihood itself matter?

Planned on the GEOFON development set on 20 December at 13:55 UTC, before fitting these controls. I know the initial three response families, the distance mixtures, the decision screens, and the first-seed decoder results. These experiments should test alternative explanations. Do not use them to revise protocols 01–09.

## Capacity, shape constraint and loss

Use the [strict GEOFON inputs and the half-width encoder](protocol-03.md), three matched starts per fold, no test-dependent stopping, and the same prior, unless intentionally ablated. The response model has the shape-dependent lower slope \(\beta\), remaining fraction \(f\), static knee \(c\), log-amplitude standard deviation and distribution over magnitudes given shape described [here](response.md). Compare

1. The previously fitted static and linear models and the moving-knee model.
2. The static model trained with just conditional log loss, without the 0.15 joint term.
3. The static model with a uniform prior before shape-dependent corrections.
4. An unrestricted piecewise-linear amplitude location on 21 knots, at half-unit spacings.
5. Increasing locations with 20 unrestricted positive slopes.
6. A concave model with shape-dependent weights over several knee positions.
7. A free label-dependent variance with the same concave location.

Use the posterior median, the P7 readout and test log loss. These distinguish sample size and supervision effects from imposing concavity. More parameters, additional training targets and improved bulk performance alone do not establish the purported mechanism.

## Noise

GEOFON has at least 60 seconds of waveform before the catalogue pick for every selected record. Retrieve seconds −6 to −1 and discard the last second before P. Verify the station and sample alignment by retrieving a separate overlapping first second and comparing it with the original native sample, then discard that overlap from the background calculation. Estimate \(N\) as log base ten RMS of the three demeaned, resampled pre-arrival components in the same units. It can include other signals and is not an observed noise-free truth. No catalogue signal-to-noise ratio or later event feature is used.

With predicted log background \(n(z)\), use the quadrature sum in power
\[
 h(s,n)=\frac{\log(\exp(2\ln(10)s)+\exp(2\ln(10)n))}{2\ln(10)}.
\]
Hypothesize \(A\mid M,z\) is Gaussian with location \(h(\mu+g(M),n)\) and a common standard deviation across bins. Its amplitude sensitivity is the original slope times the modeled signal's fraction of total power. It stays nonnegative but need not remain concave. This is a phenomenological model. In particular, actual waveforms superpose with cross terms, and the log of expected power need not equal expected log power.

Compare the following variants, trained only when the background measurements have been verified.

* **floor** predicts \(n\) from normalized shape with no background supervision.
* **supervised** adds an auxiliary smooth L1 error against the pre-arrival \(N\), weight 0.15. It receives no pre-arrival samples at test.
* **auxiliary** predicts \(N\) in training but keeps the original amplitude likelihood.
* **measured** supplies \(N\) itself in the likelihood. This is an explicitly different test information set.

A common Gaussian residual gives the same likelihood-ratio ordering as in the static model because \(h\) is increasing. More generally, first draw a latent amplitude with an increasing location and a common log-concave error. Then apply an increasing observation function with an independent log-concave error. Both kernels have nonnegative ordered two-by-two minors, by the connection between log-concavity and monotone likelihood ratios discussed by [Saumard and Wellner](https://arxiv.org/abs/1404.5886). Integrating over the latent amplitude preserves this property. Expand a two-by-two minor of the composed kernel as a double integral and pair the integrands with the latent variables exchanged. The result integrates a product of the corresponding two nonnegative minors over ordered latent pairs. No claim of novelty attaches to this closure property. If hidden noise varies with magnitude at fixed normalized shape or conditional variances vary with magnitude, the argument may fail.

[Signal and noise discrimination](https://doi.org/10.1029/2018JB016661) is an established problem in early warning. That problem concerns detecting the presence of an event. Here the question is whether a pre-arrival training target helps conditional magnitude prediction once a pick is given. These are deliberately separate checks.
