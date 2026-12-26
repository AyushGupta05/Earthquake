# What information is in the fixed waveform measurements?

**The strongest practical lead is a control.** Adding F to the original measurement set produced six gains of at least 5% with no overall loss in each of two readouts in the [matched comparison](wave-a-review.md). These were the same cases. The [D ensemble](../experiments/wave_heads.py) contains the single MAE tree used in the other comparison, so they are related observations. No one-second comparison cleared 5%. The measurements have substantial precedent. The study cannot establish a new general learning method from this result.

## Related measurements and the closest direct control

* [Lara et al., E3WS, JGR 2023, sections 3.3–3.4 and Figure 10](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2023JB026575) start single-station magnitude estimation at three seconds with a stack of boosted trees. Their 140 attributes include time, frequency and cepstral statistics. The [feature code](https://github.com/PabloELara/E3WS/blob/v1.0/real_time/functions/pb_utils_v16.py#L60-L151) uses three-component covariance eigenstructure, peak timing, energy, temporal centroid and dispersion. The [prediction code](https://github.com/PabloELara/E3WS/blob/v1.0/real_time/E3WS_rt.py#L219-L231) starts seven seconds before P. That extra context prevents a direct comparison to the current post-P inputs. No E3WS score is reported here.
* [Böse et al., BSSA 2012](https://doi.org/10.1785/0120110152) use integrated amplitudes from acceleration, velocity and displacement to update early estimates. [Colombelli et al., GJI 2020](https://doi.org/10.1093/gji/ggaa343) study early growth of peak amplitude and the timing of the S wave. [Münchmeyer et al., GJI 2020](https://academic.oup.com/gji/article/220/1/142/5571095) combine multicomponent amplitude and time information in boosted trees for North Chile with different timing and calibration. Earlier [rupture tracking](https://agupubs.onlinelibrary.wiley.com/doi/10.1002/2017GL076118) also uses polarization to detect phases.
* The project [uses 54 descriptors and station context](wave-history.md) in X. The [104 additional columns](../experiments/wave_features.py) operate on velocity, detrended integrated velocity and first differences. For each field, four blocks supply seven entries each for relative energy, crest, two polarization properties and three lags. Four inter-block similarities and two peak-timing summaries bring this to 34 per field. Two log scale ratios give $3(34)+2=104$. The bank is a combined treatment. These comparisons cannot tell which entries helped.

## The two polarization numbers already specify the spectrum

For a nonzero block of three-component observations $v_j$, form the second moment divided by its trace,

$$
G=\frac{\sum_j v_jv_j^\top}{\sum_j\|v_j\|^2}.
$$

This uses a second moment after the existing motion preprocessing, without subtracting a new mean in each block. Let $p=\mathrm{tr}(G^2)$ and $d=27\det G$. The three eigenvalues are nonnegative and sum to one. Their pairwise products sum to $(1-p)/2$. Consequently they are exactly the roots of

$$
x^3-x^2+\frac{1-p}{2}x-\frac{d}{27}=0 .
$$

Thus, before numerical clipping and rounding, the two stored numbers encode the full unordered normalized spectrum. They cannot determine a physical axis. The zero block uses a separate all-zero convention.

The usual polarization measure has square $(3p-1)/2$ for these eigenvalues, as in [Maercklin, section 3.2.3](https://zenodo.org/records/14718273/files/Maercklin_2010_Software_Manual_NMSAC_3C.pdf?download=1#page=5). The determinant term is $1-P_3^2$ for [Barakat's three-dimensional measure, equation 16](https://backend.orbit.dtu.dk/ws/files/322047278/Polarimetric_SAR_Features_for_Vehicle_Detection_in_Natural_Surroundings.pdf#page=4). This last connection is algebraic and comes from another domain.

## What can change while those numbers stay fixed?

For two nonzero blocks $G$ and $H$ with eigenvalue vectors $\lambda,\mu$ in decreasing order and orthonormal axes $u_i,v_j$, the cross-block measurement is

$$
\frac{\mathrm{tr}(GH)}{\sqrt{\mathrm{tr}(G^2)\mathrm{tr}(H^2)}}
=\frac{\sum_{ij}\lambda_i\mu_j|u_i^\top v_j|^2}
{\|\lambda\|_2\|\mu\|_2}.
$$

This is the same operation as [uncentered kernel alignment, Definition 1](https://papers.nips.cc/paper_files/paper/2001/file/1f71e393b3809197ed66df836fe833e5-Paper.pdf#page=2). Applying one orthogonal frame change to both blocks leaves it fixed. A relative change between blocks can change it. The squared overlaps form a doubly stochastic matrix. Its weighted sum lies between matching oppositely ordered spectra and matching equally ordered spectra, by expressing the matrix as a convex combination of permutations and applying rearrangement. Both extremes are attainable. Two perfectly linear blocks have identical spectra, yet their similarity can run from zero for perpendicular axes to one for parallel axes. Three equal eigenvalues erase directional information.

The [synthetic identities](../tests/test_wave_shape_identities.py) check the polynomial, bounds, eigenbasis formula and a rotation example on the same block code. [Existing checks](../tests/test_wave_features.py) cover silence and common rotations.

## What a new study would need to separate

Use X and F as fixed controls. Include a documented adaptation of E3WS features computed from the same available prefix, with identical trees, input channel, label budget and evaluation rows. Label it an adaptation and keep published E3WS results separate. A direct test of relative orientation would replace only the 12 inter-block similarities with the cosine of the sorted spectra, retaining changes in eigenvalue pattern. Neither comparison has been run. Both require a new decision before fitting.

The [fixed late-S subset](wave-phase.md) gives evidence against a simple explanation in which the gains require a labelled S pick within the five-second input. The check cannot rule out differences in distance, attenuation, pick availability or unlabelled phases. No novelty or P-only physical claim follows.
