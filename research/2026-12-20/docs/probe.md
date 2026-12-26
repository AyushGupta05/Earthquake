# Can the waveform explain the cost of correcting a prediction?

[Design](protocol-15.md) · [Spectral features](../experiments/spectral.py) · [Adjustment](../experiments/probe.py) · [Evaluation](../experiments/probe_audit.py) · [Tests](../tests/test_probe.py)

The high-label benefit of a protected upward step is known for any large outcome. The uncertain part is how often smaller outcomes lie far enough above the current estimate to benefit too. P15 learns this second quantity from an ordinary bounded regression target, with no extra weight on an event just because its label is very large.

## From a possible movement to a regression target

Use the fixed reference \(r\), ceiling \(h\) and pooled CDF \(F\). Set \(d=\min\{h-r,(Q_{.9}-Q_{.1})/4\}\). For \(d>0\), define
\[
 U=\min\{1,(y-r)_+/d\},\qquad m_F=1-\frac1d\int_r^{r+d}F(v)\,dv .
\]
The actual absolute-error change for a movement of size \(d\) is \(d(1-2U)\). Under the prediction model \(E_F[U]=m_F\). A row with a very large positive residual and one with residual slightly above \(d\) give the same target. A row with \(d=0\) has zero decision weight.

Use the quadratic map \(H_\theta(u)=u-\theta u(1-u)\) at the histogram edges. It is nondecreasing for \(|\theta|\le1\) and fixes 0 and 1. In a bin with mass \(p\) and CDF values \(u_L,u_R\), the mass becomes \(p[1+\theta(u_L+u_R-1)]\). Uniformly interpolate within each revised bin. This gives an exact linear response \(m_\theta=m_F+\theta a\) with \(a=m_1-m_F\ge0\). The interpolation convention matters when a grid cell carries substantial mass.

The squared-error projection of the observed probe onto this family minimizes
\[
 \sum_i p_i d_i\big[U_i-m_{F_i}-\theta(x_i)a_i\big]^2 .
\]
Here \(p_i\) is the panel design weight. Thus one can fit an ordinary regression tree ensemble on response \((U_i-m_{F_i})/a_i\) and weight \(p_i d_i a_i^2\). Ignore probe lengths below \(10^{-9}\) and loadings below \(10^{-7}\), which contribute little to the projection. Use half of the fitted value clipped to \([-1,1]\) before passing the resulting histogram to both the P11 rank and quantile calculations. This shrinkage was chosen in advance. Clipping and shrinkage mean that the final coefficient need not minimize the objective. The sign control substitutes \(\mathbf1\{y>r\}\) for the observed fraction and \(1-F(r)\) for its prediction.

All targets use ordinary training labels. The inner training predictions are in-sample relative to the networks. The projection need not estimate the error on unseen data well. The fitted distribution cannot create mass outside the original support. It can also degrade accuracy away from the probe.

## An additional source of information

For each deadline compute the current prefix in physical units, remove its own mean, taper with a Hann window, and combine Fourier amplitudes by the Euclidean norm across components. Only positive frequencies up to 20 Hz enter the template contrasts. For log amplitudes \(v\), remove the least-squares projection on \(1,\log f,f\) to obtain \(Pv\). Use seven shapes \(b_c(f)=-\log(1+(f/c)^2)\), with \(c\) doubling from 0.5 to 32 Hz. The score
\[
 (\|Pv\|^2-\|P(v-b_c)\|^2)/J
\]
is the improvement in residual mean square when a unit-strength template is added at \(J\) frequencies. The projection is invariant to adding any linear combination of those three nuisance vectors to the **measured log spectrum**. A scalar gain, a power of frequency or an exponential amplitude decay has that algebraic form in an ideal frequency representation. The implementation also includes ordinary energy growth, peak, Fourier band and station features which are deliberately sensitive to some of those changes.

This is a weak diagnostic of spectral curvature. A truncated and tapered record need not obey a stationary propagation law. Very short windows cannot resolve low corners. Spectral floors, instrument filtering, anisotropy, transfer functions and differing units also matter. No physical corner, moment, distance or stress drop is inferred here. [Spectral inversion](https://sourcespec.readthedocs.io/en/latest/spectral_inversion.html), [real-time magnitude estimates from spectra](https://doi.org/10.1029/2010GL045403), [source parameters and attenuation](https://doi.org/10.1029/2018JB015504) and [data-driven source spectra](https://academic.oup.com/gji/article/231/1/692/6605903) motivate the features. A recent [time–frequency fusion model](https://academic.oup.com/gji/article/246/2/ggag204/8691449) also rules out a novelty claim based on multiple representations alone.

## What the comparisons isolate

* **P15** adds all 32 waveform summaries and the original admissible station information to the eleven P4 inputs.
* **posterior** uses only the eleven inputs. **contrast** adds only the projected spectrum features to those inputs. **raw** uses the station and ordinary summaries with no projected contrasts.
* **sign** uses the primary features with a pointwise sign target. **probability** and **median** retain the primary distribution update and replace only the readout.
* **P11** is replayed without the distribution update. Probe error uses the same original \(r,d\) across all models. Compare predicted and actual improvement at that fixed probe to see whether a better decision really came from better cost estimates.

Quadratic rank transmutation appears in [Shaw and Buckley](https://library.wolfram.com/infocenter/Articles/6670/alchemy.pdf). [Distribution calibration](https://proceedings.mlr.press/v97/song19a.html) and [threshold calibration](https://proceedings.neurips.cc/paper/2021/hash/0e65972dce68dad4d52d063967f0a705-Abstract.html) establish that the downstream use of a probability forecast matters. This experiment tests a specific direction of error and preserves an explicit CDF for later decisions. Any claim that the spectral contrast is needed requires an improvement over the corresponding controls.
