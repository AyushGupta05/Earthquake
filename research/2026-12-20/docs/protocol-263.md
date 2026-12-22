# P263 · Relative absolute loss with uncertain rounding and changing classes

[Starting point](descent-results.md) · [Common label](event-transport.md) · [Next fitting plan](protocol-264.md)

The [fixed interval](event-interval.md) can put every true magnitude at an endpoint of its rounding interval, or make a coordinated choice of any point in the interval. P262 found that this precludes a material correction in some calibration assignments. A uniform distribution for each true magnitude would go to the other extreme of fixing the distribution. Test an intermediate model of label uncertainty.

## Question

Around a given center c, require the distance to the latent label to have at least as much probability in every central interval as a uniform draw on the full rounding interval. Let R be the half width. That is,
\[
   P(|Y-c|\le s)\ge s/R,\qquad 0\le s\le R .
\]
Use a point mass at c if R is zero. This is a sensitivity model. A catalogue's decimal precision gives no evidence that its errors follow this requirement. Include a comparison to the fixed interval and to observed labels alone.

A single magnitude remains shared by all stations for one earthquake. The magnitude of each earthquake has its own admissible distribution. Weight each sequence by any factor in $[1,\Gamma]$ applied to all its events. These are deterministic changes of weights, chosen before taking expectations. For a proposed report and a fixed reference, ask for the largest difference of MAEs for the high class ($Y\ge T$) and for its complement separately. Each conditional difference divides the expected weighted change on that class by its expected mass. Different comparisons may use different admissible laws and weights.

## Deliverables

* Derive the exact worst-case change, handling a changing denominator, atoms, thresholds and empty subsets. Distinguish this from selecting labels separately per station, and from averaging conditional worst values obtained at fixed radii.
* Seek an algorithm without discretizing magnitude or drawing labels for each evaluation. Return a supporting plane for a forecast affine in the fitted weights. Verify against direct enumeration of small instances, independent integration or bounded quadrature, and independent perturbations of the resulting planes. Include unequal station weights, clustered events, ties, boundaries, the zero-radius case and freely moving high membership.
* Compare runtime and accuracy to direct discretization. Separate mathematical exactness, finite-precision root finding and numerical optimization error. Relate the result to previous work on uncertain and imprecise labels and on robust decisions.
* Use only generated data for the mathematical checks. The application to real recordings has a separate [plan](protocol-264.md).

The intended contribution is the calculation for a relative conditional score under this label model. Random sets, upper expectation and integrating uncertainty sizes already have a substantial literature.
