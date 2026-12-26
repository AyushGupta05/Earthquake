# P258. When can a randomized label be replaced with one value?

22 December 2026 at 11:26 UTC. The P256 numerical checks and pilot, historical, earlier and full GEOFON sweeps are complete. This follow-up is mathematical. It makes no new empirical claim on earthquakes. It was motivated by the exact label reduction in [P256](protocol-256.md) and by comparing several tail sizes together in [P240](paired-shortfall.md).

Consider two reports on every row with a common interval of possible labels. Maximize the difference in spectral risks after replacing every row by a distribution on its label interval. Spectral weights are nonnegative and nonincreasing when errors are sorted from largest to smallest. Compare with requiring one deterministic value per row. Only the maximizing choice of **labels** is randomized. There is no randomization of the two forecasts or of the risk function.

Proposed questions and checks

* Characterize which ordinary outcome losses allow replacement of label distributions by points at any fixed expected shortfall level, and which combinations of losses and spectral weights allow this for general spectral risks.
* Test absolute error, asymmetric and transformed distances, a smooth nonlinear outcome loss, the ordinary mean, a single tail level, a mixture of levels, an exponential weight, a linear weight and smooth weights on each side of the predicted boundary. Include finite counterexamples and quantitative gaps.
* On small examples compute exact optima over a fixed grid of labels for the deterministic comparison. Draw arbitrary randomized labels whose support lies on the grid. Distinguish the case when the grid itself omits an important point of the label interval. For the interval result ensure the deterministic comparison has the required additional label options, or explicitly construct a deterministic replacement in the continuum and independently verify it. Check the ranked-atom integral directly.
* Stress the proof with weights that vanish, constant regions, tied losses, ordered but nonlinear distances, unequal base masses and changes in both orderings. Check the explicit mixture at 1% and 5%, the linear case and the squared error example directly. No Monte Carlo success will be interpreted as proving necessity or sufficiency.

The ordered-segment condition, proposed rank inequalities, and specific examples were derived before these checks. Literature searches have not established priority.
