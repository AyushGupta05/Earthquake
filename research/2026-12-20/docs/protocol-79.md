# P79. A single potential across all disagreement widths

21 December 2026 at 02:03 UTC. I have seen P78 on three historical networks in four catalogues, 15 networks in all five, and 15 in the disjoint GEOFON pilot. I have not seen three-network Taiwan scores, the other pilots, corrected California or the later years. Keep the previous protocols in force. This is an exploratory test of a mathematical construction. Previous historical outcomes motivated it.

## Estimator

Use the two endpoints a (conservative) and v (raw tilted) of the already fitted compact correction. Use no extra neural predictions for the method. Its P78 reference b is the interpolation fraction \(\gamma=g\sqrt{d/5}\) from a toward v. Estimate one rule per catalogue, outer training fold and deadline using the existing calibration panel. The old compact fit has used these calibration labels already. In P67 these labels are separate from neural training, but still shared by both calibration stages. Use only the current deadline at inference.

For \(l=\min(a,v)\), \(h=\max(a,v)\), choose the output
\[
 \max\{l,\ \max_{1\le j\le K}\min(l+t_j(h-l),c_j)\}.
\]
The fractions are all sixteenths from 0 to 1, plus the prior fraction measured from the lower endpoint. Use independent nonincreasing real c vectors for the two orientations. Fit exactly over c for these fractions, by dynamic programming at the piecewise linear breakpoints. Resolve objective ties with an extremal optimizer, keeping the same convention throughout. Either endpoint, all fractions in the list and every clipped constant are available. An independent companion note will explain the shared convex potential, radial consistency, minimality and statistical cost of this class.

Write \(D_i=w_i|a_i-v_i|\), where w are the original panel weights. Add D by seismic sequence to G. Set
\[
 \eta=\|G\|_2/\sum_{Y_i\ge T}D_i,\qquad
 W_i=w_i(1+\eta\mathbf1_{Y_i\ge T}).
\]
Use zero premium if the denominator vanishes. Let B be the sequence totals computed using W in place of w. Set \(\beta=\min(1/2,\|B\|_2/\|B\|_1)\) or zero if B vanishes. Minimize
\[
 \sum_i W_i \big[|F_i-Y_i|+\beta |F_i-b_i|\big].
\]
The tail premium prices a complete favorable high-label movement at the scale of a single root sum of squared sequence contributions. The second term is a guard against sensitivity to the old calibration labels. It has a worst-case interpretation when the label can change with fixed prices. Neither heuristic constitutes a population certificate.

## What to measure

Use both budgets, historical strict replay, pilot and corrected California where available. Main P79 is the deterministic midpoint of the least and greatest fitted rules when there are multiple minimizers. Convexity preserves the scalar design comparison. For a unique fit this does nothing. If all movements vanish, keep a. Retain the extremal solutions separately. Compare against the original mixture, equal pool, eqdgr, P58 or P69, P78 and available matched free controls. Keep the standard record, event, coverage, harm and crossed error checks.

Controls use no penalty, no high premium, equal relative weight of the two normalized risks, one global interpolation optimized on the exact same loss, a common cut per orientation, a half step from the prior, and the simpler pair consisting of P78 and eqdgr with its prior at P78. Include a fixed-prior sensitivity and the analogous rule restricted to a and the full issued forecast if practical. Keep failures. Check agreement with exhaustive optimization on small instances, a variety of off-grid labels, exact orientation cases, ties, invariance, Lipschitz continuity, consistency under shrinking a pair toward its fitted output, and the stated discrepancy bound. Test the real-valued extremal rules themselves for structural properties. A convex mixture of two resolvents can lose radial consistency.
