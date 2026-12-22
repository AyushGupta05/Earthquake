# Numerical checks on switching for fair signs

[Question](protocol-195.md) · [Proof and assumptions](binary-switch.md) · [Code](../experiments/binary_switch.py) · [Checks](../results/binary_switch/checks.csv) · [Bounds](../results/binary_switch/bounds.csv)

A threshold of at most 10.35 suffices in the proposed single-product result for a quarter variance budget. The new obstruction for an arbitrary collection of products already reaches **15.33** at 64 fair signs. Forcing full correction at the indicated configurations costs a variance ratio of at least 0.31075 at that level. The scale 77.28 in the same row is a sufficient threshold from the upper bound. The two estimates do not determine the exact minimax threshold. The single-product and mixture requirements are different.

We enumerated every configuration of two to five signs. For each fixed pattern of forced weights we solved for the remaining weights by minimizing a quadratic function of the signed flow subject to box constraints. We compared the resulting scores with exact rational calculations where available.

| Design | Cases | Comparison |
|---|---:|---|
| All sets of counts of the remaining signs | 60 | Maximum absolute difference in variance ratio below 2.3 × 10⁻¹⁶ |
| Random individual edge constraints | 48 | Exact sorted-score check on the 24 smallest examples with two or three signs, variance difference below 1.2 × 10⁻¹⁶ |
| Count thresholds with an optional gate, generated from a common distribution | 34 | No ratio fell short of its lower bound, minimum slack zero |

The checks establish agreement on these fixtures. The mathematical problem permits a known fair-sign law. Neither numerical agreement nor the order bound supplies a guarantee for earthquake sequences. In the regression panels, [clipping each test before averaging](resolvent-results.md) can give a useful empirical comparison without requiring that the mixture switch completely.

Run `python -m experiments.binary_switch` from the study directory.
