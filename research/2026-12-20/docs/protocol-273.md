# P273 · Test the one-response score and its limits

The proposed [distance score result](distance-score.md) is written down. GEOFON, Chile and STEAD are known from the P269 and P272 comparisons. This step uses synthetic outcomes only.

Compare every ordered pair of distributions on −1, −.25, 0, .25 and 1 with masses in eighths. Use the lower minimizing weighted median, training high weight four, downstream high weight two. Evaluate direct expected scores and losses against the decomposition into CRPS excess and tilted regression excess. Check the decision bound for absolute powers .25, .5, .75, 1 and 2, and include the signed and zero responses. Check both directions of the divergence comparison for absolute distance.

Test sequences for all four rates, the signed counterexample and the reflected negative-half smoothness argument. Include a dyadic discretization for the critical square root with exactly calculable CDF discrepancy. Show actual gaps, CDF discrepancies, scaled errors and ratios to the predicted rate for increasing resolution. These numerical examples can refute an algebraic step. They cannot prove a uniform rate.
