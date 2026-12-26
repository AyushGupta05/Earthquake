# The price of resolving very close threshold events

[Protocol](protocol-106.md) · [Event comparison](../experiments/expiry.hpp) · [Regression tests](../tests/test_close_expiry.py) · [Predictions compared](../results/precision_values.csv) · [Tables compared](../results/precision_tables.csv)

The first P105 run stopped when increasing an allowance lowered a held-out estimate by about .00000329 on cpuActiv. At a calibration point where the two endpoints were adjacent floating-point numbers, the true expiration was between them. Rounding it onto the left endpoint skipped a constraint. Both continuous solvers used that operation. Their revised event comparison carries the residual of addition. Products, quotients and output forecasts remain finite precision.

We repeated P101 and P103 at both budgets for the five original catalogues and all three pilots available at that time (GEOFON, Chile, INSTANCE). The same precision rule applies to subsequent runs. For the primary and locked outputs there were **883,267 differing values out of 133,884,768 comparisons** over 64 arrays. The largest difference was $1.928\times10^{-13}$ or less, in the GEOFON fifteen-member pilot for P101. We also re-ran all the previously available P104 comparisons. The checksums changed for 198 of 230 original tables, including design diagnostics. The largest numeric difference in the reported ledgers, control comparisons, paired tests, alerts and hindsight oracle tables was below $9.1\times10^{-14}$. No joint pass, uncertainty pass, individual high-label harm count, crossing count, oracle win or tie changed in these files. The array digests cover contiguous numerical bytes. The CSV digests cover the corresponding files. Some much larger differences in calibration diagnostics are real. For instance, a ratio whose denominator approaches zero can become infinite.

## A limit on interpreting the mathematical claim

We separately reconstruct the costs of **the rounded predictions actually issued** on every elementary interval, including those a few floating-point steps wide. Flag costs higher than $10^{-11}$ of original weight for P101 or more than $10^{-11}$ above the corresponding P103 allowance. The count here refers to intervals over all folds and deadlines. “Fits” counts fits with any flagged interval. “Width” is an upper bound on the largest sum of flagged widths in any one fit. These figures describe calibration on the historical five and the first three retrained pilots. They do not count held-out errors.

| Method | Panel | Networks | Fits | Intervals | Width below |
|---|---|---:|---:|---:|---:|
| P101 | Historical | 5 | 26/75 | 35 | 2.67e−15 |
| P101 | Historical | 15 | 19/75 | 22 | 1.78e−15 |
| P101 | Pilots | 5 | 15/45 | 18 | 1.78e−15 |
| P101 | Pilots | 15 | 12/45 | 15 | 1.12e−15 |
| P103 | Historical | 5 | 24/75 | 33 | 2.23e−15 |
| P103 | Historical | 15 | 8/75 | 11 | 2.89e−15 |
| P103 | Pilots | 5 | 14/45 | 18 | 1.78e−15 |
| P103 | Pilots | 15 | 8/45 | 14 | 2.67e−15 |

No flagged interval had width above $10^{-11}$. Even including all controls and locked predictions, the largest integrated positive excess was below $2.53\times10^{-16}$ for P101 and $1.28\times10^{-19}$ for P103. A transformation concentrating enough slope in one of these intervals could still detect a violation. The exact statement is a theorem in real arithmetic. The tested floating-point implementation provides an approximation with these limitations. This correction supersedes the earlier statement about zero primary training violations in [the results](continuum-results.md).

The original P105 failure did not recur on any of the 28 regression datasets. This removes the observed nesting failure without certifying all possible inputs or hardware. See [the post-correction transfer results](allowance-results.md).
