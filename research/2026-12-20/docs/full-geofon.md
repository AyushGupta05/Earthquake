# First full-width independent retraining run

[Training design](protocol-67.md) · [Reproduction](fresh.md) · [Completion record](../results/fresh/full/run-geofon/status.json) · [All 36 comparisons](../results/fresh/full/run-geofon/comparisons.csv) · [Full ledger](../results/fresh/full/matched/geofon_ledger.csv)

P58 and P66 each reduced both all-record and M7+ error at 1, 3 and 5 seconds in GEOFON. Both beat the original three-mixture baseline, the fifteen-mixture control, equal pooling, the equivariant distance head, the mixture distance head and the ordinary residual control **at each deadline**. The simpler tilted endpoint beat both proposed rules on both metrics at all three deadlines. That last comparison is central to the interpretation.

## Same information, more training

The run used 135 independently initialized full-width networks, all eligible records from the neural training folds and ten epochs. Fifteen networks supplied five types of prediction with three initializations each. Twelve further mixture fits completed the fifteen-mixture control in each of five held-out sequence folds. The [role counts](../results/fresh/full/matched/geofon_splits.csv) show 18,432–18,878 training records and 5,848–6,293 calibration records per fold. There were only 9 or 10 high sequences available to calibrate a given rule. Across folds, 562 of 31,020 recordings reached M7+, corresponding to 50 events in 46 sequences.

| Method | 1 s overall / M7+ | 3 s overall / M7+ | 5 s overall / M7+ | Mean change overall / M7+ |
|---|---:|---:|---:|---:|
| Three mixtures | .55631 / 1.60847 | .49508 / 1.41110 | .46625 / 1.29516 | reference |
| P58 | .53570 / 1.38934 | .46833 / 1.11690 | .43969 / 1.00191 | −4.93% / −19.04% |
| P66 | .53535 / 1.38930 | .46795 / 1.11684 | .43930 / 1.00204 | −5.01% / −19.04% |
| Tilted endpoint | .53469 / 1.38161 | .46734 / 1.10304 | .43875 / .98887 | −5.13% / −19.86% |

Both criteria held when weighting events equally and after deleting any one sequence. The reported family-adjusted upper bounds on the two changes were below zero at all three deadlines for P58 and P66 versus the mixture. Treat those intervals as descriptive. Model development used these same earthquakes and many rules were explored. The worst changes along the 95–99% empirical residual CVaR curve were negative as well. At the same time P66 increased individual M7+ absolute errors by more than 10⁻⁷ for **77, 58 and 65 recordings** at the three deadlines. A point improvement is no guarantee for a single station.

The [single-station check](../results/fresh/full/matched/geofon_station.csv) compared individual and batched predictions. The maximum discrepancies were below 10⁻⁶ for mix, P58 and P66. Training used local Apple silicon. A separate, untouched future population and full-width runs on the other four catalogues are still needed to support a broad claim. The overview's all-five flag is false because this is a one-catalogue run.

From the study directory after restoring the P67 inputs, run

```sh
python -m experiments.fresh_pipeline --scale full --tags geofon --device mps
```

This writes a new [network log](../results/fresh/full/matched/geofon_network.csv), calibration settings, comparisons, station checks and status under the selected working directory. Verify all checkpoint and run hashes before reusing a cache. Backend or numerical changes can affect forecast bytes. The matching reported results were copied to the research tables after verification.
