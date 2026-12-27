# Completion note for the one fallback

27 December 2026 · [Original schedule and decision rules](wave-protocol.md) · [Matched controls](wave-controls.md) · [Pairing result](wave-a.md)

**The original 12-hour window ended with the fallback incomplete.** The original clock ran from 26 December 13:54:17 UTC to 27 December 01:54:17 UTC (07:24:17 IST), including reporting. A subsequent request to continue reopened the unfinished work after that cutoff. The original clock has not been reset. The complete fallback will be reported as a later completion. It cannot count as a result obtained within the initial window.

## Evidence at resumption

- The initial [pairing decision](../results/wave/a_decision.csv) and all five controlled experiments had been completed and published. The A seal and aggregate digest verified again. The frozen decision required switching to B.
- 199 of 200 B jobs had written completion records. These include all 50 encoder jobs and 149 of 150 sets of readouts. The last of those 199 records was written at 2026-12-26 23:26:56 UTC. The signed control for INSTANCE, outer fold 4 (zero-based), at five seconds had only a settings file. No B aggregate scores or seal existed at resumption. The original partial directory and log were preserved privately.
- Only that readout job was completed, using the three stored encoders for the same fold and the original features, seeds, roles and training budget. The launcher reread the other completed jobs in that fold. Their model files and forecasts were left in place. The saved settings and those of the recovered job are byte-identical. Their SHA-256 is `bc373bd6b13e1ce32166185739b57780cd937fc73bf77d4f9b27f60e83ee2aeb`.
- The final job completed at 2026-12-27 05:35:19 UTC. Times above are from local file metadata, and are descriptive. The release seal at 2026-12-27 05:35:36 UTC binds the complete panel of 75 fold-by-time records and 750 saved states before scoring. Both seals must verify. The reserved Chile evaluation remains closed.

The [B ledger](../results/wave/seal_b.csv) has SHA-256 `dfd7fda26d60a79c497dd973fb2b4608a1b4e6ba4481493b643f0f8cc376d557`. This note and the ledger are committed together before producing any B evaluation errors. The study uses historical panels. The ledger does not create an independent test. The candidates, thresholds and stopping rule are unchanged. No other model will be fitted.
