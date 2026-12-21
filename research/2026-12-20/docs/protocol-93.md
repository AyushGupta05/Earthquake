# P93. Two additional free members

21 December 2026 at 04:40 UTC. Motivation and disclosed pilot observations follow. This design is exploratory. I saw that P69 and the P90 residual direction cannot reach the Chile 1 s baseline with any common attenuation in the retrained pilot. Before writing this I also checked, using the GEOFON and Chile pilots, two midpoints involving P69. Both hit all six targets in these datasets. I have seen standalone homogeneous and heterogeneous scores in the historical data. I have not inspected the historical midpoint results, any P93 minimax fits or fresh Italy, STEAD and CWA pilot errors.

## Forecasts available at a deadline

Use the designated P69 triplet and the original three free mixture members. One is shared. This makes five distinct networks per example. Label their outputs as follows.

* m is the median of the three equally weighted free histograms.
* u is the P69 correction from the three free histograms, using the same stored homogeneous free rule as in P69.
* v is the designated P69 correction using free seed 0, distance-supervised mixture seed 1 and distance-supervised equivariant seed 2.

Each uses the current station and the current prefix. Recover the two missing free members only on the calibration records, with the P69 model, batch size, magnitude bins and preprocessing. Check the common member against the earlier P71 file and compare retrained-pilot free histograms with the P67 averages. Replay the two stored correction policies. Their compact rules pool histograms with double accumulation and round to single precision. The reference m accumulates in single precision. Keep the individual held-out outputs of P69 unchanged. Check outer split separation and identities before use.

## Primary learned method and simpler comparisons

P93 fits the P89 minimax rule with m as its starting point and v as the alternative. The design uses the same weighted all-record and high-label groups and sequence penalty as P90. Four equal fractional steps, at most 64 iterations, tolerance 0.0001. Reuse the same panel as in P69. Its upstream correction uses these labels. All empirical guarantees are on this panel alone. No residual regressor, additional neural fits, catalogue-specific tuning or second-stage decisions from test scores.

Compare the unmodified endpoints, the original equal triplet pool, equal point averages of m and v or u and v, quarter and three-quarter moves from m, and the equally weighted mean of m, u and v. Include the same solver with u as starting point, scalar and orientation-only controls on m and v, no charge, overall MAE alone, and a half average between the fitted m-to-v rule and that pair's simple midpoint. Test whether protecting every possible high label helps by projecting P93 to the interval of actions that can never hurt a high label relative to m, leaving it at m when m is at or above the large-label threshold within the forecast domain. Record this protective variant separately.

Score both MAEs relative to the original three-mixture m at 1, 3 and 5 s across the five historical catalogues, and separately for the independent-training pilots as they become available. Record the unrounded joint pass, harms, changes at M4 and the catalogue cutoff, clustered uncertainty, event and residual checks. Include simple estimates and learned estimates together even if the equal midpoint is better. Check single-record versus batch implementation of the new step and compare all available larger controls. This experiment compares a five-network method with the original three-network target. A fair five-network claim would require further matched controls.
