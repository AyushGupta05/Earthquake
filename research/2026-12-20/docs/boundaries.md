# When a lower error changes a warning decision

This is a comparison of station magnitude thresholds. Actual alerting involves other stations, motion, latency, location and decisions that vary by user. These numbers do not establish warning utility.

[P83](protocol-83.md) counts crossings from the forecasts themselves. It confirms that the original ledger counts of new false and lost true crossings refer to the **catalogue-specific threshold T**. Its alert flip count has a different definition, a change in the side of 3.95. See [the correction to the fourth deposit](fresh-results.md#correction-to-the-fourth-deposit).

## How many predictions cross a boundary?

[P82](interval-results.md) compared with the original three-mixture forecast. The unit is a record and a deadline. Each row pools the five strict replays. T denotes M7 for GEOFON, M6 for Chile and M5 elsewhere. There are 260,583 high-label decisions in 11,647,791 total. Entries in the last four columns are gross changes. A lost false crossing is a benefit.

| Networks | Forecast / label | Flips | Added true | Added false | Lost true | Lost false |
|---|---|---:|---:|---:|---:|---:|
| 3 | T / T | 33,840 | 10,167 | 10,670 | 6,031 | 6,972 |
| 3 | 4 / 4 | 138,179 | 35,610 | 36,819 | 30,313 | 35,437 |
| 3 | 3.95 / 4 | 146,717 | 33,452 | 41,412 | 29,354 | 42,499 |
| 15 | T / T | 25,509 | 8,124 | 7,392 | 4,284 | 5,709 |
| 15 | 4 / 4 | 101,893 | 27,548 | 24,234 | 21,410 | 28,701 |
| 15 | 3.95 / 4 | 107,797 | 25,623 | 26,889 | 21,043 | 34,242 |

On labels below 3.5, the count reaching 3.95 went from 48,891 to 49,148 for the three-network experiment and from 48,889 to 46,480 for the 15-network one. The underlying mixture predictions were reconstructed in different calculations. Tiny differences near a threshold can flip a binary report.

## Which behavior can we preserve?

Project the prediction back onto the reference side of each of 3.95, 4, T−.05 and T. A strict upper edge is implemented using a representable value below it. Use the free mixture (mix) or the equal distribution pool (pool) as reference. The cost of reproducing a mix decision with a three-likelihood system is two additional networks. The 15-network system already includes all three free networks.

A stronger restriction also protects **every possible high label**. When the reference \(r\ge T\), a true label equal to r makes any change worse. Return r. For \(r<T\), with the T side fixed, every admissible prediction z is below T and
\[
 |z-y|-|r-y|=r-z \qquad (y\ge T).
\]
Thus protection is equivalent to keeping only upward movements. This is exact for continuous labels. Projection costs no additional supervised fit. The implication applies only to that reference, threshold and error. Overall MAE can increase.

| Budget after protection | Restriction on P82 | Pass vs mix | Pass vs pool | Event pass vs mix | High harm vs mix | High harm vs pool |
|---:|---|---:|---:|---:|---:|---:|
| 3 | None | 15 | 15 | 14 | 120,308 | 65,596 |
| 3 | Pool sides | 15 | 15 | 14 | 121,043 | 65,432 |
| 3 | Pool sides and every high label | 15 | 9 | 12 | 122,662 | 0 |
| 5 | Mix sides | 15 | 15 | 14 | 119,668 | 75,565 |
| 5 | Mix sides and every high label | 13 | 3 | 4 | 0 | 79,123 |
| 15 | None | 15 | 15 | 15 | 116,018 | 66,149 |
| 15 | Pool sides | 15 | 15 | 15 | 116,781 | 65,983 |
| 15 | Pool sides and every high label | 15 | 12 | 14 | 119,023 | 0 |
| 15 | Mix sides | 15 | 11 | 15 | 115,572 | 74,375 |
| 15 | Mix sides and every high label | 15 | 3 | 9 | 0 | 79,515 |

The pass columns count cells out of 15. Event pass weights events equally within a cell. Harm counts include arbitrarily small positive changes. For example, 120,306 of the first 120,308 exceed the standard \(10^{-7}\) ledger tolerance. The five-network high-protected method missed overall MAE on Taiwan by .000530 at 1 s and .000104 at 3 s. The 15-network protected method improved 82,196 individual high decisions with none harmed relative to mix. Both residual tail means (worst 5% and worst 1%) were no higher in all 15 cells. It still missed six event-weighted comparisons.

For independent GEOFON pilot training, each P82 restriction passed all three deadlines against mix and pool. There were 1,490 and 1,519 improved high decisions under the respective five- and 15-network mix protections. This comparison uses only one previously explored catalogue. Threshold protection does not ensure invariance of other decisions or of a downstream warning pipeline.

[Audit code](../experiments/boundary_audit.py) · [Three-network replay](../results/boundaries/three-prefix) · [15-network replay](../results/boundaries/prefix) · [Three-network pilot](../results/boundaries/three-pilot) · [15-network pilot](../results/boundaries/pilot)
