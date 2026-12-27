# Can labels recover station links?

**Within each eligible training partition, exact magnitude alone recovered every physical pair in GEOFON without proposing any false pair.** The same rule produced over 44 million candidate links in INSTANCE, of which just 162,964 were true. A theory where labels reveal nothing about which observations belong together applies unevenly across these catalogues.

The [analysis plan](wave-label-plan.md) followed the training inventory and preceded the new forecast errors. We linked two eligible observations from distinct stations if their recorded magnitudes were equal, and separately if they shared a half-unit band. A link was correct when the source events agreed. The matching rule could use the fitting partition and station identifier. Eligibility had already used the true groups. No time, location or waveform entered the rule.

## First stage of the tree encoder at full support

Precision is the share of proposed links that are true. Every true pair had equal stored magnitudes across all [450 summaries](../results/wave/label_links.csv), so recall is 100% where pairs exist. Pairs belong to the **same fitting partition**. Totals sum the three inner parts of each of five outer fits. The same event can recur across fits. The shared design at three deadlines counts only once.

| Catalogue | True pairs | Links from equality | Precision | True high pairs | High links from equality | High precision | High precision from bands |
|---|---:|---:|---:|---:|---:|---:|---:|
| Northern Chile | 65,085 | 208,535 | 31.21% | 20 | 20 | 100% | 83.33% |
| GEOFON | 1,566,048 | 1,566,048 | 100% | 11,313 | 11,313 | 100% | 18.95% |
| INSTANCE | 162,964 | 44,411,654 | 0.37% | 529 | 850 | 62.24% | 35.27% |
| STEAD | 14,889 | 195,205 | 7.63% | 55 | 63 | 87.30% | 39.86% |
| Taiwan CWA | 658,288 | 3,583,870 | 18.37% | 64,930 | 104,346 | 62.23% | 3.53% |

Counts for the high subset use the frozen magnitude cut for each catalogue. In GEOFON, [preparation](../experiments/prepare_geofon.py) preserves the supplied source magnitude as a 32-bit float. This is equality of stored numbers. It says nothing about the precision of a physical instrument. For Northern Chile the 20 high pair appearances come from only nine eligible event appearances.

The comparison changes with the size of the matching pool. The temporal network uses the whole encoder role within a fold. In Taiwan, the same 64,930 true high pair appearances now sit among 186,590 equal-label candidates, giving 34.80% precision. At the quarter budget of the tree encoder, 18,980 among 23,121 yields 82.09%. The [earlier overlap audit](wave-overlap.md) separately measures how much the actual constrained shuffle perturbed group membership. A band match here is just one proposed link. The shuffle must also respect group sizes, distinct stations and other constraints.

## What the result changes

The [theoretical example](wave-match.md) deliberately makes matching ambiguous under the observed labels. In these data, a method with access to exact training labels and the same eligible pool can sometimes reconstruct the real links. A measured advantage over our ordinary and shuffled controls could show practical value for this training procedure. It could not establish that event IDs add information unobtainable by any supervised method.

The tree auxiliary response uses waveform amplitudes. Training labels determine the stratified controls and scarcity panels, and supervise the magnitude readouts and the temporal network. At prediction a single record supplies the waveform. No matching by true label is available or used then.

[Counting code](../experiments/wave_labels.py) · [Unit checks](../tests/test_wave_labels.py). A second calculation using Python tuples and frequency counts reproduced all 40 exact and band candidate and hit totals in the full first stage across the five catalogues and both subsets.
