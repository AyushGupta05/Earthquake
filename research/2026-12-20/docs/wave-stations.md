# Do the training links connect the stations they need to compare?

26 December 2026, before opening waveform errors. This final training-support check applies the [station contrast argument](wave-theory-peers.md) to the earlier [auxiliary-task design](wave-diagnostic-plan.md). It does not add a forecast, a new pass criterion or a choice of method.

## Calculation

Consider a dictionary with one free scalar offset for each station. Use exactly the P67 encoder fitting sample E. In inner rotation $k$, the first-stage contrast uses part $(k+1)\bmod3$. Form a graph whose vertices are the stations in its eligible groups and whose edges join stations appearing together in any one group. Construct this graph for the real and the shuffled memberships separately. Count vertices, components, size of the largest component and rank of the contrast design. The rank equals the number of vertices minus the number of components. Two offsets have an identifiable difference precisely when their two stations are present and connected, under this finite additive model.

Evaluate the graph on the physical groups with at least three stations in each of the two other inner parts. Part $k$ is the held auxiliary diagnostic set. Part $(k+2)\bmod3$ supplies the physical groups for true distance training. Keep both lists of physical query groups fixed between graph comparisons. The shuffled distance fit uses pseudo-groups, so this second calculation describes support for the same physical contrasts, not the target that arm actually fits.

Within each query group count all unordered pairs of distinct stations. Report the numbers with both stations present and with both present in one connected component. Repeat for pairs in which both labels are high. Use all five catalogues, all five outer refits, four training budgets and three inner rotations. The assignments are common across deadlines. Empty denominators are undefined. Sum counts before forming proportions. A station pair may occur many times and pairs within an event are dependent. Check separation of the sequence roles. Do not release identifiers.

## Limits

The model does not give every station a free parameter. It takes continuous shape features and station descriptors. Its statistical sharing can extrapolate to an unseen station while its fitted function class can impose offsets that the contrasts alone do not determine. Graph connectivity cannot certify accurate prediction or quantify finite-sample variance. An edge between two stations observed in a shuffled group does not mean they share a physical source. The point is to separate support for a contrast from the existence of a physical link.

## Measured support

At full training support, the physical contrast graph connects **67.95% of eligible held pairs in INSTANCE and 67.69% in STEAD**. There are two ways to lose a contrast. In INSTANCE only 69.23% of the pairs have both stations in the graph at all. In STEAD each graph has between 63 and 102 components. The shuffled graph sometimes connects more pairs than the physical graph, despite lacking many genuine links.

The following percentages use all physical query pairs in the specified groups as their denominator, including those with an absent station. Ranges cover the 15 fitting partitions per catalogue. Held pairs are counted in eligible physical groups of at least three stations in part $k$. High pairs require both labels high. True and shuffled are connected percentages for the corresponding amplitude graph. Seen requires both endpoints to occur in the graph.

| Catalogue | Stations | Components | Held pairs | Seen % | True % | Shuffled % | High pairs | High seen % | High true % | High shuffled % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| N. Chile | 21–22 | 1 | 35,384 | 99.97 | 99.97 | 99.97 | 15 | 100.00 | 100.00 | 100.00 |
| GEOFON | 511–588 | 1–5 | 1,565,730 | 96.95 | 96.90 | 96.95 | 11,313 | 99.00 | 98.98 | 99.00 |
| INSTANCE | 195–516 | 1–4 | 142,854 | 69.23 | 67.95 | 69.23 | 501 | 72.46 | 72.46 | 72.46 |
| STEAD | 457–538 | 63–102 | 4,407 | 72.04 | 67.69 | 67.67 | 35 | 65.71 | 60.00 | 54.29 |
| Taiwan | 170–182 | 1 | 655,894 | 99.50 | 99.50 | 99.50 | 64,925 | 98.94 | 98.94 | 98.94 |

In the physical groups used for the second-stage fit, coverage can differ because the preceding amplitude model used a different partition. The next table shows the same query groups for both graphs. Q and R refer to the quarter and dispersed-record budgets on held groups, as in the [record control](wave-exposure.md). A dash marks a zero denominator.

| Catalogue | Distance all true % | Distance all shuffled % | Distance high true % | Distance high shuffled % | Q held high pairs | Q connected true % | R held high pairs | R connected true % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| N. Chile | 99.98 | 99.98 | 100.00 | 100.00 | 3 | 100.00 | 0 | – |
| GEOFON | 97.22 | 97.24 | 97.52 | 97.70 | 2,938 | 98.91 | 429 | 95.34 |
| INSTANCE | 74.56 | 74.60 | 67.07 | 67.07 | 202 | 72.77 | 93 | 66.67 |
| STEAD | 67.14 | 68.01 | 51.43 | 57.14 | 13 | 84.62 | 0 | – |
| Taiwan | 99.60 | 99.60 | 99.02 | 99.02 | 18,978 | 97.01 | 10,902 | 98.18 |

The [aggregate file](../results/wave/stations.csv) contains 600 rows. For each query role, 254 rows have no high pairs. The two arms use the same physical queries. A second calculation using a union of station sets and direct counts agreed on all 600 rows. The analysis evaluates training support in a simplified dictionary model. It does not evaluate outer test performance or impute a value where a query is missing.

## Reproduce

Run the [four synthetic checks](../tests/test_wave_stations.py) and the [audit](../experiments/wave_stations.py) from the [replay environment](wave-reproduce.md). The latter needs the original pilot files. It checks the E assignments, controls and sequence separation before producing the counts.

~~~sh
python -B -W error -m unittest discover -s tests -p test_wave_stations.py
python -B -W error -m experiments.wave_stations
~~~
