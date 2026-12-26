# Do the training links connect the stations they need to compare?

26 December 2026, before opening waveform errors. This final training-support check applies the [station contrast argument](wave-theory-peers.md) to the earlier [auxiliary-task design](wave-diagnostic-plan.md). It does not add a forecast, a new pass criterion or a choice of method.

## Calculation

Consider a dictionary with one free scalar offset for each station. Use exactly the P67 encoder fitting sample E. In inner rotation $k$, the first-stage contrast uses part $(k+1)\bmod3$. Form a graph whose vertices are the stations in its eligible groups and whose edges join stations appearing together in any one group. Construct this graph for the real and the shuffled memberships separately. Count vertices, components, size of the largest component and rank of the contrast design. The rank equals the number of vertices minus the number of components. Two offsets have an identifiable difference precisely when their two stations are present and connected, under this finite additive model.

Evaluate the graph on the physical groups with at least three stations in each of the two other inner parts. Part $k$ is the held auxiliary diagnostic set. Part $(k+2)\bmod3$ supplies the physical groups for true distance training. Keep both lists of physical query groups fixed between graph comparisons. The shuffled distance fit uses pseudo-groups, so this second calculation describes support for the same physical contrasts, not the target that arm actually fits.

Within each query group count all unordered pairs of distinct stations. Report the numbers with both stations present and with both present in one connected component. Repeat for pairs in which both labels are high. Use all five catalogues, all five outer refits, four training budgets and three inner rotations. The assignments are common across deadlines. Empty denominators are undefined. Sum counts before forming proportions. A station pair may occur many times and pairs within an event are dependent. Check separation of the sequence roles. Do not release identifiers.

## Limits

The model does not give every station a free parameter. It takes continuous shape features and station descriptors. Its statistical sharing can extrapolate to an unseen station while its fitted function class can impose offsets that the contrasts alone do not determine. Graph connectivity cannot certify accurate prediction or quantify finite-sample variance. An edge between two stations observed in a shuffled group does not mean they share a physical source. The point is to separate support for a contrast from the existence of a physical link.
