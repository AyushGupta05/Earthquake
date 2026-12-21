# Could a curve fitted to a single output do as well?

Yes on the historical recordings, if the curve is allowed to use the test labels. On **every** historical catalogue and deadline a nondecreasing recalibration of the ordinary pooled median strictly improved on P58 in both overall and high-label MAE. In contrast, it could do so in only **one of twelve** smaller retraining comparisons. When the same earthquakes were weighted equally, it could do so in **nine of those twelve**. The imbalance between earthquakes with few and many stations matters.

A competitor here is a function of **one scalar score**, with equal inputs receiving equal outputs within a test fold. It can choose any nondecreasing function, separately for every catalogue, fold and duration, after inspecting all of the answers. We ask whether it can reach the P58 errors simultaneously. This is a diagnostic for which information might matter. The procedure is unsuitable for forecasting as it uses the evaluation labels. It differs from [P118](blend-results.md), whose competitors could use several scores but had much more limited freedom to transform them.

## How many cells were outside the competitor's reach?

Count positive lower bounds for the minimum possible worst MAE difference. A larger number favors P58 on this joint comparison. K bounds the increase in output for each unit increase in a score. A slope restriction constrains only the final correction. It says nothing about the stability of the underlying network. Nor does P58 itself have to satisfy the competing slope restriction.

| Input to the competing curve | Archive out of 15 | First four pilots out of 12 | California source out of 3 | Earlier years out of 12 | Later years out of 12 |
|---|---:|---:|---:|---:|---:|
| Pooled median, no slope limit | 0 | 11 | 1 | 0 | 0 |
| Pooled median, K = 2 | 1 | 12 | 3 | 0 | 0 |
| Pooled median, K = 1 | 12 | 12 | 3 | 12 | 12 |
| Reference mixture median | 11 | 11 | 3 | 6 | 6 |
| Equivariant specialist | 12 | 12 | 3 | 6 | 4 |
| P58 anchor | 0 | 8 | 0 | 0 | 0 |
| P58 decision without learned warp | 0 | 11 | 1 | 0 | 0 |
| P58 itself | 0 | 0 | 0 | 0 | 0 |
| Pool, below-cutoff and high MAE | 0 | 11 | 1 | 0 | 0 |
| Pool, both original MAEs with equal event weights | 0 | 3 | 0 | 0 | 0 |

The first two corrected California source fits were applied to each earlier and later panel. The observations are shared between fits. All complements in this table have explicit better solutions except the historical specialist in Italy at 1 s. Its bracket is [−.000000615, −.000000025] and the protocol classifies this as inconclusive. Every bracket met the requested width. The source and destination tests use the same averaging weights as their original studies.

## How much was left on the table?

Entries are lower bounds on the minimum maximum excess for the unbounded-slope pooled median. All explicit upper witnesses were within .000002. Negative entries have strictly better solutions on both MAEs. Positive entries give a lower bound on what the competitor has to lose on at least one. The units are catalogue magnitude.

| Panel | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| [Historical GEOFON](../results/monotone/archive/geofon_frontier.csv) | −.002844 | −.007826 | −.008464 |
| [Historical Chile](../results/monotone/archive/chile_frontier.csv) | −.000833 | −.000635 | −.000632 |
| [Historical INSTANCE](../results/monotone/archive/instance_frontier.csv) | −.004517 | −.004598 | −.004958 |
| [Historical STEAD](../results/monotone/archive/stead_frontier.csv) | −.001063 | −.001188 | −.001109 |
| [Historical CWA](../results/monotone/archive/cwa_frontier.csv) | −.004759 | −.004191 | −.003901 |
| [Pilot GEOFON](../results/monotone/pilot/geofon_frontier.csv) | .009090 | .009536 | .005796 |
| [Pilot Chile](../results/monotone/pilot/chile_frontier.csv) | −.000358 | .001192 | .000837 |
| [Pilot INSTANCE](../results/monotone/pilot/instance_frontier.csv) | .003161 | .003368 | .001844 |
| [Pilot STEAD](../results/monotone/pilot/stead_frontier.csv) | .013703 | .010639 | .011812 |
| [Corrected California](../results/verified/monotone/archive/ceed_local_frontier.csv) | .000134 | −.000327 | −.000438 |

In historical replay a slope limit of two sufficed to beat P58 almost everywhere. GEOFON at 1 s was the exception. Under a slope limit of one the only exceptions favoring the competitor were all three CWA comparisons. These facts motivate a **trainable** bounded-slope control in any further comparison. They do not establish that learning a curve from other events succeeds. The first four smaller pilots are informative about capacity and scarcity, and need full-size replication.

## Computation and check

For a fixed price $\lambda$ form the convex combination of the two populations' normalized weights and solve a weighted absolute-error isotonic regression in each stratum. Sort by input $x$. For finite slopes let $c_i=K(x_i-x_{i-1})$. The dynamic program at current output $t$ is

$$
V_i(t)=w_i|y_i-t|+\min_{t-c_i\le s\le t} V_{i-1}(s).
$$

Represent a convex piecewise linear value function as a constant plus left and right hinges, with all left hinge positions below or equal to all right hinge positions. The minimum in the recurrence translates the right hinges by $c_i$. Add two hinges at $y_i$. While a left position exceeds a right one, exchange equal mass between the two, changing only the additive constant. Recover a feasible solution by projecting the previous minimum into the permitted predecessor interval. For unrestricted slopes retain only the left hinges. Add twice the weight at each response in a tied block before trimming the total block weight from the largest positions. This uses [Rote's weighted median regression](https://page.mi.fu-berlin.de/Rote/Papers/pdf/Isotonic%2Bregression%2Bby%2Bdynamic%2Bprogramming.pdf). [Lipschitz isotonic regression](https://pmc.ncbi.nlm.nih.gov/articles/PMC5815842/) is a pre-existing subject. Neither the one-queue recurrence nor imposing a slope bound is a novelty claim.

Every run checks a second, numerical lower bound. Let $p_i$ be any masses satisfying $|p_i|\le w_i$ and put $P_i=\sum_{j\le i}p_j$. The implementation subtracts the surviving left mass of each observation from its original weight and clips to that box. For a fitted response $f$, summation by parts gives

$$
\sum_i w_i|y_i-f_i|\ \ge\
\sum_i p_i y_i-P_n f_n+\sum_{i<n}P_i(f_{i+1}-f_i).
$$

It suffices to consider fitted values in the response range $[l,h]$ of the stratum, since clipping preserves feasibility and can only help. Bound the last-value term below by $-\max(lP_n,hP_n)$ and each increment term by $c_{i+1}\min(0,P_i)$. With no slope limit an extreme response switches once from $l$ to $h$. The lower bound becomes $\sum_i p_i y_i-hP_n+(h-l)\min P_i$, including the empty and full prefixes and omitting cuts within ties. These bounds hold even if the scalar solver returns only an approximate answer.

Sum the lower bounds across strata and subtract the corresponding P58 risk. This is a lower bound for the joint objective at **any** price. Each fitted curve gives an upper bound from its two actual excesses. With opposing slopes of the price objectives we can also linearly combine the two fitted curves to equalize the interpolated excesses. Convexity of absolute loss makes their maximum a valid upper bound. We evaluate the actual blended prediction. The price search uses the intersection of the resulting lines and occasional bisection.

The [tests](../tests/test_monotone_core.py) compare to direct LPs on 100 problems and check signed masses, ties and zero weights. On the first 540 earthquake comparisons, the largest scalar primal to dual discrepancy was below $8\times10^{-12}$. The largest joint bracket width was below .000002, requiring at most 13 prices.

[Protocol](protocol-120.md) · [Native solver](../experiments/monotone_core.cpp) · [Bounds](../experiments/monotone_core.py) · [Evaluation](../experiments/monotone_audit.py)

~~~sh
python -m experiments.monotone_core
python -m experiments.monotone_audit --scale archive
python -m experiments.monotone_audit --scale pilot --tags geofon chile instance stead
~~~
