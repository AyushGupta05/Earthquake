# How much reweighting would overturn an improvement?

[Protocol](protocol-247.md) · [Code](../experiments/sequence_radius.py) · [P245](class-results.md) · [P246](pool-results.md) · [All results](../results/sequence_radius)

**On the observed samples**, all 30 main P245 comparisons against the three mixtures survive multiplying each earthquake sequence's recording weight by any factor between 1 and 1.25. This holds separately for all, high and low MAE. Giving every sequence **equal total mass before making these changes** yields 24 of 30, counting all three criteria together. These calculations apply to the recorded earthquakes and cannot establish that the method will help a new earthquake.

## Exact radius

Within a chosen population, give every recording its initial mass, normalized to sum to one. Sum the change in absolute error multiplied by its mass within each sequence. Write H for the sum of the positive sequence totals and B for minus the sum of the negative totals. For any weight multipliers in $[1,R]$ the worst numerator of the change is
\[
                 RH-B.
\]
It is attained by multiplying all harmed sequences by R. The denominator of the reweighted mean stays positive. Hence the critical ratio is **B/H** for $H>0$. Values below one mean the sign is already wrong. At equality the change is zero, acceptable overall or on below-threshold error, insufficient on high error. With no harm the radius is infinite, except for a strict comparison with no benefit either, which gets zero. We repeat with the same starting mass for every represented sequence within each class. This reweighting allows arbitrary dependence of harm and weight on the evaluation data.

## Which changes are stable?

Counts out of 15. Each cell of the table requires simultaneous non-increase of the all-record and low MAEs and strict improvement on high labels for every change with R = 1.25. Each row uses the indicated baseline for **all** checks.

| Candidate vs baseline | Smaller by recording | Smaller by sequence | Historical by recording | Historical by sequence |
|---|---:|---:|---:|---:|
| P245 vs mixture | 15 | 13 | 15 | 11 |
| P245 vs equal pool | 15 | 12 | 4 | 4 |
| P246 vs mixture | 15 | 14 | 12 | 12 |
| P246 vs equal pool | 15 | 12 | 8 | 7 |

Against the mixtures, the smallest P245 recording-weight radii on the smaller panel were 2.054 overall, 70.84 high, 1.695 low. Historical minima were 1.851, 29.61 and 1.805. Equal sequence weights change the result. At one second [historical CWA](../results/sequence_radius/archive/cwa_P245_radius.csv) already lost on low MAE at R = 1 with these weights. [STEAD](../results/sequence_radius/archive/stead_P245_radius.csv) had a low-class radius of 1.24984 at three seconds. The smaller retraining missed only on low MAE in [CWA](../results/sequence_radius/pilot/cwa_P245_radius.csv) at one and three seconds.

Requiring all six checks including both weightings, P245 against the mixtures passed all three deadlines separately on full GEOFON, Japan time, Japan rotation, USGS capped and uncapped and [corrected California](../results/verified/sequence_radius/archive/ceed_local_P245_radius.csv). P246 against the pool lost one on capped USGS and one in California. Capped USGS with the larger test still lost one. The extra populations are useful challenges but are partly overlapping.

## Measuring the same risks against the larger ensemble

We recomputed the complete paired ledger directly against the equal 15-network pool. The MAE pair column checks only the two primary errors. The next columns add the entire worst-residual band or simultaneous descriptive limits, each separately. The last column gives pooled reductions by recording–deadline pair. A positive value denotes an increase in error.

| Candidate and panel | MAE pair | With residual band | With uncertainty limits | Average overall / high | Pooled overall / high |
|---|---:|---:|---:|---:|---:|
| P245 smaller | 15 | 13 | 8 | −4.73 / −30.61 | −4.02 / −7.98 |
| P246 smaller | 15 | 14 | 9 | −4.79 / −29.31 | −4.26 / −6.96 |
| P245 historical | 7 | 3 | 4 | −.68 / −14.17 | +.45 / −2.40 |
| P246 historical | 13 | 6 | 7 | −1.00 / −7.41 | −.11 / −.44 |

The percentage averages above use all 15 cells, including failures. On the smaller panel, P246 increased the largest residual mean difference by .00216 magnitude in [INSTANCE at three seconds](../results/sequence_radius/pilot/instance_P246_pool.csv). Giving each sequence equal weight also overturned the overall improvement in [Taiwan at three seconds](../results/sequence_radius/pilot/cwa_P246_pool.csv). The 15/15 MAE result alone omits these failures. Against this pool, P246 introduced 19,134 false and 14,941 true crossings on the smaller panel, and 887 false and 798 true crossings historically.

## Could we simply shrink the correction?

Start at the equal pool and move the same fraction of the way to the reported forecast on every recording. Count tests that pass both primary MAEs against **both references at once**. Fractions here apply after the constraints. Only endpoint one represents the actual method. We additionally included P245 to check whether any pattern was specific to P246.

| Procedure and panel | Zero | 1/8 | 1/4 | 1/2 | 3/4 | Full |
|---|---:|---:|---:|---:|---:|---:|
| P245 smaller | 0 | 13 | 15 | 15 | 15 | 15 |
| P246 smaller | 0 | 12 | 14 | 15 | 15 | 15 |
| P245 historical | 0 | 11 | 9 | 9 | 9 | 7 |
| P246 historical | 0 | 10 | 11 | 11 | 11 | 11 |

A small positive fraction does not by itself establish improvement. For P246's [historical Italian one-second result](../results/sequence_radius/archive/instance_P246_fraction.csv), even an eighth increased all-record MAE by .000000253 magnitude against equal pooling. This specific direction needs more than scalar shrinkage on our tested grid.

## Reproduce

Run `python -m experiments.sequence_radius` after [P246](pool-results.md#reproduce), with the same arguments and working directories. The command reads saved decisions only, checks each endpoint against the original paired differences and pass flags, and emits the pool, radius and fraction tables. The two experimental panels share their evaluation recordings. All comparisons here follow earlier inspection of those data.
