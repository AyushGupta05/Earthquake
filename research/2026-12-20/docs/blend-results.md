# Can averaging the available forecasts explain P58?

Give a competitor all of the true test magnitudes. At each duration let it choose weights on the ordinary mixture median, the heterogeneous pool median and the equivariant specialist median. It can change weights from fold to fold. The competitor has to reach the published P58 means **on both endpoints at once**.

* **Without an intercept** this was impossible in all 15 historical comparisons. With a separate free intercept per fold it was impossible in 10 of 15. In the other five there is a blend strictly better on both endpoints.
* In four smaller training pilots, even the best offset and weights on **all five neural head medians and the pooled median** fell short in 12 of 12. Adding an ordinary correction and another mixture made from fifteen like networks still left positive gaps in all twelve.
* On the same twelve pilots, even if we let each recording choose *any* prediction between the minimum and maximum of the original three point forecasts using the true magnitude, its high-label MAE was worse than P58's. In historical replay this happened just **once**. That difference is central to interpreting the pilots. Smaller models can all undershoot together. The extra range offered by P58 could matter much less at full training budget.

None of the hindsight predictors is deployable. They test explanations for an observed gain. Being outside this set does not imply P58 is uniquely good, nor does it identify which ingredient caused a gain. The wider [P29 catalogue-level comparison](protocol-29.md) used a different basis. Here we emphasize stronger freedom across folds and unrestricted additive shifts.

## Reading the numbers

For each stratum $g$ let $X_i$ be a vector of point estimates and let $q_i$ be P58. For nonnegative weights $w_{ci}$ on the rows of each metric, normalized **across all strata**, define

$$
D_c(a,b)=\sum_g\sum_{i\in g}w_{ci}
\left(|X_i^\top a_g+b_g-y_i|-|q_i-y_i|\right),
\qquad V=\min_{a_g\in\Delta,\,b_g\in\mathbb R}\max_c D_c(a,b).
$$

The two metrics are overall and high-label MAE. Ordinary weights count recordings. The year-transfer comparisons preserve the original design weights. A positive $V$ means at least one MAE of *every* blend is larger by at least $V$ in magnitude units. A negative $V$ means a single blend can improve both by at least $|V|$. These statements concern the specified sample. They are stronger than comparing a few fitted weights on that sample and imply no population confidence level.

The following entries are numerical lower bounds on $V$ for three forecasts with a free shift. The [blends](../results/oracles/archive/instance_blends.csv) attain upper bounds within .000002. A negative lower bound alone would be insufficient. The five negative historical entries have strictly negative upper witnesses too.

| Historical comparison | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| [GEOFON](../results/oracles/archive/geofon_frontier.csv) | .015776 | .018052 | .017599 |
| [Chile](../results/oracles/archive/chile_frontier.csv) | .058152 | .025789 | .017619 |
| [INSTANCE](../results/oracles/archive/instance_frontier.csv) | .000115 | −.000401 | −.001257 |
| [STEAD](../results/oracles/archive/stead_frontier.csv) | .024839 | .023977 | .018916 |
| [CWA](../results/oracles/archive/cwa_frontier.csv) | −.001086 | −.000259 | −.000137 |

The narrowest positive margin with fold weights but no intercept was .003253. With an intercept, switching to below-cutoff and high-label MAE gave 10/15 positive lower bounds. Giving each event equal total weight in each population gave 12/15. Adding two of P58's own intermediate estimates, the anchor and the unwarped decision, reduced the count to 7/15. Allowing the anchor and the final tilted decision with separate weights in every fold includes the exact rule. The optimizer then found improvements in both endpoints on all 15. The gate has room to improve in hindsight.

| Comparison | Three, shifted | All heads, shifted | Add anchor and unwarped to three | Even row-specific interpolation loses on high |
|---|---:|---:|---:|---:|
| Archive, five catalogues | 10/15 | — | 7/15 | 1/15 |
| Smaller pilots, first four | 12/12 | 12/12 | 12/12 | 12/12 |
| Corrected 2019–23 California | 3/3 | 3/3 | 3/3 | 3/3 |
| 2014–18 California, two source folds | 12/12 | 12/12 | 7/12 | 12/12 |
| 2024–25 California, two source folds | 12/12 | 11/12 | 7/12 | 12/12 |

Each California destination is evaluated separately in each source fit. The later northern panel for source fold zero at 5 s admits a full-bank shifted blend improving both errors by about .0009. This is compatible with the [transfer results](california.md) where overall MAE often favored pooling. A single better endpoint does not settle the joint comparison. The folds share destination earthquakes and largely overlapping training data.

The interpolation benchmark is especially simple. If $L_i$ and $U_i$ are the smallest and largest of the three forecasts, the minimum absolute error is $(L_i-y_i)_++(y_i-U_i)_+$. Clipping the label attains it for every record at once. The [historical exception](../results/oracles/archive/chile_internal.csv) was Chile at 1 s with a gap of .135821. On the four pilots the high-label gaps ranged from .004156 to .368603. These are bounds on what a point forecast confined to that range can achieve. Nonlinear transformations, distributional decisions, additional inputs or a simple offset can escape this restriction.

## Numerical evidence

For every row $s_i\in[-1,1]$ implies $|r_i|\ge s_i r_i$. Use $r_i=(X_i-y_i{\bf1})^\top a_g+b_g$. Write $B_g=\max_{i\in g,j}|X_{ij}-y_i|$. Moving an intercept outside $[-B_g,B_g]$ to the nearer endpoint improves or preserves every error. Set $B_g=0$ for the unshifted comparison. Choose a probability vector $\lambda$ over the two metrics and a convex mixture of sign choices for every stratum and metric. With $v_i$ the resulting signed mass summed over metrics and weighted by $\lambda$, a valid lower bound is

$$
\sum_g\left[\min_j\sum_{i\in g}v_i(X_{ij}-y_i)
-B_g\left|\sum_{i\in g}v_i\right|\right]
-\sum_{c,i}\lambda_c w_{ci}|q_i-y_i|.
$$

This minimizes the affine lower bound on each simplex and interval. The optimizer supplies candidate sign choices and prices. After normalizing them we can evaluate the bound without trusting the optimizer's claimed optimum. An explicit blend evaluated on all records gives the upper bound. We used double precision, a separation threshold of .0000001 and a maximum bracket width of .000002. The [positive control](../results/oracles/pilot/geofon_frontier.csv) never certified separation when the feasible set contained P58.

[Protocol](protocol-118.md) · [Solver](../experiments/stratified_oracle.py) · [Comparison](../experiments/stratified_audit.py) · [Direct LP tests](../tests/test_stratified_oracle.py) · [Saved supports](../results/oracles/archive/geofon_certificate.csv) · [California results](../results/verified/oracles/archive/ceed_local_frontier.csv) · [Pilot](../results/oracles/pilot/stead_frontier.csv) · [Earlier years](../results/oracles/transfer/nc_fold0_frontier.csv) · [Later years](../results/oracles/forward/nc_fold0_frontier.csv)
## Verifying a saved comparison

A [separate checker](../experiments/oracle_replay.py) reads the upper blends and support points, reconstructs each sign choice and verifies the resulting bounds from private forecasts without calling the LP solver. Across the first 534 comparisons here, it rechecked 4,727 supports and 1,590 stratum-specific upper blends. The largest absolute discrepancy was below $4\times 10^{-14}$. These are numerical checks using the same input adapter. The [corruption tests](../tests/test_oracle_replay.py) deliberately alter five components. An [example replay](../results/oracles/archive/chile_replay.csv) records both independently summed bounds and the number of supports.

Run from the research directory with the corresponding private prediction files. For the corrected California source use the verified root and results directory with tag ceed_local instead. For transfer use the source-study path and the relevant source folds.

~~~sh
python -m experiments.stratified_audit --scale archive
python -m experiments.oracle_replay --scale archive
python -m experiments.oracle_replay --scale pilot --tags geofon chile instance stead
python -m experiments.oracle_replay --scale archive --root .cache/verified/.cache --results results/verified --tags ceed_local
python -m experiments.oracle_replay --scale forward --study ../../tailrisk --folds 0 1
~~~
