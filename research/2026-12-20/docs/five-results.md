# A smaller forecast with five neural evaluations

[Plan](protocol-93.md) · [Recover inputs](../experiments/five_panel.py) · [Fit](../experiments/five_rule.py) · [Scores](../results/five/) · [Scale protection](scale-results.md)

Three different likelihoods at one seed each gave strong development results. After retraining, however, the resulting Chile forecast at 1 s was far enough from the free reference that [rescaling a residual fix](mixture-results.md) could not meet the target. We tried restoring the other two free seeds. This requires five neural evaluations in total. One free member serves both three-network forecasts.

* m is the median of the three free histograms averaged as probabilities.
* u is the P69 postprocessing recipe applied to the three free members.
* v is the same recipe with one free, one distance-supervised mixture and one distance-supervised equivariant member as in the designated P69 run.

Among the small readouts the strongest development candidate for tail accuracy is simply **(u+v)/2**. This is an average of point decisions. It differs from averaging histograms before issuing the decision. P93 uses [a learned minimax rule](mixture.md) on m and v instead. Its protected variant projects the decision onto the interval between m and its reflection about the large-label cutoff when m is below that cutoff. Otherwise it retains m. The threshold can be crossed.

## On the five historical catalogues

Each result compares with m. Percentages average the 15 within-cell percentages equally. “Family” counts comparisons that also pass the conservative sequence-based simultaneous check. “High harms” counts record and deadline pairs on which absolute error increased for high labels. The two columns of added false positives have distinct thresholds.

| Five-network calculation | Pass | Overall MAE | High MAE | Family | High harms | Added false at T | Added false at M4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| P93 | 15/15 | −1.93% | −9.19% | 11 | 112,894 | 3,074 | 14,029 |
| (m+v)/2 | 15/15 | −1.64% | −11.76% | 14 | 115,172 | 4,602 | 17,318 |
| (u+v)/2 | 15/15 | −1.74% | −16.92% | 14 | 102,182 | 7,681 | 19,242 |
| P93 protected | 15/15 | −1.10% | −8.47% | 8 | 0 | 3,074 | 14,029 |

The two midpoints both miss the simultaneous check at 5 s in Italy. The upper endpoints for high-label MAE change are +.02013 and +.01790 respectively. Both midpoints also passed all 15 equal-event comparisons, leave-one-sequence checks and checks across the entire 95–99% residual CVaR interval. The protected version passed only 9/15 equal-event comparisons. For (u+v)/2 the high-label counts are 158,401 improved and 102,182 harmed. They are dominated by Taiwan. Repeated observations and deadlines are dependent.

All four pass against the historical prefix replay of the original mixture too. On that replay the homogeneous median uses rounded histogram exports. In the P69 pipeline the individual histograms are retained in float32 for aggregation. The two readings differ slightly. For (u+v)/2 the joint count against the simple heterogeneous triplet pool is 9/15, against v it is 3/15 and against the larger P58 it is **0/15**. The results support a smaller candidate and do not establish a general advantage over the larger method.

## All five retraining pilots

For the original 15 comparisons against the three mixtures, P93 passed 14, the protected variant 13 and the two midpoints all 15. The corrected midpoint reduced ordinary and high-label MAE by 3.22% and 25.03% on average. All 15 passed with equal event weights and after deletion of any one sequence. Eleven passed the descriptive family check. In addition to the Chile misses below, the protected version raised overall MAE by .000683 in [Taiwan at 5 seconds](../results/five/pilot/cwa_ledger.csv).

The subsequent [five-network comparison](protocol-99.md) used three free members and one from each distance-supervised family. Against the original three mixtures, its corrected forecast passed all 15 historical tests and all 15 retraining pilots. Average overall / high reductions were 2.21% / 18.41% historically and 3.74% / 30.83% in the pilots. Against the corrected midpoint the corresponding joint wins were 8 and 9. Its [five-free counterpart](../results/matched/pilot/cwa_ledger.csv) passed all 15 in the pilots, with average improvements of 2.93% / 21.54%. The [three-member study](three-networks.md) therefore uses both simple pooling of the same inputs and correction with other inputs as controls.

## First two retraining pilots

The midpoint results were consulted during development. Both midpoints pass all six point comparisons against the three-member free mixture in GEOFON and Chile, all six against the 15-free control and all six against the ordinary 15-member heterogeneous pool. P93 itself misses the original comparison at 1 s in Chile. The following numbers are absolute MAE differences on that single set of records.

| Readout | All | Large |
|---|---:|---:|
| Original v, three networks | +.002751 | −.871380 |
| (m+v)/2 | −.001102 | −.441929 |
| (u+v)/2 | −.001000 | −.741343 |
| P93 | +.001599 | −.404340 |
| P93 protected | +.000134 | −.407369 |

The correction is useful as an empirical test of what the missing seeds contribute. Equal averaging has long been studied in forecast combinations, including [the forecast combination puzzle](https://www.sciencedirect.com/science/article/pii/S0169207016000327). Its use here would be a control in a methods paper. The later P99 comparisons above added a matched five-member probability pool and a homogeneous five-network ensemble.

## Reproduction

After the [three-member replay](fresh.md#three-members-under-a-matched-count) and the individual-member audit, run one catalogue per process for panel recovery. Use each original scale in place of archive for retraining.

~~~sh
python -m experiments.five_panel ../../tailrisk geofon --scale archive
python -m experiments.five_audit geofon --scale archive
~~~

Recovery verifies the member and fold manifests. There is a single explicit exception for the [documented flat-CDF check](grid.md), which admits previously fatal inputs. The shared-member histogram must still match the earlier run exactly. In the GEOFON and Chile pilots, recovery of the three-free-member average matched the P67 calibration histogram exactly in every fold. No held-out labels enter the fitted decision. These are repeated development comparisons and the family correction does not cover choosing among dozens of procedures.
