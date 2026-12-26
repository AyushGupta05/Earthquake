# How far should each magnitude forecast move?

[Plan](protocol-233.md) · [Calibration](../experiments/refit_grid.py) · [Replay](../experiments/budget_replay.py) · [Focused tests](../tests/test_refit_grid.py) · [Earlier loss comparison](secant-results.md)

**P233 misses the all-datasets target at one second.** Its average gains are stronger than [P153](predictable-results.md) in a small retraining. That advantage becomes much less clear with earlier checkpoints. On both panels the adaptive grid reduced the maximum loss measured under the fitted distribution. A cheap geometric grid had a smaller average gap when checked on observed outcomes in other calibration sequences.

We used the ordinary-cost version of [P228](secant.md) with a second fitted number between zero and one. This number sets how far to move the predicted distribution, and is estimated on different sequences from the underlying trees. The calibrated distribution gives a menu of predictions under eleven relative costs. The [two-batch rule](report-batches.md) uses early answers to place the rest. P153's selection criterion combines at most two predictions. The method inherits the fifteen-network inputs, the earlier comparison roles and the exploratory status of this development study.

## The primary comparison

Numbers are percent changes in overall / high-magnitude MAE against the original three mixture networks. Large values of the **label** determine the high set. The sign check uses unrounded errors separately in each cell. The model makes one report per recording with no access to later samples in the evaluation.

| Small retraining | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| [GEOFON](../results/refit_risk/pilot/geofon_ledger.csv) | −5.67 / −19.95 | −6.91 / −27.88 | −6.98 / −32.43 |
| [Chile](../results/refit_risk/pilot/chile_ledger.csv) | **+0.089 / −50.89** | −3.74 / −69.15 | −5.72 / −71.53 |
| [INSTANCE](../results/refit_risk/pilot/instance_ledger.csv) | −2.99 / −41.22 | −5.65 / −53.55 | −7.81 / −57.52 |
| [STEAD](../results/refit_risk/pilot/stead_ledger.csv) | −7.05 / −49.33 | −8.41 / −56.98 | −10.02 / −62.43 |
| [CWA](../results/refit_risk/pilot/cwa_ledger.csv) | −2.31 / −9.17 | −3.67 / −13.10 | −4.38 / −15.35 |
| Equal catalogue average | −3.59 / −34.11 | −5.68 / −44.13 | −6.98 / −47.85 |
| Pooled absolute errors | −3.35 / −11.36 | −5.30 / −16.10 | −6.72 / −18.63 |

Over all deadlines the averages are **−5.41 / −42.03**, or **−5.04 / −15.01** with pooled errors. CWA accounts for 82,763 of the 86,861 high records per deadline. Relative to equal pooling both metrics improved in 15/15. Against fifteen ordinary mixture fits it was 14/15. Against the three mixtures it was 14/15 by recording, 14/15 with event weighting and 14/15 after the worst single-sequence removal. Eight passed the simultaneous descriptive limits and twelve passed the separate worst-residual checks. Of the high recording–deadline pairs, 193,413 improved and 67,170 worsened. The issued points added 56,191 false and 38,672 true crossings of the catalogue cutoffs. A better MAE does not establish safe alerts.

The one-second Chile increase was .000221793 magnitude in ordinary error. The [five refits](../results/refit_risk/pilot/chile_checks.csv) gave correction factors ranging from .029 to one there. The observed high subset contains just eight sequences. A half correction at exactly the selected prices and interpolation passed all 15 point tests, as did the independently reselected half correction. This is a sensitivity result on development data. Selecting the half version for just the failed case would use test outcomes.

## How much of the gain comes from the price grid?

The table uses changes against the original mixture. The final two columns count where P233 beats or loses to the row on both criteria. Cases of mixed signs or exact ties do not count in either direction.

| Small retraining | Equal average | Pooled errors | Target passes | P233 wins | P233 losses |
|---|---:|---:|---:|---:|---:|
| P233 | −5.41 / −42.03 | −5.04 / −15.01 | 14 | — | — |
| P153 | −5.03 / −38.61 | −4.47 / −12.96 | 15 | 10 | 3 |
| P228 | −4.11 / −39.59 | −3.90 / −13.22 | 15 | 8 | 2 |
| P228 ordinary loss only | −4.87 / −38.31 | −4.34 / −13.61 | 15 | 10 | 1 |
| Half correction, adaptive | −4.86 / −38.30 | −4.29 / −14.47 | 15 | 10 | 0 |
| Full correction, adaptive | −5.37 / −43.87 | −4.95 / −18.57 | 14 | 0 | 5 |
| Learned, original prices | −5.39 / −42.31 | −5.07 / −14.71 | 14 | 0 | 0 |
| Learned, optimal fixed prices | −5.37 / −42.15 | −5.08 / −13.73 | 14 | 4 | 0 |
| Learned, equally spaced | −5.40 / −42.14 | −5.08 / −14.42 | 14 | 0 | 0 |
| Learned, geometric ratios | −5.41 / −42.14 | −5.08 / −14.46 | 14 | 1 | 1 |
| Observed gains only | −5.00 / −38.52 | −4.37 / −12.78 | 15 | 5 | 0 |
| Integrated gains only | −5.45 / −41.62 | −5.08 / −15.35 | 14 | 0 | 1 |
| Ordinary price only | −6.05 / −20.25 | −5.69 / −6.45 | 15 | 0 | 0 |

Correcting the ordinary forecast already reduces high errors considerably. The learned factor averaged .881 over the 75 pilot refits and hit one **43 times**, including all 30 INSTANCE and STEAD refits. Forcing the whole correction sometimes helped even more. There is no clear improvement over simple grids with the learned factor. The [matched controls](../results/refit_risk/pilot) include fixed price four and a direct estimate without the model. Maximum single-row versus batch discrepancy was below $10^{-14}$ in both main panels.

### Model design versus actual prices

These are the **mean of maximum differences**, in thousandths of a magnitude, against the corresponding dense-price decision. Each maximum uses 65 target prices. The fitted average covers three internal training fits and the final refit for each of the 75 decisions. The observed average uses the 225 corresponding held-out calibration blocks, scored with the same forecast model and a new empirical loss. On observed labels a dense model choice need not be best. Negative differences do not increase the reported maximum, which is floored at zero. These comparisons do not choose an operating point.

| Eleven reports | Pilot fitted | Pilot held out | Archive fitted | Archive held out |
|---|---:|---:|---:|---:|
| Adaptive | **.310** | .141 | **.205** | .135 |
| Universal fixed | .672 | .264 | .468 | .309 |
| Equally spaced | .430 | .174 | .307 | .193 |
| Geometric ratios | .432 | **.131** | .259 | **.128** |
| Original | 1.720 | .276 | 1.014 | .389 |

The adaptive menu beat geometric spacing on 41 pilot blocks and lost on 74, using $10^{-12}$ tolerance. On the other 110 it tied within this tolerance. On the archive the counts were 64, 104 and 57. Under the fitted law the proposed bounds held within the specified tolerance in every fit. The second risk used to plan calls gives high labels weight 32 and retains the other labels at unit weight. The target check uses high MAE directly. Neither the target distribution nor the loss matches the assumed model perfectly.

## Other checkpoints and time splits

The [archive](../results/refit_risk/archive) passed 15/15 on point estimates, event weighting and deletion of one sequence. The averages were **−2.88 / −29.43**, or **−1.76 / −8.49** pooled. Eleven passed the simultaneous checks and nine passed the worst-residual band. Relative to the equal pool only six passed. There were 35,954 added false and 24,548 added true crossings. The estimated correction averaged .548 across refits, including just .136 on CWA. Against P153 there were three joint wins and four losses. P153's pooled high-error reduction was larger at 9.04%. Historical fits may have seen calibration records. These numbers should not be pooled with the smaller retraining.

| Evaluation | 1 s | 3 s | 5 s | Wins / losses vs P153 | Simultaneous vs mixture |
|---|---:|---:|---:|---:|---:|
| [Full GEOFON](../results/refit_risk/full/geofon_ledger.csv) | −3.90 / −18.35 | −5.62 / −26.84 | −5.83 / −28.62 | 2 / 0 | 3 |
| [Later Japan](../results/refit_risk/time/knet_ledger.csv) | −18.71 / −19.49 | −27.92 / −33.77 | −29.51 / −40.82 | 3 / 0 | 2 |
| [Japan rotation](../results/refit_risk/rotate/knet_ledger.csv) | −9.79 / −12.55 | −16.47 / −29.28 | −19.72 / −36.16 | 3 / 0 | 3 |
| [Capped USGS](../results/refit_risk/primary/mlaapde_ledger.csv) | −4.00 / −4.75 | −4.86 / −8.39 | −4.84 / −12.54 | 3 / 0 | 0 |
| [Larger test, capped calibration](../results/refit_risk/enlarged/mlaapde_ledger.csv) | −4.36 / −8.41 | −4.73 / −7.01 | −4.91 / −9.21 | 2 / 0 | 2 |
| [Uncapped USGS](../results/refit_risk/uncapped/mlaapde_ledger.csv) | **−0.98 / +0.305** | −2.37 / −3.70 | −2.34 / −4.50 | 0 / 1 | 0 |
| [California within catalogue](../results/verified/refit_risk/archive/ceed_local_ledger.csv) | −3.06 / −46.28 | −3.96 / −55.51 | −4.89 / −53.88 | 3 / 0 | 3 |

At one second in the uncapped USGS comparison high MAE **rose .007091** despite improving under event weighting. A ratio cap of 32 was active in that study under the original-grid control. The [next study](protocol-235.md) tests a broader menu and explicitly isolates whether robust decisions add value. These auxiliary comparisons include overlapping events and repeated forecasts. Agreement across time settings is far from conclusive.

## Reproduce

After [P228](secant-results.md) run the following from the research directory. Use the corrected working tree for California as in the [California report](california.md).

~~~sh
for scale in pilot archive
do
    python -m experiments.budget_replay geofon chile instance stead cwa --scale "$scale" --study "$STUDY"
done
python -m experiments.budget_replay geofon --scale full --study "$STUDY"
for scale in time rotate
do
    python -m experiments.budget_replay knet --scale "$scale" --study "$STUDY"
done
for scale in capped uncapped
do
    python -m experiments.budget_replay mlaapde --scale "$scale" --study "$STUDY"
done
python -m experiments.budget_replay ceed_local --scale archive --study "$STUDY"
~~~
