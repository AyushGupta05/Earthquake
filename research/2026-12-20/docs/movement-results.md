# Who should receive a larger correction?

[Why an order might work](rank-curve.md) · [Change of population](priority-shift.md) · [Earthquake plan](protocol-108.md) · [Other domains](protocol-109.md) · [Transfer plan](protocol-110.md)

Most of the large-event benefit of the adjustment survives when each input moves by only half its own available increment. The more ambitious question is whether moving **different fractions** on different inputs can beat that simple rule. The calibration theorem and the held-out results give very different answers.

## One station, one deadline

Let r be the median of three free mixtures, v a corrected forecast and $u=r+\max(0,\min(1,T-r,v-r))$. For five evaluations, v uses the three-family decision with one overlapping member. For fifteen it uses P58. Put up to 16 groups in descending order of v. Each gets a group-specific fraction of $u-r$. P108 fits the fractions to put half the total calibration movement into the predictions at minimum calibration MAE, subject to no smaller movement than the flat half in **every** leading group prefix. The flat rule gives everyone $x=r+(u-r)/2$. P108's guarantee against this competitor requires a particular ordering of high-event rates in the movement weights, and a fixed population. Both rules protect every high-label observation against r by construction. Neither comparison against r follows for all-record error.

At test time the group and fraction are obtained from two vectors of constants per deadline and the current scalar values. All 15 historical comparisons and the first nine smaller retraining comparisons passed against r at both budgets. Each of the following rows gives a simple average of cell-wise percentages against r. The final two columns instead require improvement over the **flat half**, or a win in all-record MAE against a [constant chosen using the test outcomes](constant-control.md) with the same or lower high-label error.

| P108 panel | Networks | Overall vs r | High vs r | Both vs half | Beats hindsight |
|---|---:|---:|---:|---:|---:|
| Historical five | 5 | −0.74% | −8.60% | 1/15 | 0/15 |
| Historical five | 15 | −0.87% | −8.20% | 1/15 | 0/15 |
| Pilots GEOFON, Chile, INSTANCE | 5 | −1.61% | −20.52% | 5/9 | 2/9 |
| Pilots GEOFON, Chile, INSTANCE | 15 | −1.82% | −18.53% | 4/9 | 0/9 |

Compared to the flat half, historical high-label MAE fell in **every cell**, by .003732 and .005033 on average for five and fifteen. Overall MAE rose in fourteen cells per budget, with mean changes +.000304 and +.000239. The high average also conceals 18,003 and 17,225 high-label recording–deadline pairs respectively that were worse than the half. There were zero worsened pairs vs r and no added false crossings at T vs r. This does not ensure unchanged M4 decisions. Historical sequence-family checks against r passed only 7/15 and 9/15. The event-weighted comparisons passed 9/15 and 10/15. The 95–99% residual CVaR band passed 15/15 and 15/15, and eight of nine pilot cells at either budget. The adaptive step used all the movement at all 75 historical fifteen-member fits. With five members it missed the original goal on Taiwan at 1 s by +.00003124 overall, and in the Chile pilot at 1 s by +.00076313.

## Why did gains evaporate?

The calibration area is the integral, over the flat fraction, of the reduction in all-record error due to reallocating movement. It is nonnegative by the [projection formula](rank-curve.md). The held-out approximation uses a trapezoidal rule over sixteenths. Below, calibration takes a ratio of total area to total design weight and evaluation averages cell-wise areas. Positive values favor the fitted allocation. The counts in the last column use the individual training fold's table on its own held-out block.

| Panel | Networks | Calibration area | Test area | High savings area on test | Folds with reversed priority rates |
|---|---:|---:|---:|---:|---:|
| Historical | 5 | .000247 | −.000193 | .003413 | 48/75 |
| Historical | 15 | .000256 | −.000161 | .004350 | 52/75 |
| Pilot | 5 | .000480 | −.000002 | .079917 | 28/45 |
| Pilot | 15 | .000360 | −.000043 | .058035 | 27/45 |

High-label **ratios** and the **amount of potential movement** in each group both change. Even with no change in ordering, a prefix may have less movement than the flat allocation on test inputs. At half movement this occurred for 43 and 33 of the 75 historical blocks. Neither check is sufficient to predict the sign of the high-label effect. Across the 33 levels of [P110](../results/shift/) the extra high-label benefit never fell below −$10^{-10}$ after combining all folds of any catalogue and deadline in these panels. Before combining the folds it did so 60 and 106 times historically, and 37 and 64 times in pilots. At the midpoint, P110's worst compatible reallocation cost, evaluated on the actual high-label opportunities, averaged .001118 and .001319 per high historical observation. A norm bound gave .002338 and .003027. This bound describes **potential losses on a specified population**. It does not predict a sign or the cost of retraining.

## Does reallocation ever help against a scalar?

In the [other 28 regression problems](protocol-105.md), evaluate both rare directions with the same splits, thresholds and frozen forests as before. Each direction pools its two repetitions for the primary comparison. There are only 23 dataset families. The directions, repetitions and folds are dependent. Against the five-forest pool the joint sign and the direct comparison with the half step tell different stories.

| Rule | Beats pool | In both repetitions | Beats half | Loses both to half | Beats hindsight | New false crossings vs pool |
|---|---:|---:|---:|---:|---:|---:|
| Flat quarter | 43 | 37 | 0 | 29 | 0 | 0 |
| Flat half | 33 | 29 | 0 | 0 | 0 | 0 |
| Flat full | 20 | 15 | 6 | 0 | 0 | 12,835 |
| P108 | 35 | 31 | 17 | 1 | 29 | 5,611 |
| Halfway between P108 and flat half | 34 | 31 | 32 | 1 | 36 | 0 |
| Four groups | 33 | 30 | 24 | 0 | 34 | 3,647 |
| Reverse priority | 23 | 17 | 0 | 48 | 4 | 563 |
| Unrestricted at equal movement | 33 | 28 | 17 | 16 | 21 | 5,128 |

For each of these counts there are 56 direction–dataset pairs. Crossings sum over the repeated test observations. Loss to the half means no lower ordinary error and strictly higher high-label error. P108 met the earlier materiality rule in 35 cases. With equal weight per family, it beat the incumbent in 62.7%, the half in 27.5% and the hindsight control in 50.4%. For the halfway alternative those figures were 61.6%, 54.0% and 63.0%. P108's test area was positive in 21 of 56 directions and high savings area in 55. The mean areas in normalized units were −.000018 and +.001487, compared to .000533 for calibration ordinary area. For P108 vs the older P95 the direct score was 8 wins and 8 losses, with 40 tradeoffs or ties. Against P98 it was 9 and 8. The halfway alternative is promising against uniform movement on those tasks. It is a secondary comparison chosen after seeing the outcomes.

## Reproduce

Use the P95 through P104 caches first. Run each of these commands for both 5 and 15 networks with the appropriate scale. The [per-catalogue files](../results/movement/) retain signed comparisons with the matched pooled and corrected estimators, not just counts. The [external tables](../results/movement_numeric/) include family aggregation and the aggregate held-out curves.

~~~sh
python -m experiments.movement_audit --scale archive --models 5 geofon chile instance stead cwa
python -m experiments.shift_audit --scale archive --models 5 geofon chile instance stead cwa
python -m experiments.movement_numeric --help
~~~
