# What happens if we trade a little threshold protection for accuracy?

[Theory](miss-budget.md) · [Earthquake protocol](protocol-103.md) · [Code](../experiments/miss_audit.py) · [Tables](../results/allowance/) · [Nonseismic comparison](protocol-105.md)

Take a prediction and an upward proposal. Stop at the high-magnitude threshold or one magnitude unit above the original estimate, whichever comes first. The upward rule cannot make any high-label record worse. The question is how far to move on real signals while protecting MAE on smaller earthquakes too.

The [zero allowance](continuum-results.md) fit protects all increasing transformations of the magnitude scale for a specified family of calibration distributions. It can collapse to an almost unchanged prediction. P103 permits extra error proportional to how far the old prediction **underestimated** the label on each transformed scale. Choose the greatest of eight tested allowances up to 10% that also protects ordinary calibration MAE under the event-weight and label uncertainty model. That additional constraint matters. The allowance alone does not protect MAE. There is no comparable guarantee of held-out overall accuracy.

## Earthquake results against the three ordinary mixtures

The five-network rule uses the P69 proposal with one shared member. The fifteen-network rule uses P58. Percent changes average equally across datasets and deadlines. “Events” weights earthquakes equally. “Family” uses the sequence-based multiplicity check for the fifteen original comparisons of one rule. “Worst errors” checks the upper 5% through 1% band of residual errors. A new false positive compares crossings of each dataset's high cutoff against the old estimate. These are records counted at all deadlines, not alerts sent to distinct earthquakes.

| Panel | Networks | Rule | Both MAEs | All MAE | High MAE | Events | Family | Worst errors | New false positives |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Historical five | 5 | P103 | 15/15 | −0.58% | −7.11% | 7 | 7 | 15 | 180 |
| Historical five | 5 | Thresholds locked | 15/15 | −0.57% | −6.42% | 8 | 7 | 15 | 0 |
| Historical five | 15 | P103 | 15/15 | −0.95% | −9.54% | 10 | 6 | 15 | 352 |
| Historical five | 15 | Thresholds locked | 15/15 | −0.93% | −8.48% | 10 | 6 | 15 | 0 |
| First three pilots | 5 | P103 | 9/9 | −1.26% | −22.05% | 4 | 4 | 8 | 88 |
| First three pilots | 5 | Thresholds locked | 9/9 | −1.22% | −19.68% | 4 | 3 | 8 | 0 |
| First three pilots | 15 | P103 | 9/9 | −2.04% | −26.01% | 6 | 6 | 8 | 91 |
| First three pilots | 15 | Thresholds locked | 9/9 | −1.96% | −22.46% | 6 | 6 | 8 | 0 |

The pilots use reduced models, each with a separate calibration fold in GEOFON, Chile and INSTANCE. The archive is the original held-out evaluation with development choices informed by those catalogues. Do not pool these panels. No high-label record was harmed in the table. Locking also preserves decisions at 3.95, 4, T−.05 and T. A half step to the same capped proposal preserves the T decision as well in real arithmetic whenever there was a positive gap. The fixed half passed **all 15 historical and all nine pilot comparisons** at both budgets. Full steps passed 13 and eight with five models and 15 and nine with fifteen models.

* Against the zero-allowance method, P103 reduced both errors in all 15 historical comparisons at either cost. Against the simpler interval-based P95 it achieved **zero of 15** at either cost. It passed three against P98 at each budget. The method offers different constraints, with limited evidence that it contributes accuracy beyond the simpler controls.
* The largest allowance was selected in 43/75 five-member fits and 57/75 fifteen-member fits on the archive. With five, the leave-one-sequence check fails for Taiwan at 3 s, where the worst remaining overall change is +.00000662. At fifteen all 15 leave-one-out signs hold. On the archive, the worst overall change is nonpositive over all monotone scales of slope ratio two at both costs, and under ratio five on 12 and 15 cells, respectively. These scale tests use ordinary recording weights. Numerical qualification is in [P106](precision-106.md).
* In the first three pilots the same leave-one-out test failed in Chile at 1 s for five members. In Italy at 5 s, the worst residual CVaR change across the specified band was +.01135 with five and +.00573 with fifteen. Record-level gains on the high labels therefore do not settle either residual risk or event-weighted performance.

## Does the method need an earthquake signal?

[P105](protocol-105.md) repeated the [28-dataset study](scale-transfer.md) for both target directions. Using the **same five forests** for the ordinary pool and proposal, P95 and P98 each passed 49/56. All individual outcomes remain in the [high](../results/miss_numeric/pool_high.csv) and [low](../results/miss_numeric/pool_low.csv) comparisons. The [P104](protocol-104.md) adversary chooses one constant fraction using test labels to minimize all-record MAE while obtaining at least the candidate's high-label saving. The final column counts strictly better ordinary MAE by more than $10^{-12}$ at this disadvantage. It tests the shape of the rule. “Twice” requires both individual repeats to pass. “Material” also requires a pooled high-label improvement of at least 0.1%. “Slope 2” requires the joint goal plus protection against every monotone re-scaling with slope ratio two on the normalized common axis.

| Method | Pooled | Twice | Material | Slope 2 | Beats hindsight fraction |
|---|---:|---:|---:|---:|---:|
| Quarter | 43 | 37 | 42 | 27 | 0 |
| Half | 33 | 29 | 33 | 23 | 0 |
| Full | 20 | 15 | 20 | 11 | 0 |
| Calibration constant | 36 | 27 | 36 | 15 | 9 |
| P95 | 49 | 38 | 49 | 36 | 30 |
| P98 | 49 | 39 | 49 | 36 | 30 |
| P101 | 42 | 36 | 32 | 27 | 7 |
| P103 | 42 | 35 | 42 | 30 | 22 |
| P103 locked | 42 | 35 | 42 | 30 | 22 |

A constant refit separately in each training fold can beat a single hindsight constant shared across all held-out folds. None of the fixed quarter, half or full steps did. The P95 advantage relative to that hindsight comparison was small, with a median signed gap of −.000042 in normalized units. Equal weighting of the 23 dataset families gives a P95 joint pass rate of 88.4%, and only 49.6% wins over the hindsight fraction. P103 gave 74.3% and 37.3%. P95 gained 18 joint passes and lost two relative to the half step. The directions, repetitions and related datasets share data. These are descriptive rates.

P103 passed 51/56 against the ordinary single forest and 52/56 against the five homogeneous forests. Those comparisons use five and nine distinct models, respectively. It produced 325 new false positives across the pooled-incumbent tasks, versus 703 for P95 and none for locked P103. No candidate harmed a single high-label observation in the 2,016 method by direction by incumbent summaries. See [aggregate results](../results/miss_numeric/), [study code](../experiments/miss_numeric.py), [family totals](../results/miss_numeric/families.csv) and [precision correction](precision-106.md).

## Running the comparison

After the earlier scale experiments, run the following for each required network budget. Substitute 15 for the larger case, and pilot for separately retrained models. Nonseismic data preparation follows [the numeric benchmark](benchmark.md).

~~~sh
python -m experiments.miss_budget
python -m experiments.miss_audit geofon chile instance stead cwa --scale archive --models 5
python -m experiments.miss_numeric --help
~~~
