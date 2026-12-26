# Two routes that missed their decision criteria

26 December 2026 · [Recommendation](direction-plan.md) · [Original decision](decision-report.md) · [Data geometry](direction-geometry.md)

Both screens failed their own thresholds. The first uses independent generated data with known answers. The second explores new choices on already-scored predictions. Neither provides an untouched earthquake evaluation.

## 1. Can better simultaneous inference solve it?

[Simulation plan](direction-simulation-plan.md) · [Derivation for continuous paths](direction-theory.md) · [Code](../experiments/direction_closure.py) · [All simulation results](../results/direction/simulation.csv)

Suppose an ordered list of $m$ actions has $K$ requirements. For each requirement the true passing set is an interval, possibly empty. For example, absolute errors are convex along a line between two fixed predictions. We want the probability of reporting **any** bad action to be at most $\alpha$. The user can choose freely among reported actions. Abstention is allowed. This is more demanding than testing one prespecified option.

For each requirement $j$ and action $i$ let $E_{ji}\ge0$ have mean at most one if that criterion fails there. Such a statistic is called an e-value. The construction assumes the list, validity model and family are fixed independently of calibration. Arbitrary dependence **among** these statistics is permitted. It remains essential to justify each one, especially if recordings share earthquakes.

### The failure sets have two witnesses

For a proposed bad prefix of length $p$ and bad suffix starting after $q$, $0\le p\le q\le m$, form

$$
L_p=\min_j\sum_{i\le p}(\alpha E_{ji}-1),\qquad
R_q=\min_j\sum_{i>q}(\alpha E_{ji}-1).
$$

Retain as plausible every nonempty failure configuration with $L_p+R_q<0$. Exclude all points marked bad in at least one plausible configuration. The all-good configuration, with no bad points, need not be considered.

**Proof.** If the true good interval is nonempty, the row with the latest start witnesses all failures to its left. The row with the earliest end witnesses all failures to its right. If any row is empty, that one can witness all failures. If rows are nonempty with empty intersection, a split between the earliest end and latest start covers the grid with the same two witnesses. Fix a true configuration and witnesses using only the population, independent of data. The expected sum of their evidence over its failed positions is at most the count of those positions. Rejecting this true configuration requires their sum to reach that count divided by $\alpha$. Markov's inequality proves the error bound. If there are no bad actions the statement is automatic.

The minima are taken **after summing** within each side. Summing pointwise minima gives no larger statistic. Testing all subsets of bad individual hypotheses with arithmetic-mean evidence on the pointwise minima imposes still more possible configurations. Thus this construction contains the corresponding arithmetic closed-test discoveries. The simulation checks inclusion point by point, including after filling between certified points. Computing side sums and minima takes $O(Km)$ time. Suffix minima of $R$ tell us the largest plausible prefix and prefix minima of $L$ tell us the earliest plausible suffix without a quadratic enumeration. Numerical ties in the implementation use rational sums of the supplied floats. General [closed testing](https://arxiv.org/abs/1211.3313), [e-closure](https://arxiv.org/abs/2501.09015) and [shape-aware risk control](https://arxiv.org/abs/2610.35821) are strong prior art. This is a specific reduction with a short proof. It has no established priority claim.

### Power on generated data

The [generator](../experiments/direction_simulation.py) evaluated a grid of 99 actions in 30 standard configurations with 20,000 independent trials each, plus 20,000 paired dependence controls. That is **620,000 simulated trials**, shared by competing procedures. Ordinary and high scores use the same units. Each ordinary test and each high-numerator test uses a mixture of bounded linear bets computed in log space. The overall decision uses a 5% family error level. The statistical screen conservatively requires strict improvement on both endpoints. The application still accepts an overall tie.

The table shows the probability in percent of reporting at least one truly acceptable action at 8,000 units per environment. A method may also report a false action. This is tracked separately. The ordered control exploits known monotonicity where available. The known-proportions procedure has additional knowledge of the synthetic data distribution and is outside the matched comparison.

| World with valid actions | Two witnesses | Best applicable matched control | Difference in percentage points | Control |
|---|---:|---:|---:|---|
| Central interval | 88.250 | 98.935 | −10.685 | Risk order |
| Right interval | 96.635 | 99.800 | −3.165 | Risk order |
| Left interval | 99.155 | 99.985 | −0.830 | Risk order |
| Narrow interval | 0.140 | 3.460 | −3.320 | Risk order |
| Rarer high labels | 1.810 | 8.855 | −7.045 | Risk order |
| Nonmonotone interior | 97.730 | 97.350 | +0.380 | Arithmetic closure |
| Four environments | 68.035 | 64.430 | +3.605 | Arithmetic closure |

The strongest improvement **at any of the planned sizes** was 3.605 percentage points, below the required five points in at least two worlds. In the four-environment case its paired Monte Carlo standard error was 0.132 points, giving a descriptive 95% range of about 3.35–3.86 points for that fixed comparison. A separate simultaneous Monte Carlo check uses the paired discordant counts in the CSV. Across all 201 applicable matched comparisons, upper-bound the probability of a candidate-only hit and lower-bound that of a control-only hit using one-sided Clopper–Pearson bounds, each at error 0.05/(2 × 201). Subtract the latter from the former and take the minimum over eligible controls within each setting. By a union bound, every resulting upper bound on the lift over the best control holds together with at least 95% probability over simulation draws. The largest was **4.113 percentage points** rounded upward (721 versus zero discordant hits). This post hoc precision check strengthens the negative screen for these generated worlds. It says nothing about untested populations.

Here the ablation taking the minimum first reached 65.660%. The proposed rule recovered only 15.57% of all good actions on average, Monte Carlo SE 0.106 points, versus 13.93% for arithmetic closure and 15.85% for split ordering. Giving the test the true label proportions and its error model raised the probability of any good discovery to 99.365%. The gain from extra knowledge is much larger than the gain from rearranging the same evidence.

The largest false-discovery-event rate for the candidate in valid standard worlds was 0.025% (five in 20,000). This conservatism helps explain the power loss. Even the unadjusted search looked benign in these specific worlds, which cannot establish its general validity. In the dependence check, copying each of 200 independent units ten times and analyzing all rows as independent produced **1,955 false releases in 20,000 trials**, or 9.775% with binomial Monte Carlo SE 0.210 percentage points. Using the 200 genuine units produced zero. Its one-sided 95% binomial upper bound is approximately 0.015%. This stress test deliberately duplicates observations. It does not estimate an error rate for the five real catalogues.

**Decision** · Retain the proof and the ordered control. Stop pursuing this test as the headline empirical contribution.

## 2. Can information distance select a better change?

[Transfer plan](direction-transfer-plan.md) · [Singleton handling](direction-transfer-addendum.md) · [Implementation](../experiments/direction_transfer.py) · [8,360 aggregate results](../results/direction/transfer.csv)

Every change here is a fraction of the **two-sided** segment from expanded CatBoost to a fixed forecast. For the primary B screen, nine prelisted positive fractions were eligible on the selection half only if they strictly improved overall error and reduced high error by at least 5% against each of three references. Four scores then selected a fraction from the same feasible set. They used high error, the minimum relative slack, the minimum studentized slack and the minimum empirical reverse-KL distance to violating any requirement. The last used the [block law calculation](direction-geometry.md) as a selection score. That score cannot certify itself.

Within each original held-out fold, the selection and evaluation halves used disjoint sequence groups and exchanged roles. Two original INSTANCE folds each contain one indivisible group. They received the no-support fallback under the [recorded amendment](direction-transfer-addendum.md). All records remain. The first partition is primary. Nine more measure sensitivity. In temporal tasks only the later block half was scored and every reference was recomputed on precisely those rows. The partition protects against using the same group's label to choose its own fraction within a fold. Previous study of all outcomes, shared fits, and selection based on past failure prevent confirmatory interpretation.

| Method on primary B screen | Tree passes | All references | At least 5% vs all | Deletes one group, still passes original rule | Mean overall change vs tree | Mean high change vs tree |
|---|---:|---:|---:|---:|---:|---:|
| Information distance | 9 | 8 | 5 | 6 | −1.011% | −6.623% |
| Studentized slack | 9 | 8 | 5 | 6 | −0.907% | −7.075% |
| Relative slack | 9 | 8 | 4 | 6 | −1.044% | −6.432% |
| High error | 9 | 8 | 5 | 5 | −0.661% | −9.515% |
| Hindsight fixed 0.05 fraction | 15 | 12 | 0 | 9 | −0.360% | −1.396% |
| Original full B | 4 | 4 | 4 | 3 | +2.564% | −22.081% |

Means above give each of 15 cells equal weight. The two static controls use no new selection labels. The 0.05 fraction was noticed after seeing the old scores. The 5% **high reduction** target is a different quantity.

### Where it failed

Negative changes in the next table are improvements against the tree, in percent. Fallback counts are **selection calls**, not percentages of recordings. Deletion means every single evaluation-group removal preserved the original all-reference rule with decisions held fixed.

| Catalogue | s | Overall | High | Fallback | Tree | All | 5% | Deletion |
|---|---:|---:|---:|---:|---|---|---|---|
| GEOFON | 1 | -0.021 | -0.499 | 9/10 | yes | yes | no | no |
| GEOFON | 3 | +0.000 | +0.000 | 10/10 | no | no | no | no |
| GEOFON | 5 | +0.165 | -0.548 | 9/10 | no | no | no | no |
| N. Chile | 1 | -0.107 | +0.000 | 8/10 | no | no | no | no |
| N. Chile | 3 | -0.163 | +0.000 | 7/10 | no | no | no | no |
| N. Chile | 5 | -0.236 | +0.000 | 6/10 | no | no | no | no |
| INSTANCE | 1 | -1.568 | -5.285 | 3/8 | yes | yes | yes | yes |
| INSTANCE | 3 | -2.330 | -7.216 | 3/8 | yes | no | no | no |
| INSTANCE | 5 | -2.822 | -8.231 | 3/8 | yes | yes | yes | yes |
| STEAD | 1 | -0.827 | -16.154 | 0/10 | yes | yes | yes | yes |
| STEAD | 3 | -2.985 | -29.969 | 0/10 | yes | yes | yes | yes |
| STEAD | 5 | -3.260 | -27.548 | 0/10 | yes | yes | yes | yes |
| Taiwan CWA | 1 | +0.084 | -0.769 | 8/10 | no | no | no | no |
| Taiwan CWA | 3 | -0.646 | -1.478 | 8/10 | yes | yes | no | no |
| Taiwan CWA | 5 | -0.447 | -1.647 | 8/10 | yes | yes | no | yes |

* The information score had **82 fallbacks in 144 calls** including 24 with no high labels. GEOFON 3 s made no changes. Chile improved ordinary MAE while leaving high MAE unchanged. GEOFON 5 s and Taiwan 1 s increased overall MAE. INSTANCE 3 s beat the tree on both endpoints but missed the stronger joint cap.
* The primary five-point criterion tied two controls. Across ten partitions the differences in that count versus the strongest fitted control in each partition were 0, −1, 0, −3, −1, −2, −2, −2, −3 and −2. The median was −2. The controls were not selected for deployment. The information score also had no advantage over studentized slack alone. Removing the 5% aim from selection produced nine all-reference passes for the information score and ten for relative slack.
* Repeating the primary information screen with A yielded 3/15 all-reference and 3/15 five-percent passes. The point-only control yielded 6 and 3. B's CRPS control tied its counts of 8 and 5. Counting alone gives no basis for claiming that the B training loss created the effect.
* One of four later UCI periods passed both criteria, Beijing. News, Metro and Turbine retained the tree. On shuffled diagnostic folds all four tasks retained the tree. On the six larger earthquake fits only GEOFON 1 s passed the original all-reference criterion and none reached the 5% criterion. There were 55 fallbacks in 60 larger-fit calls.

**Decision** · The primary gap was zero against a target of at least two extra cells. The partition sensitivity went in the wrong direction. Expanding the fraction grid or retuning the evidence score on the same outcomes would not establish generalization. Preserve direct paired comparisons as the strong control for any future proposal.
