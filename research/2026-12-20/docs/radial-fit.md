# A single fitted step toward the high-magnitude proposal

[Published plan before scoring](https://github.com/AyushGupta05/Earthquake/blob/0b23c2b023d5bfa7775d75786ce317a8b7cadb0e/research/2026-12-20/docs/protocol-264.md) · [Uncertain labels](radial.md) · [Fitting code](../experiments/radial_fit.py) · [Evaluation](../experiments/radial_audit.py) · [Tables](../results/radial_fit)

**The best pass count came from the planned one-parameter control.** It reduced high-magnitude MAE and all-record MAE against both the original three mixtures and the equal pool of 15 networks in all five catalogues at 1, 3 and 5 seconds. This held on the smaller retraining and historical checkpoints. The primary version, with eight adjustable coefficients, failed against the equal pool in two historical Taiwan comparisons. Both panels reuse the same 3,882,597 recordings. The choice to highlight the simpler variant came after seeing these results.

## What to implement

Take the [equal pool median p and high-cost proposal h](grid-results.md#what-changed). Fit h on calibration records. Infer a rounding rule Q from those labels. Compute $b=Q(p+(h-p)/4)$. The simple variant **P264_direct** reports
\[
                     a=b+\alpha(h-b),\quad 0\le\alpha\le1 .
\]
Only the last scalar is new. It is shared by all station reports in one deadline and calibration fold. No future recording or other station enters a new report. This still requires the neural bank, ordinary supervised adjustment and price selection to compute h.

Choose $\alpha$ to minimize the [worst conditional change](radial.md) in high MAE relative to b, requiring no increase in the low class under the same family of possible populations. Each event may have a distribution of labels concentrated at least as strongly about its recorded center as the uniform law within half a grid step. Labels at all stations of the event must agree. Every sequence multiplier can lie between 1 and 1.25. The optimizer may stay at b. If no common rounding precision is detected, there is no label variation in this fit. The calibration constraint is relative to the rounded starting point. It cannot guarantee a win against either original network reference or on future data.

## What the two baselines show

Each cell averages the percentage changes in MAE across catalogue and time combinations with equal weight. A negative change is favorable. The pooled columns first add absolute errors over all records and times. These two summaries give very different answers.

| One step vs reference | Overall | High | Pooled overall | Pooled high | Both passed |
|---|---:|---:|---:|---:|---:|
| Smaller vs three mixtures | −5.24% | −39.60% | −4.77% | −12.21% | 15/15 |
| Smaller vs equal pool | −4.53% | −35.90% | −4.02% | −12.65% | 15/15 |
| Historical vs three mixtures | −3.15% | −17.93% | −2.39% | −2.16% | 15/15 |
| Historical vs equal pool | −1.13% | −12.22% | −.29% | −2.28% | 15/15 |
| Full GEOFON vs three mixtures | −5.13% | −21.90% | −5.06% | −21.55% | 3/3 |
| Full GEOFON vs equal pool | −4.28% | −18.54% | −4.23% | −18.19% | 3/3 |

The [historical CWA results](../results/radial_fit/archive/cwa_scores.csv) dominate pooled high MAE because 82,763 of 86,861 high recordings come from this catalogue per deadline. The smallest nominal overall gain against the equal pool was only .000053 magnitude at one second. Below are the changes in magnitude units against the historical equal pool, overall / high.

| One step | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| [GEOFON](../results/radial_fit/archive/geofon_scores.csv) | −.025837 / −.170439 | −.019501 / −.231842 | −.020641 / −.235616 |
| [Chile](../results/radial_fit/archive/chile_scores.csv) | −.000320 / −.255808 | −.000145 / −.190554 | −.000474 / −.190831 |
| [INSTANCE](../results/radial_fit/archive/instance_scores.csv) | −.000773 / −.065398 | −.001293 / −.055032 | −.001746 / −.052333 |
| [STEAD](../results/radial_fit/archive/stead_scores.csv) | −.000455 / −.045873 | −.000440 / −.044010 | −.000443 / −.044813 |
| [CWA](../results/radial_fit/archive/cwa_scores.csv) | −.000053 / −.013832 | −.000214 / −.011785 | −.000278 / −.011185 |

## Is the step doing anything?

The simple fit retained b in **44 of 75** historical calibration assignments. It took the full step on all 15 GEOFON assignments and on average took 43%, 72% and 68% of the available movement in historical Chile at 1, 3 and 5 seconds. It stayed at b for every CWA and INSTANCE assignment, and all but one in STEAD. It changed 1,808,282 of 11,647,791 historical reports beyond $10^{-9}$. Among 260,583 high reports across the three times, just 2,300 changed. Of those, 1,890 errors decreased and 410 increased. In contrast, the smaller retraining changed 10,977,537 reports overall and 225,187 high reports, with 175,233 improved and 49,954 harmed in that class.

* Against b itself, one step improved both scores in 14 of 15 smaller and six of 15 historical comparisons. In eight historical comparisons it made no changes. The average high changes were −29.21% and −6.23% respectively.
* Against [P248](grid-results.md), it improved both scores in just four smaller and two historical comparisons. It reduced high MAE in 14 smaller and three historical comparisons. The three historical gains were all in Chile. The average high change against P248 was −10.65% on smaller and −2.97% on historical models. The corresponding **increases** in overall error were .28% and .003%. Both starting rules already passed the 30 main comparisons.
* On [full GEOFON](../results/radial_fit/full/geofon_scores.csv) the single step beat P248 on high MAE at all three deadlines and overall at two. One larger training run on the same events is a training-budget check.

## Planned alternatives

The primary fit P264 allowed convex combinations of b, p, h, the ordinary corrected median and the mixture median. It interpolated between two sets of coefficients according to the initial p. [All configurations](protocol-264.md) were specified before scoring. The percentage pairs are equal-cell changes in overall / high MAE against the original mixtures. Passes require both endpoints against **both** references. Stress tests use the full rounding interval with event sharing and movable high membership, keeping the original sequence weights. At zero detected precision they use observed labels.

| Method | Smaller change | Historical change | Passes smaller / historical | Stress smaller / historical |
|---|---:|---:|---:|---:|
| P264 primary | −5.29 / −41.46 | −3.14 / −18.78 | 15 / 13 | 15 / 10 |
| Observed labels only | −5.29 / −41.52 | −3.13 / −18.90 | 15 / 13 | 15 / 9 |
| Full intervals | −5.30 / −41.39 | −3.14 / −18.68 | 15 / 13 | 15 / 10 |
| Separate station labels | −5.29 / −41.45 | −3.14 / −18.77 | 15 / 13 | 15 / 10 |
| No sequence reweighting | −5.37 / −41.73 | −3.10 / −22.32 | 15 / 11 | 15 / 7 |
| Protect all instead of low | −5.37 / −41.89 | −3.11 / −19.72 | 15 / 12 | 15 / 9 |
| Constant weights | −5.37 / −40.17 | −3.15 / −18.05 | 15 / 14 | 15 / 10 |
| **One step** | **−5.24 / −39.60** | **−3.15 / −17.93** | **15 / 15** | **15 / 11** |
| Start from p | −5.36 / −41.71 | −3.00 / −18.31 | 15 / 10 | 15 / 10 |
| Start from P248 | −5.44 / −38.09 | −3.14 / −18.57 | 15 / 13 | 15 / 10 |
| Rounded quarter step | −2.90 / −16.68 | −2.56 / −12.97 | 15 / 15 | 15 / 11 |
| P248 | −5.50 / −32.52 | −3.16 / −15.99 | 15 / 15 | 15 / 11 |
| P261 without offsets | −5.33 / −41.79 | −2.96 / −21.45 | 15 / 10 | 15 / 7 |

P264 raised historical Taiwan all-record MAE against the pool by .000378 and .000109 at 1 and 3 seconds. The single step avoided both failures by keeping b there. **The evidence for the extra label modeling is limited.** The three other label variants all passed the same number of nominal comparisons as the primary fit. Changing how many weights are estimated had a bigger effect on the pass count. The [next comparison](protocol-265.md) isolates what matters for the simpler rule.

## Remaining failure modes

* The worst high MAE changes for the single step were negative in every main comparison against both references at the half-step stress. Overall MAE could rise against the equal pool in historical INSTANCE at all three deadlines and CWA at one second. Sequence jackknife upper limits supported both MAE improvements against both references in seven smaller and seven historical comparisons. Leaving out any one sequence preserved both changes against both references in 14 smaller and 14 historical comparisons. These descriptive checks hold the forecasts fixed and do not account for the development search.
* Preventing an increase in the [mean of the worst 1–5% of residuals](paired-shortfall.md), as well as passing both MAEs, succeeded for the one-step rule in 12 smaller and only four historical comparisons against both references. Against the original mixtures alone the counts were 13 and 15. Alert behavior also differs from magnitude MAE. At one second on historical GEOFON, only 21 of 562 high records crossed the M7 threshold, alongside 68 false crossings. The timing assumes a known P arrival.

## Numerical verification and reproduction

An initial optimization stalled in calibration before any held-out score was inspected. In INSTANCE fold 1 at three seconds the measured excess .000000000000152 exceeded the solver's internal acceptance cutoff of .0000000000001. The original algorithm also stalled on smaller CWA. We [added a small contraction](../results/audit/corrections.json) toward the starting report when within the objective tolerance, using convexity to limit its cost, evaluated both scores again and reran every assignment. The fitting objective and numerical acceptance thresholds remained the same.

All 1,650 fits had positive lower mass in the required classes. The largest measured gap was below $10^{-7}$ and maximum constraint violation below $3.7\times10^{-15}$. The independent reconstruction of the selected label distributions from integrated masses and moments agreed to within $1.3\times10^{-15}$. Every forecast replayed identically from its saved coefficients. The shared-interval evaluation replayed to within $2.1\times10^{-15}$ in 1,551 paired comparisons. P248, the quarter step and P261 without offsets matched earlier scores. See [separate numerical checks](radial-checks.md).

After [P261](transport-fit.md), run

~~~sh
python -m experiments.radial
python -m experiments.radial_audit --scale pilot geofon chile instance stead cwa
python -m experiments.radial_audit --scale archive geofon chile instance stead cwa
python -m experiments.radial_audit --scale full geofon
~~~

Use the decisions tables for all coefficients and the scores tables for per-deadline comparisons. In this study we ran the same commands with `--fit-only` and then `--resume` to keep fitting and the inspection of held-out scores separate.
