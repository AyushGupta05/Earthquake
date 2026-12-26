# Protecting intervals in real forecasts

[Mathematics](scale.md) · [Design](protocol-95.md) · [Calibration](../experiments/scale_fit.py) · [Reproduce](../experiments/scale_audit.py) · [Earthquake results](../results/scales/) · [Other regression tasks](scale-transfer.md)

**Purpose.** Can a station increase selected predictions without harming even one large observation and without shifting too much error into a particular part of the magnitude range? The fitting criterion asks for no extra calibration cost in each half-unit interval. It accommodates a 5% probability of arbitrary label replacement at each row. It can stall between ranges and resume later. The guarantee for **individual high labels** is pointwise. The guarantee by range is empirical. We keep those claims separate throughout.

## Forecast and cost

Given incumbent r and candidate v use the upper limit \(u=\max(r,\min(v,r+1,T))\), where T is the catalogue's high-label cutoff. Solve [the threshold problem](scale.md#3-construction-and-maximality-of-the-fitted-prediction) with Lipschitz constant 2, using the same compact calibration panel and weights as the earlier experiments. At a deadline this is a lookup with two scalar predictions. The optional **locked** version limits u further to keep r and the answer on the same side of each of 3.95, 4, T−.05 and T. Refit with the new limit. Neither variant consults station coverage at prediction time.

| Budget | Incumbent r | Candidate v | Role |
|---|---|---|---|
| Five | Three free members | Designated P69 | Primary, one model shared |
| Fifteen | Three free members | Compact P58 | Larger comparison |
| Three | Equally pooled heterogeneous triplet | Designated P69 | Different incumbent |

The table below compares with the incumbent in that row. Percentages are equal averages of within-cell percentages. “Event” also requires the two MAE changes to pass with each earthquake given equal weight. “Family” requires the sequence jackknife simultaneous check. “False” is newly crossing the catalogue-specific threshold with a label below it.

| Historical budget and decision | Pass | Overall | Large | Event | Family | False |
|---|---:|---:|---:|---:|---:|---:|
| Five, P95 | 15/15 | −0.87% | −10.68% | 6 | 6 | 2,755 |
| Five, locked | 15/15 | −0.85% | −9.34% | 6 | 6 | 0 |
| Five, half from r to u | 15/15 | −0.86% | −8.25% | 9 | 7 | 0 |
| Five, u | 13/15 | −0.94% | −16.50% | 4 | 6 | 11,623 |
| Fifteen, P95 | 15/15 | −1.35% | −11.93% | 10 | 6 | 6,159 |
| Fifteen, locked | 15/15 | −1.32% | −10.42% | 10 | 6 | 0 |
| Fifteen, half | 15/15 | −0.97% | −7.69% | 10 | 7 | 0 |
| Fifteen, u | 15/15 | −1.46% | −15.38% | 10 | 7 | 7,922 |
| Three, P95 against its own pool | 10/15 | −0.37% | −4.46% | 5 | 5 | 5,604 |

For every budget P95 harmed **zero high-label records against its own incumbent**, including all deadlines. Only the locked fit preserves all four threshold decisions. At five and fifteen, P95 also passed the 95–99% residual CVaR band in all 15 cells. It failed to improve both MAEs over the unrestricted P58 in every comparison where P58 was evaluated. The larger-budget full move u was a stronger control than the fit on the original two errors. Against that same original baseline, [unrestricted methods](../README.md) achieved larger gains but can harm large records individually.

The five-member event comparison loses at 1 s in Chile, at 1 and 3 s in GEOFON and at every deadline in Italy and Taiwan. The high-label gains remain under event weighting. The failure is overall error. For example Taiwan 1 s moves by −.000450 under record weighting but +.005706 under event weighting. Protecting a unit of magnitude does not in itself protect a change in the way observations are sampled.

**The three-member distinction matters.** Relative to the original free mixture the three-network P95 meets the two point criteria in all 15 historical comparisons with −1.43% overall and −10.96% high MAE. It increases 122,184 individual high-label errors against that free reference. Relative to the actual incumbent it has no high-label harms but misses overall at 1 and 3 s in Chile and all three deadlines in Taiwan. The three-member locked rule keeps decisions relative to its own pool only. The ledger and alert tables include both references explicitly.

## How much precision transfers between scales?

For a given range, the change is the difference in absolute error after clipping both labels and estimates to this range, averaged over **all** records. These changes sum to the ordinary MAE change. Let H be the sum of their positive parts and G the negative parts in absolute value. For a continuous rescaling with slopes in [1,R], the worst MAE change is \(RH-G\). This is exact since slopes can be chosen separately. The reported sensitivities concern the fixed point decisions. They do not involve retraining on labels in a different unit.

* Five networks had 36 ranges with a positive error change out of 150 ranges with movement, pooled over 15 cells. The smallest non-degradation ratio G/H was 2.152. Thus **every** rescaling with half-unit slopes between one and two still passed overall MAE in all 15 cells. At fivefold the count was 12/15. The half step passed all 15 at fivefold.
* At fifteen networks there were 17 such ranges out of 150. The smallest ratio was 17.56. The full and half steps also passed all 15 under fivefold rescaling. The robustness test alone is insufficient to choose the learned rule.
* Fitting directly guards each range on the calibration panels. The aggregate range-wise failures on test records establish the limit of this statement. The questions of sample reuse, held-out sequences, prevalence and deployment remain open.

## GEOFON and Chile after smaller disjoint retraining

| Budget | Compared with | P95 pass | Overall | Large | Event | Residual band |
|---|---|---:|---:|---:|---:|---:|
| Five | Free mixture | 5/6 | −1.72% | −26.39% | 3 | 5 |
| Fifteen | Free mixture | 6/6 | −2.72% | −27.44% | 5 | 6 |
| Three | Its own heterogeneous pool | 6/6 | −1.97% | −26.76% | 5 | 6 |

At five networks the miss was Chile 1 s, +.000751 overall and −.471264 on high labels. The fixed half step, the .1-wide grid and the .2 replacement fraction passed all six. The three-member method passed just three of six against the original free mixture. The 15-network method passed all six against each of the free mixture, the matched free-15, ordinary readout and 15-member equal pool. Its uncalibrated full move also passed all six against the original reference with larger average high-label improvement.

## Reproduction and table keys

Run after the [P93 comparison](five-results.md) for five networks or the corresponding P69 or P58 analysis for the other budgets.

~~~sh
python -m experiments.scale_audit geofon chile instance stead cwa --scale archive --models 5
~~~

Use 3 or 15 for the other budgets, and replace archive with pilot for separately retrained models. In a separate corrected California workspace use archive, ceed_local and 15. The [result folders](../results/scales/) contain ledger, controls, paired and alerts files, the P95 training range costs, a design table for every learned variation, held-out scale diagnostics and the raw held-out changes by interval. The extra reporting step uses one prefix at a time. The precomputed endpoints include neural and auxiliary inference. The timings of the scale calculation alone must not be quoted as total latency.
