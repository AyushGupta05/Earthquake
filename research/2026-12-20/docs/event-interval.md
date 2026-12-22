# Which gain survives uncertainty about earthquake magnitude?

[Plan published before scoring](https://github.com/AyushGupta05/Earthquake/blob/39ce65d9bef4578227e740a86b66cd7564dae061/research/2026-12-20/docs/protocol-257.md) · [Original scores](grid-results.md) · [Algorithm](../experiments/event_interval.py) · [Audit](../experiments/event_audit.py) · [Tables](../results/event_interval)

**The reduction in high-magnitude MAE survived much larger changes than the reduction in overall MAE.** Each earthquake can move by up to .10 magnitude in either direction, with one common magnitude across stations and both forecasts. It can enter or leave the high group. P248 still strictly improved high MAE in all 15 smaller and all 15 historical comparisons against **each** reference. Its weakest remaining high MAE advantage across those 60 comparisons was about .00367 magnitude.

The narrowest margin for all-record MAE on the historical models vanished at a movement of just .00286. On the smaller models the narrowest was .03113. These are worst cases, allowing an adversary to choose a different direction on each earthquake with full knowledge of the reports. They give no probability of reversal.

## Primary outcome

Look at all recordings and at all high labels under the same possible catalogue. To claim protection both criteria must hold **for every such catalogue**, so it is enough to maximize each change separately. Require all-record MAE not to increase and high MAE to decrease strictly. Each entry gives the number of catalogue/deadline pairs that pass. The final column requires the two criteria against each of the two references. The time windows are 1, 3 and 5 seconds after the arrival.

| Model set | Allowed movement | Three mixtures | Equal pool | Both |
|---|---|---:|---:|---:|
| Smaller | 0 | 15 | 15 | 15 |
| Smaller | Half step | **15** | **15** | **15** |
| Smaller | .005 / .01 / .02 | 15 / 15 / 15 | 15 / 15 / 15 | 15 / 15 / 15 |
| Smaller | .05 | 14 | 15 | 14 |
| Smaller | .10 | 12 | 12 | 12 |
| Historical | 0 | 15 | 15 | 15 |
| Historical | Half step | **15** | **11** | **11** |
| Historical | .005 / .01 / .02 | 15 / 15 / 15 | 13 / 11 / 5 | 13 / 11 / 5 |
| Historical | .05 | 12 | 3 | 3 |
| Historical | .10 | 7 | 3 | 3 |

Half step gives each event half the coarsest grid fitting all observed magnitudes in that evaluation catalogue to within .000002. It is .05 for INSTANCE, .005 for STEAD and CWA and .0005 for Chile. For GEOFON none of those grids fits. Its three half-step entries use **no perturbation**. The common-radius rows move GEOFON too. Precision here is a sensitivity parameter for fixed reports. The forecast itself estimates resolution on its calibration data.

On historical fits, the four failures at half step were all due to all-record MAE versus the equal pool. On [INSTANCE](../results/event_interval/archive/instance_changes.csv) the largest increases were .004047, .004569 and .004949 at 1, 3 and 5 seconds. On [CWA](../results/event_interval/archive/cwa_changes.csv) the one-second margin missed by only .000029. These numbers do not show errors in the catalogue. They measure the sensitivity of a comparison against a close competitor.

### Smallest movement where either overall comparison can fail

For each cell take the smaller of the two radii against the original mixture and equal pool. We report the lower end of each bracket rounded to five decimal places. Each bracket spans at most .0000001 magnitude. The search stops at .25. The ≥ symbol marks a comparison that remained favorable up to the cap.

| Model set and catalogue | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| [Smaller GEOFON](../results/event_interval/pilot/geofon_radius.csv) | .14804 | .18022 | .15039 |
| [Smaller Chile](../results/event_interval/pilot/chile_radius.csv) | .03113 | .05971 | .05146 |
| [Smaller INSTANCE](../results/event_interval/pilot/instance_radius.csv) | .10282 | .14640 | .16390 |
| [Smaller STEAD](../results/event_interval/pilot/stead_radius.csv) | .12113 | .10898 | .10982 |
| [Smaller CWA](../results/event_interval/pilot/cwa_radius.csv) | .20318 | ≥.25000 | .22043 |
| [Historical GEOFON](../results/event_interval/archive/geofon_radius.csv) | .21644 | .18674 | .19535 |
| [Historical Chile](../results/event_interval/archive/chile_radius.csv) | .01658 | .01112 | .01816 |
| [Historical INSTANCE](../results/event_interval/archive/instance_radius.csv) | .00443 | .00620 | .00737 |
| [Historical STEAD](../results/event_interval/archive/stead_radius.csv) | .02084 | .01949 | .01991 |
| [Historical CWA](../results/event_interval/archive/cwa_radius.csv) | .00286 | .01456 | .02021 |
| [Full GEOFON](../results/event_interval/full/geofon_radius.csv) | .12659 | .14256 | .13568 |
| [Earlier USGS](../results/event_interval/earlier/earlier_radius.csv) | .06955 | .06225 | .06642 |

The [earlier USGS](earlier.md) panel passed all three primary comparisons at .05 against both references, with M6 membership allowed to change. The same study failed a [separate test of the worst absolute residuals](interval-tail-results.md). This distinction is important for any practical interpretation.

## What changes when a magnitude crosses the cutoff?

Among both original five-catalogue panels and the two main references, the first high MAE reversal with moving membership occurred on historical CWA at 5 seconds against the three mixtures, at about .18402. Holding membership fixed moved it to .24081. At 3 seconds on the same panel the moving-membership radius was .20038 and the fixed version passed through .25. All the remaining high MAE comparisons against the two main references held through .25.

We also compared P248 directly with its own simpler rounded quarter step. Against this reference it passed the two criteria on 15/15 smaller and 12/15 historical comparisons both before perturbation and at half step. At a common .05 the counts became 12/15 and 6/15. It passed all three deadlines on earlier USGS and full GEOFON at .05. The quarter step is an important control for any claim about the projection.

All main-reference pass flags at the listed radii agreed using stored centers and using exact decimal grid positions for threshold ties where a grid was found. One secondary flag changed. On historical INSTANCE at 3 seconds against the quarter step and radius .10, moving high MAE changed by +.000066 using the stored values and −.000022 after decimal alignment. A threshold equality can admit or exclude an entire earthquake.

## Computing the exact maximum

For earthquake e let $a_i,b_i$ be issued reports and $w_i$ fixed nonnegative weights. Define
\[
 H_e(v)=\sum_{i\in e}w_i(|a_i-v|-|b_i-v|),\qquad n_e=\sum_{i\in e}w_i>0.
\]
A v in the event's allowed interval must be shared by all its recordings. Between consecutive **reference** forecasts $H_e$ is convex. Its maximum on any closed interval is therefore attained at one of the two interval endpoints or at a reference forecast inside. The [native calculation](../experiments/event_interval.cpp) sorts both sets of forecasts, integrates the signed slope changes and evaluates every relevant corner. This gives both the maximum and an attaining magnitude. For all-record MAE sum the event maxima and divide by total mass. For fixed membership restrict the sum and denominator to the original high events.

For an updated high group with cutoff T, exclude any event with upper endpoint below T. Require any event with lower endpoint at least T. For each possible event let $v_e^*$ maximize $H_e$ over the part at or above T, and put $h_e=H_e(v_e^*)$. The remaining optional events may stay below T or enter. Sort them in decreasing order of $h_e/n_e$. Take the best ratio
\[
 \frac{\sum_{e\in F} h_e+\sum_{j\le k}h_{(j)}}
      {\sum_{e\in F} n_e+\sum_{j\le k}n_{(j)}}
\]
over prefixes, with F the required set and positive denominator. To prove this, let z be an optimal ratio. Adding an omitted event with ratio above z increases it, as does deleting a selected optional event below z. Ties can be ordered arbitrarily. If nothing is required, one best event suffices. An event with a small **negative** change can worsen the conditional average, so simply retaining the positive contributions does not compute the worst conditional MAE difference.

Larger radii produce nested sets of possible catalogues. Each worst change is nondecreasing even at entry or exit jumps. This allows bisection without interpolating across a jump. The right limit at zero permits an event exactly at T to leave. Sorting costs $O(n\log n)$ for n records. Each subsequent test is linear in n plus sorting the optional events. Solving to precision $\epsilon$ over $[0,R]$ requires at most $O(1+\log(R/\epsilon))$ tests. Numerical brackets use floating-point arithmetic.

For a forecast affine in parameters, each event maximum is a maximum of convex functions of the parameters and the denominators are fixed within each scenario. All three worst differences are convex. A maximizing common catalogue yields a separating direction by averaging the signed forecast features on the selected recordings. This is one way to protect overall error during fitting.

## Checks and limitations

All 3,510 stress cases and 567 radius searches include direct replay checks on the original recordings. The largest disagreement between the piecewise calculation and direct rescoring at the returned labels was below $2\times10^{-15}$. [Small exhaustive checks](../tests/test_event_interval.py) include ties, rational labels, unequal event mass, simultaneous entry and exit and an immediate reversal above zero. The audit rechecks nominal scores against the original matched tables. The steps require the same inputs as the [residual study](interval-tail-results.md#reproduction).

~~~sh
python -m experiments.event_interval
python -m experiments.event_audit --scale pilot geofon chile instance stead cwa
python -m experiments.event_audit --scale archive geofon chile instance stead cwa
python -m experiments.event_audit --scale full geofon
python -m experiments.event_audit --scale earlier earlier
~~~

These are conditional results for the fitted forecasts on the recorded events. The calculations allow adversarial outcomes and leave the training labels and class thresholds unchanged. They do not imply that the correct physical magnitude lies in any tested interval. [Magnitude uncertainty](https://academic.oup.com/gji/article/213/2/940/4819287) and [the use of different magnitude scales](https://www.usgs.gov/faqs/why-do-usgs-earthquake-magnitudes-differ-those-published-other-agencies) can affect catalogues in other ways. [Learning from interval targets](https://arxiv.org/abs/2510.20925) and [proxy-based forecast evaluation](https://arxiv.org/abs/2109.02432) address related uncertainty problems. The comparison here asks when an existing ranking changes with a common event label and a label-dependent evaluation subset.
