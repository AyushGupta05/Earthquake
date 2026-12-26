# How sensitive are the gains to catalogue revisions?

Treat the published label for event \(e\) as uncertain within \([y_e-\delta,y_e+\delta]\). Let **one** revised magnitude apply to all its stations. No event can choose a different label for different methods within a paired comparison. The stress test allows different events to move in different directions. It holds models fixed.

For forecasts \(a_i\) and references \(r_i\), the change summed over an event is
\[
 D_e(z)=\sum_{i\in e}(|a_i-z|-|r_i-z|).
\]
Its slope jumps up at a forecast and down at a reference. Its maximum on any interval is at an endpoint or at one of the references. In particular if every move is upward, the worst endpoint is always the lower one. This gives the exact worst over all feasible revisions of overall MAE by adding the individual maxima and dividing by the record count.

For high-label MAE distinguish events necessarily above \(T\), optionally above \(T\), and always below. Recalculate each eligible maximum on the intersection with \([T,\infty)\). Include all mandatory events. Sort optional events in descending order of the maximum divided by their station count. Compare all prefix averages including the empty prefix when there are mandatory events. The largest ratio is exact. At any candidate ratio the numerator minus that ratio times the denominator is largest when including exactly the optional events above it. This also covers a high-label sample consisting solely of optional events, provided the final denominator is positive.

[Code](../experiments/revisions.py) evaluates absolute shifts of 0, .005, .01, .025, .05, .10 and .20 on each catalogue's own scale. [Tests](../tests/test_revisions.py) exhaust all relevant combinations in small examples, including forecasters that revise some cases upward and others downward. Overall and high-label worst cases may use different revisions. Each endpoint must survive its respective stress to support a claim for every admissible revision.

These radii are hypothetical. They are not estimated label uncertainty. The test is deliberately adverse and does not account for retraining on corrected labels. The independently supplied Chile estimates, where present, provide a different check on the same problem.
