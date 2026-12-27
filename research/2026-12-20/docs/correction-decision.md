# Research decision for 26 December 2026

**Theory only. Stop the two-fraction model.** The experiment missed its predeclared threshold. The mathematical result is conditional and its assumptions fail a necessary check in 10 of 15 historical cases. The evidence does not support a NeurIPS or ICML submission.

[Read the ten-page report](../artifacts/earthquake-decision.pdf) · [Review every comparison](correction-results.md) · [See the frozen plan](https://github.com/AyushGupta05/Earthquake/blob/1da2001d7cc907d0f991c13367ce9d55784ec1e4/research/2026-12-20/docs/14-hour-research-plan.md)

## What was actually achieved?

All five catalogues and all three early windows were retained. Tail MAE uses the actual high labels. Overall MAE uses all recordings at their original frequency. All data below had been examined previously. The stronger reference can differ across metrics.

| Decision on the 15 historical cases | Both metrics pass vs CatBoost | Both pass vs all three references | At least 5% tail gain and overall protected vs all three |
|---|---:|---:|---:|
| Full existing challenger B | 4 | 4 | 4 |
| Fixed 0.05 step selected in earlier exploration | 15 | 12 | 0 |
| One fraction with complete hindsight | 15 | 15 | 8 |
| Two fractions with complete hindsight | 15 | 15 | 9 |

The historical fixed step shows that small gains were possible. A step size of 0.05 means using 5% of the forecast difference. It does not specify an error reduction. The last two rows use every answer to optimize separate coefficients per case. Neither is a trained or deployable result.

The extra material win was Northern Chile at one second. At all six GEOFON and Taiwan deadlines the two-fraction family needed an increase in ordinary MAE to reach 5%. All 15 exact tail gains survived individual sequence omissions in sign. None of the 15 boundary optima kept the overall cap through all omissions. False positives increased on 13 cases. This is evidence about the optima on reused earthquake recordings, with no independent deployment evaluation.

The [complete table](correction-results.md) includes absolute errors, changes, all five scored controls, missing calibration support, omitted sequences, misses, false positives, four time-task audits and the skipped comparisons. The [certificates](../results/correction/certificates.csv) and [verification results](../results/correction/verification.csv) make the numerical check inspectable. Six naive floating-point conversions violated the strict cap. Feasible nearby binary64 coefficients recovered the same 15 and 9 counts, with no tolerance on the cap.

## Why stop here?

The [prior-work comparison](correction-priority.md) identifies the correction family as a two-input Choquet integral. The predeclared rule required all 15 original passes and at least ten with a 5% gain before fitting. It was one short even after seeing the outcomes. The 5% rule governed spending. The initial research goal only required a strictly lower tail MAE and no higher overall MAE.

**Not run.** Fitting the correction and five controls, the nine other partition checks on fitted rules and new chronological evaluations on news, traffic, emissions and air quality. Their absence means no score. The audit of already existing records did run. No new training, reserved outcomes, paid computing or GPU was used.

## What remains worth scrutinizing?

The [sample theorem](correction-theory.md) gives matching orders for independent source observations under two explicit sets of assumptions. The setting has one shared policy, one frozen baseline, $K$ prediction-time groups, high-event frequency $p$ at the source, $J$ target environments, absolute gain $g$ in fixed units and allowable failure probability $\delta$. Under the specified margins the worst-case requirement is

$$
\Theta\left(\frac{Kg+\log(1/\delta)+\min\{K,\log J\}}{p}\right).
$$

The upper bound uses which groups occur in batches of high outcomes. The lower bound allows a learner to see every source feature and outcome. Its many-target example keeps the same group and outcome marginals and can give every eligible group positive high mass. A reversal shows why the assumption connecting source and target matters.

The [compatibility calculation](correction-scope.md) rules out invoking the theorem for the full CatBoost and B forecasts across the historical panel. Seven cases exceed the upper limit on ordinary deterioration. In three, B improves ordinary MAE more than the assumed absolute bound permits. Five remain undecided. That check uses only published aggregates and remains valid across the printed rounding intervals. It does not reject all other forecast pairs or a future population.

The [communication appendix](correction-communication.md) distinguishes exact adaptive expectations, finite messages from a site that sees all data, and requests for one group at a time. The two-known-law example needs exactly 1,321 independent pairs at 0.1% prevalence and 5% allowable failure with no ordinary increase. This number has no direct interpretation in earthquake recordings.

The claim needing independent review is the simultaneous lower bound under matched marginals and positive group mass. Rate arguments based on known set-coverage results could reduce its novelty. The assumptions are strong, the constructive constants are large, the proof addresses a single comparator, and the deployment setting has no validated instance. The [proof scope](correction-claims.md) records which checks were pursued after the empirical failure.

## Reproducibility

The [code and analysis snapshot](https://github.com/AyushGupta05/Earthquake/tree/d711ee7b7d6fd22ff43a490ae2949217f941c3a5/research/2026-12-20) was exported to a new directory without private data, saved forecasts or compiled study libraries. Both the working directory and the clean export passed 28 focused tests and 1,556 total tests. The total includes the focused tests. A first clean run reported 94 errors from 12 unbuilt C++ modules. Compiling those modules from the published sources resolved every error. No test was removed or weakened.

Use the [existing dependencies](../requirements-decision.txt) and a C++17 compiler for the full suite. The following commands were checked with Python 3.10 on macOS. The focused checks and proof arithmetic need no native study builds. A full reproduction of private row-level losses separately requires the saved development forecast bank as described in the [evidence guide](direction-reproduce.md).

~~~sh
cd research/2026-12-20
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -W error -m unittest discover -s tests -p 'test_correction_*.py' -q
python -W error -m experiments.correction_bounds
python -m experiments.check_freezes
python -m experiments.decision_public

for module in assignment edge_oracle excess_core gate_layers interval_transfer midpoint \
              monotone_core pair_cycles resolvent_native restart_core revision_core uncross
do
    python -m "experiments.$module" || exit 1
done
python -m unittest discover -s tests -q
~~~

The frozen-file check covered 1,358 entries including 88 documented changes. The public check reconciled 1,920 scores and 9,281 paired comparisons. The separate private replay reconstructed 1,455 saved scores. The aggregate comparison and the raw replay have different coverage.

Automated read-only review used `autoreview --mode local --no-web-search` on isolated changes. Four corrections were accepted. The verifier now checks every reference and paired change. It retains ordinary checks if an omission removes all high outcomes. The sample calculator brackets logarithms before computing a ceiling. The price statement now requires an attainable gain. Final reviews were clean. These checks do not substitute for peer review.

The [report source](../paper/earthquake-decision.tex) builds with Tectonic. The rendered gain cells, absolute errors, paired changes, control pairs, support counts and compatibility ratios were checked against the published tables.

## Clock and next decision

| Milestone on 26 December | UTC | IST |
|---|---|---|
| Research began after storage cleanup and protocol freeze | 09:42:01 | 15:12:01 |
| Hindsight gate failed, empirical search stopped | 09:59:19 | 15:29:19 |
| Clean export completed its full verification | 11:04:43 | 16:34:43 |
| Final storage integrity check completed | 11:06:43 | 16:36:43 |
| Hard cutoff for the three-hour theory fallback | 12:59:19 | 18:29:19 |

The empirical decision took 17 minutes 18 seconds. Verification of the clean export finished 1 hour 22 minutes 42 seconds after the start. The final storage check ended after 1 hour 24 minutes 42 seconds. Only final reporting and publication followed. The 14-hour limit was 23:42 UTC, or 05:12 IST on 27 December. The default extension was zero. One extra block of at most four hours would require explicit approval and a single unresolved check capable of changing the decision under the frozen rules. No extension is recommended or active.

**One possible future experiment, separately authorized.** Reopen only with an independently trained, frozen waveform representation using the same single-station prefixes and enough independent high sequences for fresh testing. Lock the inputs, groups, chronology, uncertainty analysis and one challenger before accessing evaluation labels. Compare with CatBoost given identical features as well as the original neural mixture and pool. Score once. Require 15/15 original passes, at least ten 5% reductions and the predeclared robustness checks. Stop on failure or insufficient evidence. A successful earthquake result alone would still leave generalization to other tasks open.
