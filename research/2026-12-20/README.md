# Reducing error on large earthquakes from the first five seconds

Can a station report a more accurate magnitude for large earthquakes without increasing mean absolute error across all records? We test this at 1, 3 and 5 seconds after the P arrival in each of five catalogues. Every estimate uses one station. Each deadline is evaluated separately. This is a retrospective research study. It has no operational early-warning validation.

This directory extends the [original experiments](../../tailrisk/README.md) at commit [fa20323](https://github.com/AyushGupta05/Earthquake/tree/fa20323025f8ff9c94b0fde744bf6b30f0d8f03f). The first deposit records development decisions and working code before inspecting any California prediction errors. The method choices on the original five catalogues are **exploratory**. Earlier protocols were saved locally as the work progressed. A local hash or date does not amount to external preregistration.

## What looks most promising?

**[Learning when observations should override the forecast model](docs/predictable-results.md)** passed all 15 smaller retraining comparisons. P153 reduced high-magnitude MAE by **38.61%** and overall MAE by **5.03%** on average, or **12.96%** and **4.47%** after pooling recordings. It also passed against both the equal pool and fifteen ordinary mixture networks in each case. Nine comparisons passed the simultaneous uncertainty check. A simpler plug-in estimator gave slightly lower average high MAE. This is a later exploratory analysis of familiar catalogues.

**[Comparing forecasts by transferring residuals](docs/exchange-results.md)** gave smaller high-magnitude and overall errors at every deadline on all five original catalogues. The mean reductions were **38.02% and 4.88%** on separately retrained smaller networks, or **11.18% and 4.74%** when pooling the recordings. It also beat a fifteen-network ordinary ensemble in all 15 comparisons there. The [rule](docs/exchange.md) estimates how much to trust a forecast comparison after assigning the error from one earthquake to another. An important control with the same menu and only observed labels also passed all 15. The new estimator's incremental value is unresolved. This is a secondary experiment. The original primary methods and their failures remain below.

The [mathematical result](docs/block-guard.md) concerns the cost of adapting to dependence. It gives a finite guarantee under independence and a proposed matching leading constant for bounded rare gains. The [first attempt](docs/pairing-guard.md) and its replacement both have serious finite-sample failures. This result concerns estimating gains, without a guarantee of lower forecast error.

[Estimating the full covariance of the comparisons](docs/menu-covariance.md) gives a proposed simultaneous guarantee for any fixed linear contrast. [Its measurements](docs/gain-results.md) improved high-gain estimation on small samples and passed 15/15 on the earlier networks but only 9/15 on the smaller retrained networks.

**[A proposed bound for correcting a wrong model](docs/restart.md)** uses the size of the actual measurements to decide when to resume an update. The [second result](docs/menu-geometry.md) identifies cutoff probabilities from expected absolute-error differences with as few as three distinct forecasts. Both concern estimating comparisons under stated assumptions. Their use in choosing forecasts is an empirical question.

**[Using every other group](docs/leave-out.md)** gives a proposed sharp regularizer of 17/8 for a self-normalized estimator. [Products of evidence](docs/evidence-products.md) and [a second-moment bound](docs/leave-guard.md) offer two other ways to account for correlation between estimates. The [28-task experiment](docs/restart-results.md) showed a 57% reduction in high-pair estimation error for a sequential rule, with a simpler variance bound slightly ahead. The [separate 25-task test](docs/ctr-results.md) of an earlier method missed both primary targets.

## What happened on later earthquakes?

[Refitting on all 90,113 eligible USGS training records](docs/usgs-results.md#separate-fit-on-all-eligible-records) increased the test support to 103 M6+ recordings of 21 earthquakes. The protected P127 rule with 15 networks reduced mean high MAE by 15.06% and overall MAE by 2.74%. Its much simpler whole step was competitive. It preserved the original zero M6 calls. This study overlaps the primary USGS test.

**[The USGS time test passed](docs/usgs-results.md)** at each deadline. With zero M6+ calibration examples, P137, P58 and P66 coincided and reduced high error by 4.00% and overall error by 2.28%. A simpler tilted endpoint improved both by more. The [three-network test of residual borrowing](docs/protocol-146.md) reduced the two by 8.70% and 3.45%, with a larger sample showing 7.92% and 3.58%. This secondary comparison was specified before scoring. Only eight sequences support the primary high comparison. All six M6 calls by that three-network method at 5 seconds in the primary sample were false. These are estimates of magnitude, with no evidence of reliable warning decisions.

**[Japan's chronological test failed at all three deadlines](docs/japan.md).** P58 reduced ordinary MAE by 10.75% on average and raised M6+ MAE by 8.00%. The rule assigned 0.10% weight to a tilted forecast that would have reduced both errors, by 21.09% and 34.85%. Those controls were fixed before training. The test includes ten large events from seven sequences. The [study of repeated evidence](docs/pairing-results.md) also failed to fix this. A simpler residual regressor and a fixed half step are serious alternatives.

In [Japan's five rotating folds](docs/japan.md), P58 passed all three deadlines, even when evaluated on exactly the chronological test records with the new fits. P145 reduced M6+ MAE by 30.03% on average across the full rotating test, with 884 new false crossings over the three deadlines. The test design changes the conclusion.

The [proxy diagnostic](docs/trim-vote.md) developed after seeing Japan put more weight on the tilted forecast and passed there. The endpoint alone still did better, and the diagnostic left **all 60** earlier calibration decisions examined in that report unchanged. The [USGS time split](docs/usgs-data.md) brings a separate obstacle. After removing sequences shared with later periods the primary calibration sample had no M6+ observations. The additional uncapped training run has two high calibration sequences.

[Predictable weighting](docs/predictable-results.md) improved estimates of the benefit to rare cases in small calibration sets, yet simpler choices remained competitive. [Comparing every pair](docs/paired-oracle.md) relaxes a key assumption about stations with a common label. Its [exact examples](docs/paired-checks.md) show both a gain over a single learned weight and sensitivity to a wrong model. [Reassigning whole labels](docs/assignment.md) preserves observed magnitudes and their frequencies. [Exact calculations](docs/assignment-checks.md) show how a false assumption about relative probabilities can raise the error even when the method predicts a gain. [Limiting each adjustment](docs/origin.md) can reduce that damage. [Exact and simulated checks](docs/origin-checks.md) quantify the cost. A [new comparison using the analytic model mean](docs/excess.md) aims to reduce the simulation burden.

**[Full-size GEOFON, later Japan and later USGS](docs/predictable-results.md#later-events-and-full-training)** each gave both point improvements with P153 at 1, 3 and 5 seconds. In later Japan the plug-in control still did better on average. All six new M6 crossings in the primary USGS test were false. These later analyses build on previous results from the same experiments.

## How much of an estimated gain should we trust?

The [pairwise approach](docs/paired-results.md) reduced high-gain estimation error against observed gains by 38.3% at 32 calibration groups and lost against a scalar model. [Assignment averaging](docs/assignment-results.md) even predicted a reduction in high pair error where the measured change was an increase. The [one-panel alternative](docs/excess.md) uses a known model mean and simulates only a correction. [Controlled calculations](docs/excess-checks.md) show a sharp practical tradeoff under a wrong model. [Stratification](docs/stratified-quantiles.md) can reduce simulation error for bounded differences of losses. These are separate estimation results. None proves a gain after forecast selection.

## Five-catalogue result

**[P58 and P66 both passed all 15 smaller retraining comparisons](docs/pilot-results.md)** at 1, 3 and 5 seconds. P58 reduced high-magnitude MAE by 34.70% and overall MAE by 4.33%, averaging percentage changes equally across comparisons. P66 reduced them by 35.19% and 4.63% and passed against all six reference methods. Pooling individual records instead gives 6.60% and 8.78% high-magnitude reductions. Taiwan supplies 95% of the high records.

The fixed full-size comparison keeps P58 as the primary method, P66 as its station extension and the tilted endpoint alone as a competitor. The simpler endpoint beat P58 on both errors in 14 pilot comparisons. It passed just seven of 15 against the equal pool using the historical networks with strict prefixes. Individual errors and false threshold crossings can increase, and neither proposed method passed every statistical or worst-residual check. These pilots retrained 675 smaller networks on familiar catalogues.

**[Full-size GEOFON](docs/full-geofon.md)** is the first completed full retraining run, with 135 model fits. P66 reduced overall MAE by 5.01% and M7+ MAE by 19.04%, averaged over three deadlines. The tilted endpoint alone reduced both errors further at all three. The [supervised controls](docs/yardstick.md) give a second serious challenge. One selector passed 15/15 historical comparisons and 14/15 pilots. Changing the selection reference reversed those counts.

## What to try first

A [new test of later information](docs/bag-results.md) found that a model trained using five-second forecasts can improve much earlier decisions. A teacher using the current deadline worked about as well. The [optimization result](docs/bag-frontier.md) explains when the training uncertainty can be summarized by a single assignment of labels. The [Japan plan](docs/protocol-130.md), [data audit](docs/protocol-131.md) and [reproduction commands](docs/protocol-132.md) cover a separate chronological test on a public network.

Two comparisons help separate predictive information from postprocessing. [P120](docs/monotone.md) gave an increasing function of one score all the test labels. The pooled median could be recalibrated to improve on both P58 errors in every historical comparison, but failed in 11 of 12 smaller retraining comparisons. Limiting its slope to one ruled it out in 12 of 15 historical comparisons as well. [P119](docs/robust-pairs.md) examines how uncertain scores affect that calculation.

For individual protection, [P121](docs/retained.md) gives every large event a known fraction of its available improvement. [P122](docs/retained-results.md) passed all 15 historical comparisons at both network budgets with zero new protected crossings or large-label harms. A simple half step was more reliable than the learned curve on the first four five-model pilots. [A stronger control](docs/fold-fractions.md) also removed most apparent advantages of fitting the curve. The protection transfers to southern California, where the ordinary MAE still increased.

The [corrected northern California check](docs/california.md) has now been run separately. The protected P2 rule reduced average high-label MAE by 26.39% and overall MAE by 0.80%. P58 reduced them by 44.00% and 3.38% and also beat the same fifteen networks pooled at each deadline. Only 14 sequences support the high-label estimates. P58 increased 41 individual high-label errors across the three deadlines. The [separate 2024–25 test](docs/california.md#later-year-stress-test) passed against the original mixture in both regions. There were just four M5+ events. In the south it lost overall to the equal pool at all three deadlines.

A [randomized audit](docs/ray-results.md) identified a limit on what can be certified from some earthquake sequences about the others. A fixed upward step of at most .25 toward P58, stopping at the high cutoff, gained 11.96% on high labels and 1.43% overall in historical replay without harming a single high label. It increased the number of false threshold crossings. In the [four California transfer panels](docs/california.md#transferring-the-protected-corrections) the same step passed only five of twelve comparisons.

The three-network P69, P78 and P82 variants all raised overall MAE at 1 s in the Chile pilot. That makes the compute-matched comparisons especially relevant.

Could ordinary averaging explain this? [A hindsight comparison](docs/blend-results.md) gives the competitor every test label. No convex blend of three point forecasts with separate weights per fold could match both P58 errors in any of the 15 historical cells. Giving the competitor an additive offset let it improve on both in five. A [second randomized audit](docs/balance-results.md) found that the simpler event-level correction outperformed the proposed allocation in the main comparison.

For a method that protects each large observation, see [the largest feasible upward correction](docs/scale.md). It has a characterization of when two feasible policies can be combined without losing protection. In the [earthquake study](docs/scale-results.md), the five-network locked variant reduced mean and high-label MAE in all 15 historical cells, with zero new threshold crossings and no individual high-label harm. It missed 1 s in the retrained Chile pilot. A [simple five-network average](docs/five-results.md) passed that pilot but does not protect individuals. In [28 other regression tasks](docs/scale-transfer.md), the interval method met the two targets in 49 of 56 directions against the same five forests pooled.

[Removing the scale knots entirely](docs/continuum.md) leads to a proposed largest-class theorem. The stable rules that keep their decision when both endpoints shrink toward it form the largest class containing the fixed averages with a universally greatest feasible correction. This has a cost. On historical predictions, protecting every threshold left only a 0.17% average reduction on high labels at fifteen networks. [Protecting half-unit ranges while varying event weights](docs/continuum-results.md) gave 10.63% with zero high-label harm. The robust guarantee concerns the calibration law.

The [hindsight test](docs/constant-control.md) lets a single constant step use the test labels to match each rule's high-label saving. The fifteen-network interval rule beat that control in five of fifteen historical cells and five of the first nine retraining cells. A [relative allowance](docs/allowance-results.md) regained much of the accuracy lost by protecting every threshold, with no wins over that constant. [A projection identity](docs/rank-curve.md) explains when redistributing movement among ordered groups can improve an entire curve of constant steps on a known population. [The held-out test](docs/movement-results.md) found a consistent large-label benefit over a uniform half step, at a small overall cost in 14 of 15 historical comparisons at both network budgets. The [precision correction](docs/precision-106.md) documents small numerical violations of all-threshold protection.

A self-contained [working manuscript](paper/research.tex) gives the representation results and their limitations. Compile it inside the paper directory with a standard LaTeX distribution and the included source files.

For the machine learning question, [when can one distribution serve every tail price?](docs/posterior.md) gives a proposed characterization. [A full-menu test](docs/menu-law.md) finds rare but measurable conflicts. [Using them to correct individual forecasts](docs/menu-results.md) failed the joint objective. The [secondary specialist comparison](docs/menu-results.md#correction-to-a-secondary-comparison) now uses one designated network in both calibration and evaluation.

The [extended representation result](docs/compact-prices.md) removes the constant-rule assumption and includes exact arithmetic checks on 66,572 finite cases. A separate [mixture solver](docs/mixture.md) has a provable optimization gap. Its [residual application](docs/mixture-results.md) failed to generalize despite improving every calibration fit. The [GEOFON ablations](docs/ablation.md) include 150 additional fits.

At three networks, the [two ordinary mixtures plus one specialist](docs/constant-control.md) passed 15 historical and nine pilot comparisons against the three original mixtures. At five networks, the corrected ABCDE estimate passed all of these against its own five-member probability pool as well. Both are exploratory. See the [seed assignments](docs/seeds.md) and [retraining command](docs/fresh.md#single-command).

For comparison, the [deadline study](docs/interval-results.md) used three different likelihoods. One model per likelihood with a conservative adjustment at 1 s improved both MAEs in all 15 historical comparisons with the original baseline and all 15 with the same three models pooled. The simple schedule averaged −1.70% overall and −18.42% for large labels against the original baseline. A [learned combination](docs/interval-rule.md) gave −1.73% and −18.82%. Nearby choices reached the same number of wins. There is no clear evidence yet that learning this last step is necessary. [Decision counts](docs/boundaries.md) give the costs and outcomes when preserving thresholds.

The [budget comparison](docs/fresh-results.md#correction-to-the-fourth-deposit) corrects two threshold names in the fourth deposit. The earlier counts referred to each catalogue's large-label cutoff. M4 results are tabulated separately.

A separate [finite-population result](docs/rays.md) reduces the worst probability of an unsafe correction on a withheld batch to a single subset-sum problem. The [prespecified test](docs/protocol-114.md) and [results](docs/ray-results.md) are available. Its guarantee concerns a fixed batch and random assignment of groups.

## Main observations at the first checkpoint

* The [compact rule](experiments/compact.py) reduced all-record and large-earthquake MAE in all 15 development comparisons against the original three-network mixture. The equal-weight average of cell-specific changes was −2.77% and −20.62%, respectively. The comparison also passed against the equal pool of the 15 component networks and the prior eqdgr model, each separately. Some absolute margins against the pool are below 0.0001 magnitude units. These point results do not establish joint statistical superiority.
* The compact rule **uses 15 networks**. It combines a correction learned from stations that observed the same training events with a decision from at most two reweighted posterior medians. See [P58](docs/protocol-58.md), the earlier [comparison of model disagreements](docs/useful-vote.md), [station agreement](docs/site-contraction.md) and [P60](docs/protocol-60.md) for the version with calibration independent of neural training. [P63](docs/protocol-63.md) explains two unsupported Italian folds.
* The mathematical result concerns a different output, a [menu of forecasts for a range of tradeoffs](docs/finite-order.md). It removes crossings everywhere and protects each supported risk on the design law. [Optimal parallel depth](docs/parallel.md) is known for the specified gates. Risk protection need not transfer to new earthquakes. The best scalar evidence does not require ordering the full menu.
* Important negative results include [a causal decoder](docs/decoder-results.md), the CWA comparison against an ordinary boosted residual and [labels and timing](docs/limits.md). [P66](docs/protocol-66.md) was developed after examining the Taiwan failures. Please retain this distinction when reporting it.

The large-label cutoffs are M7 for GEOFON, M6 for northern Chile, M5 for INSTANCE, STEAD and CWA. Large-label error is the average absolute error conditional on the **recorded label** reaching this cutoff. The upper tail of absolute residuals is a separate statistic. The point criterion is strictly lower large-label MAE and nonincreasing overall MAE. A pooled average over datasets cannot satisfy a failed cell.

## Second deposit

The [one-cut comparison](docs/clipped-order.md) replaces two binary choices with one three-state choice per crossing pair for a single tail threshold. It gives a characterization for more general label weights and a tight bound for a single pair. On historical waveforms its selected scalar passed all 15 point comparisons with the original mixture, averaging −2.47% overall and −30.91% for high labels. It did not maintain the stronger simultaneous guarantee for all prices on most held-out sequence folds. The effect of replacing the earlier repair on the average scalar scores was very small.

The [station graph variant](docs/protocol-66.md) passed the historical 15-cell test against the free mixture, the equal pool, eqdgr and a boosted residual, with −2.86% overall and −21.15% on high labels relative to mix. It was designed after observing related failures. On the separate within-fold calibration check with pooled fallback it passed 15/15 against mix and 9/15 against all four together. See e.g. [CWA](results/ledger_cwa_connections.csv) and [separate calibration](results/ledger_cwa_connections_held.csv).

The [fresh-run guide](docs/fresh.md) describes the private data inputs and the independent training and calibration runs. [P69](docs/protocol-69.md) tests three different likelihoods using only three networks. The first California split is excluded from confirmation because [origin metadata](results/ceed_split_repair.csv) put parts of 13 of 14 corrected high-label sequences in different folds. Its early numerical results are diagnostic. The corrected weights were still being fitted when the second deposit was prepared.

## Choosing when to report

The [reporting-time analysis](docs/reporting-time.md) asks whether a user could erase the gain by reporting early for some signals and waiting for others. On the strict historical replay, P58 still improved both endpoints on each dataset under every monotone stopping rule in the five specified score families, also with events weighted equally. The narrowest record-weighted high margin is 0.00316 magnitude units in Taiwan. A user with hindsight can reverse the overall gains everywhere. The [new minimax fit](docs/protocol-71.md) itself passed all 15 fixed tests, but the fixed-deadline training control also passed and had a larger average tail gain.

The first two [three-network comparisons](results/three/archive) with P69, on GEOFON and Chile, improved both errors against the historical three-free predictor for all six assignments of seeds. At 1 s the direct three-family pool missed at least one endpoint in both catalogues for every assignment. The three-network corrected rule also missed overall non-increase against that pool in Chile at 1 s by 0.000007. Single-record CPU replay disclosed sensitivity of a learned split to floating-point noise in the estimated tail probability. The [P72 protocol](docs/protocol-72.md) specifies a separate refit. The original comparisons remain in the tables.

## Independent calibration and stronger controls

The [new training and budget comparisons](docs/fresh-results.md) show why it matters which reference is used. On GEOFON with fresh small models, P58 improved both errors at all three deadlines against 15 ordinary mixtures trained with the same budget. Across the five three-network archive tests P69 passed 15/15 against the historical mixture. It passed 11/15 against its own uncorrected pool. Four misses were at 1 s. [Refitting the unstable split](docs/stability.md) reduced some numerical discrepancies. The [cluster evidence calculation](docs/report-evidence.md) is too weak to certify improvement for all reporting rules.

Two further results concern the mathematical problem behind the correction. The [finite comparison study](docs/communication.md) measures the information required to repair a crossed forecast pair. The [class characterization](docs/class-order.md) asks when such a repair can be done inside a restricted set of rules. A [stable grid combiner](docs/grid-fields.md) derived from these ideas passed only 10/15 historical comparisons against the mixture and 1/15 against the equal pool. Retain that failure when assessing the empirical value of the theory.

## Results and reproduction

Every compact result file contains a row named P58 at each deadline. Negative deltas indicate improvement. The original archived inference and a strict test-input replay are separate. The latter recomputes the prefix supplied to fixed networks. It does not undo preprocessing during training.

| Catalogue | Archive | Strict replay | Paired comparisons |
|---|---|---|---|
| GEOFON | [estimates](results/ledger_geofon_compact.csv) | [estimates](results/ledger_geofon_compact_prefix.csv) | [uncertainty](results/paired_profiles_geofon_compact.csv) |
| Chile | [estimates](results/ledger_chile_compact.csv) | [estimates](results/ledger_chile_compact_prefix.csv) | [uncertainty](results/paired_profiles_chile_compact.csv) |
| INSTANCE | [estimates](results/ledger_instance_compact.csv) | [estimates](results/ledger_instance_compact_prefix.csv) | [uncertainty](results/paired_profiles_instance_compact.csv) |
| STEAD | [estimates](results/ledger_stead_compact.csv) | [estimates](results/ledger_stead_compact_prefix.csv) | [uncertainty](results/paired_profiles_stead_compact.csv) |
| CWA | [estimates](results/ledger_cwa_compact.csv) | [estimates](results/ledger_cwa_compact_prefix.csv) | [uncertainty](results/paired_profiles_cwa_compact.csv) |

For the code in this directory use Python 3.10 and the [tested environment](requirements-mac.txt). The following checks do not require the waveforms.

~~~sh
python -m experiments.check_freezes
python -m experiments.optimal_depth
for module in online_scan coverage_curve landmark_cut price_core student_core profile_stops uncross revision_core station_trees gate_layers cut_gates stop_policy field_core continuum miss_budget monotone_core edge_oracle assignment excess_core restart_core
do
    python -m "experiments.$module" || exit 1
done
OMP_NUM_THREADS=1 python -m unittest discover -s tests -q
~~~

The archived weights, raw station records, intermediate probability tensors and machine-local paths are excluded. An evaluation that needs them must use the corresponding data and model releases. The [literature notes](docs/related-work.md) and [experiment index](docs/experiment-index.md) trace the development path. The later California checks are defined in [P03](docs/protocol-03.md), [P39](docs/protocol-39.md), [P51](docs/protocol-51.md), [the split correction](docs/protocol-53.md) and [P59](docs/protocol-59.md). [P67](docs/protocol-67.md) specifies a fresh five-dataset run with separate network training, decision fitting and evaluation folds.
