# Can one station learn from its peers?

27 December 2026 · [Five tests](wave-controls.md) · [Original design](wave-protocol.md) · [Earlier results](wave-history.md) · [Timing exception](wave-completion.md)

**Stop the model search. Do not submit either predictor as a new general method to NeurIPS or ICML.** Using recordings from other stations during training did not show the required benefit. A single-station fallback improved the overall error in every historical comparison and lowered the high-magnitude error in 14 of 15. The version that allowed negative amplitude slopes passed exactly the same cases. This gives a useful benchmark for future work. Neither proposed mechanism earned the claim.

## The decision in numbers

Each case pairs a catalogue with a deadline of 1, 3 or 5 seconds after the supplied P pick. Overall MAE averages all eligible recordings. High MAE averages recordings whose actual magnitude is at least 6 in Northern Chile, 7 in GEOFON or 5 in INSTANCE, STEAD and Taiwan CWA. A pass requires lower high MAE and no increase in overall MAE against **each** of expanded CatBoost MAE, the original neural mixture and the original neural pool. A material pass requires at least 5% lower high MAE against each. The same forecast must meet all requirements. We used unrounded paired errors.

| Frozen criterion | Required | Paired A | Fallback B |
|---|---:|---:|---:|
| Historical passes | 15/15 | 10/15 | 14/15 |
| Material passes | ≥10/15 | 4/15 | 7/15 |
| Wins over all three matched readouts | ≥9/15 | 0/15 | 0/15 |
| Wins over all representation controls | ≥9/15 | 0/15 | 2/15 |
| Catalogues with a representation win | ≥4/5 | 0/5 | 2/5 |

[All A scores and intervals](wave-a.md) · [All B scores and intervals](wave-b.md) · [150 A comparisons with the three references](../results/wave/reference_a.csv) · [105 B comparisons with the three references](../results/wave/reference_b.csv)

Both primary forecasts improved both MAEs in all 15 cases against both original neural references, including a 5% high reduction. The ordinary expanded tree changes the answer. Earlier project methods P248 and P274 each passed only 4/15 against that tree. With hindsight, two ways of mixing the tree with P274 attained only eight or nine protected material passes against the historical references. Those limits apply to those mixtures. The [earlier decision](correction-decision.md) explains the separate 10/15 incompatibility with a proposed bound and the remaining limitations under dependence.

## What was learned in all five experiments?

1. **Ordinary waveform learning.** With the same tree ensemble D, ordinary learning passed 13/15 historical cases and the fixed features F passed 12/15. F adds 104 measurements of timing, motion and polarization to the existing station and waveform descriptors. Both controls exceeded paired A's ten passes.
2. **Real station links.** The paired model fits an event-centered amplitude response, then predicts how far a residual falls outside the interval formed by two other stations. Individual predictions require one prefix only. Against F with D it obtained zero joint wins. High MAE fell in six cases and overall MAE rose in each of those six.
3. **Shuffled groups.** The shuffled control scored the same 10/15 historical passes and four material gains. Real pairings beat both ordinary and shuffled D on the two signs on STEAD at three and five seconds only. Neither reached the separate 2% margin. The margin test requires at least nine cases across four catalogues and six stable after sequence omissions. Some rare groups have no alternative links even when the overall shuffle rate is high. See [support](wave-overlap.md), [label ambiguities](wave-labels.md) and [actual exposure](wave-exposure.md).
4. **Matched models.** The tree encoders use three sequence-disjoint roles within each fitting sample. A neural probe uses a separate, sequence-disjoint fitting panel with its temporal encoder frozen. No paired readout tested, including the neural median and probe, cleared the two-control 2% criterion in a single case. The [control audit](wave-a-review.md) separates representation and readout effects. D averages MAE, RMSE and high-weighted MAE predictions. C replaces the last with a second ordinary MAE prediction.
5. **Rare-event scarcity.** We removed entire rare training sequences in nested full, half and quarter panels at every fitting stage. The record-matched condition redistributed the quarter panel's high and lower recording budgets across available sequences. The prespecified growth pattern held in 0/15 cases. The record contrast cannot support substitution of repeated views for additional independent events. Single nested samples, sparse groups and changes in the retained lower records limit the inference.

Two later diagnostics help interpret A. In a [favorable reweighting](wave-favorable.md), even choosing sequence weights in [1, 1.25] with knowledge of the outcomes could not produce a single protected 2% pairing win under D. On [recordings with the annotated S arrival outside the five-second window](wave-phase.md), adding F to the old inputs still helped in INSTANCE and STEAD at three and five seconds. This selected subset cannot establish a physical explanation or a causal P-only signal.

## The single fallback

The positive-slope encoder learns a conditional response to log amplitude. The signed control allows either sign. The final trees are unrestricted. Historical results for the two variants coincide on pass, material and deletion-stability flags despite different errors. The table gives percentage reductions of B's high MAE relative to expanded CatBoost MAE. Positive values are improvements. Overall MAE decreased throughout.

| Catalogue | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| N. Chile | +0.16% | +7.98% | +16.43% |
| GEOFON | +3.16% | +3.46% | +1.33% |
| INSTANCE | +1.50% | +17.27% | +17.14% |
| STEAD | -3.83% | +11.86% | +12.57% |
| Taiwan | +1.16% | +4.61% | +6.19% |

- All ten passes at three and five seconds survived dropping any single sequence. No one-second gain reached 5%. Only GEOFON and Taiwan at one second survived all omissions.
- On STEAD at one second, high MAE rose from 0.83045 to 0.86229. The resampled 95% gain range was [−6.10%, −1.62%]. Overall MAE fell from 0.29315 to 0.28570. The forecast created 125 misses and corrected 34.
- Positive D beat signed D on both criteria only at GEOFON and INSTANCE at one second. The improvements on high MAE were 0.147% and 0.114%. Both descriptive 95% intervals include zero. Only the former comparison held under every omission. Signed D beat positive D jointly in six cases.
- Positive D had ten joint wins against F with D. Only INSTANCE at three and five seconds exceeded 5%. The new waveform outputs may be useful, but the study cannot attribute the improvement to the slope restriction. Against matched MAE, RMSE and C individually, positive D passed six, three and four times. No case passed all three.
- Nine cases had more misses than the tree and four had more false crossings. Only three held both counts alongside a historical pass. Equal event weighting retained 12/15 historical passes. Requiring all observed sequence multipliers in [1, 1.25] retained 13/15. The [slope and harm audit](wave-b-review.md) explains the distinction.

## What remains plausible?

[Previous work](wave-priority.md) covers training with extra views, source and path separation, single-station prediction of network targets and training on other stations of the same earthquake. These include Wang et al., Münchmeyer et al., SeismAmp, the SymAE family and the SeisLoc-FM posting, whose peer review we could not establish. [E3WS](wave-shape.md) includes related fixed measurements with different inputs. None of their published scores is an aligned baseline here.

The [first technical report](../artifacts/correspondence.pdf) gives an example in which linked training measurements achieve both expected MAE targets with 32 rare events. With the same values and links hidden, no rule meets the targets in both possible populations. This depends on a specified transfer from training to deployment. The [allocation calculation](wave-theory.md) shows why the balance between shared noise that a difference removes and source-like uncertainty sets the value of repeated observations. A [second example](wave-centering.md) explains what centering alone can lose. These claims describe mathematical models.

The [hidden-link paper](../artifacts/hidden-links.pdf) asks how informative a random matching can be when the probability of every specified set of k assignments is capped. The most defensible next step is a separate independent assessment of the [critical-boundary comparison](wave-boundary.md), including reused endpoints and reverse simulation under the small-support condition. Detection thresholds, repeated-measurement allocation and normal transitions have precedents. If the comparison follows from them or the proof fails, retire the theory claim too. Priority remains unresolved.

Do not retune these predictors. A materially different future claim would first need [a feasibility and power check](wave-prospective.md), a locked independent assessment, a simple mean-residual control, a matched same-event contrastive control and evidence in unrelated domains. No independent confirmatory test was conducted. The reserved Chile outcomes remain closed.

## Scope and verification

The 3,882,597 recordings per deadline include 86,861 high recordings. They recur across deadlines. Only eight high sequences occur in historical Northern Chile and eleven in INSTANCE. Comparisons condition on supplied picks, earlier preprocessing and fitted models. The [timing and support checks](wave-exposure.md) document future information in parts of the archival workflow. The [2,000 within-fold sequence resamples](wave-inference.md) and the [weight analysis](wave-stress.md) describe sensitivity on these recordings. There is no operational warning or new-distribution guarantee.

The 12-hour window ended on 27 December at 01:54:17 UTC (07:24:17 IST) with all A experiments complete and 199/200 B jobs recorded. The original reporting deadline was missed. A later continuation completed only the missing signed readout at five seconds in INSTANCE fold 4 at 05:35:19 UTC. Its settings were byte-identical. The B ledger was sealed before B scoring. The model set, splits, budgets, comparisons, advancement rules and stopping point were unchanged. [Detailed timeline](wave-completion.md).

Reloading the saved models reproduced all 572,763,617 newly computed forecast entries byte for byte. The 21,273,724 archived entries reused by A are separate. Independent arithmetic on the same recordings verified 2,145 paired comparisons and 150 scarcity contrasts. Rebuilding the published code in a clean directory passed all 1,779 tests, including the 223 waveform tests. The public synthetic checks also reproduced. The [replay guide](wave-reproduce.md) records the superseded GEOFON fit, packet normalization correction and launcher checks.

| Route | Forecast ledger before scoring | Recomputed forecasts | Checked omissions | Interval checks | Changed signs |
|---|---|---:|---:|---:|---:|
| A | [038ebeaa](https://github.com/AyushGupta05/Earthquake/commit/038ebeaa033cc10144dcc3554c60ab989f72c6c0) | 456,285,707 | 45,053,508 | 5,760 | 0 |
| B | [5e597eb0](https://github.com/AyushGupta05/Earthquake/commit/5e597eb05ded76f0e0de015fadfbc93a8eff93e9) | 116,477,910 | 29,861,046 | 3,420 | 0 |

[Replay A](../results/wave/replay_a.csv) · [Replay B](../results/wave/replay_b.csv) · [Resampling A](../results/wave/resample_a.csv) · [Resampling B](../results/wave/resample_b.csv) · [Aggregate checks](wave-public.md) · [Complete reproduction and bundle commands](wave-reproduce.md)

From the research folder with Python 3.10 or newer, verify the public release against these recorded SHA-256 digests.

~~~sh
SEAL_A=ef1e186a51a950757a97ec739a1cbeebdab744190b580b75f7e2f78921eedfb6
AGGREGATE_A=4c988b3611f436decf42988d5277146af1ebf19d4b869116d84fc7cb9514e5db
SEAL_B=dfd7fda26d60a79c497dd973fb2b4608a1b4e6ba4481493b643f0f8cc376d557
AGGREGATE_B=1ef2d61ed4099e1944f54e557ff8cedec85c0c2cb692215838074619f172a180
python3 -B -S -m experiments.wave_public B \
  --seal-a "$SEAL_A" --aggregate-a "$AGGREGATE_A" \
  --seal-b "$SEAL_B" --aggregate-b "$AGGREGATE_B"
~~~

The aggregate checks use the standard library. The source data, row assignments, model states and per-record predictions remain private. Only aggregate evidence, research code and reports are shared.
