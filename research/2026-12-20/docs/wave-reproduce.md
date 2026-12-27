# Reproducing the single-station study

[Question and stop rules](wave-protocol.md) · [Five experiments](wave-controls.md) · [Historical context](wave-history.md) · [Numerical checks](wave-inference.md) · [Prior work](wave-priority.md)

There are three different tasks. Anyone with the code can check the synthetic claims. A reader with the published aggregate files can check the arithmetic of the decision. Replaying an actual earthquake forecast additionally requires the original authorized archives, split assignments, checkpoints and private per-record predictions. No independently held-out evaluation is claimed.

## Public calculations

Run these commands in the study directory in an isolated Python 3.10 environment. Use the [decision requirements](../requirements-decision.txt), which include the earlier Mac versions and CatBoost 1.2.8. Exact byte matches are specific to the numerical environment.

~~~sh
cd research/2026-12-20
python -m pip install -r requirements-decision.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -W error -m unittest discover -s tests -p 'test_wave_*.py' -q
python -B -W error -m experiments.wave_theory_checks --verify
python -B -W error -m experiments.wave_match
python -B -W error -m experiments.wave_mean --verify
python -B -W error -m experiments.wave_uniform
python -B -W error -m experiments.wave_order
python -B -W error -m experiments.wave_margins
python -B -W error -m experiments.wave_feasibility
python -B -S -W error -m experiments.wave_blocks --verify
python -B -S -W error -m experiments.wave_gaussian --verify
python -B -S -W error -m experiments.wave_boundary --verify
python -B -S -W error -m experiments.wave_centering --verify
python -B -W error -m experiments.wave_cycle --verify
python -B -m experiments.check_freezes
python -B -m experiments.decision_public
~~~

The first theory check covers the [population and sampling study](wave-theory.md), including two extensions. The second covers [a same-input example](wave-match.md). It refuses to replace differing synthetic results. The [technical report](../artifacts/correspondence.pdf) links the expected-risk, uniform, fixed-goal and smooth-margin arguments and their numerical checks. The feasibility script prints power calculations for the [illustrative planning law](wave-feasibility.md). The last two commands check earlier freeze records and earlier decisions. They do not independently score any new predictions.

The [working paper on hidden links](../artifacts/hidden-links.pdf) gives the three results on uniform blocks and constrained assignments. The four additional checks reproduce the [block calculation](wave-blocks.md), the [Gaussian decision](wave-gaussian.md), the [reveal decision](wave-boundary.md) and the [cyclic simulation](wave-cycle.md). The first also checks an aggregate table of high training label counts. Neither working paper reports an earthquake test result.

The [centering calculation](wave-centering.md) draws on the Gaussian, uniform and expected-loss inequalities. It compares two reduced training observations with their combination in the same 32-event synthetic population. Run all four checks for the numerical premises.

## Reading tables from verified aggregates

After the relevant [aggregate release](wave-public.md), the [table generator](../experiments/wave_tables.py) checks the public evidence and produces a fixed set of comparisons. It needs no private records or ML libraries. It will reject a missing, partial or inconsistent panel. It shows all 15 cases, original baselines, matched features and readouts, high and overall errors, event-weighted and clean checks, threshold errors, bootstrap ranges and sequence omissions. Route A also includes all four pairing comparisons and the matched-record experiment. The choice of tables predates opening the new forecast errors.

~~~sh
python -B -S -m experiments.wave_tables A
~~~

Substitute B if the fallback was run. Use `--check docs/wave-a.md` for a literal comparison against a published A table document and the corresponding `wave-b.md` path for B. Both support the [independent digest arguments](wave-public.md).

## Portable reading copy

The [bundle builder](../experiments/wave_bundle.py) collects an explicit list of public tables, three PDFs, the aggregate checker and the two reading tools. It adds a compact comparison CSV, a short guide and a JSON record with hashes. It never walks the local tree. A full build requires the final reports and verification tables at the selected revision. Use the SHA-256 values recorded independently in the research decision. Check out that exact archive before packaging. Use the current source commit for REVISION, without abbreviating it.

~~~sh
python3 -B -S -m experiments.wave_bundle --pack earthquake-study.zip \
  --revision "$REVISION" --route B \
  --seal-a "$SEAL_A" --aggregate-a "$AGGREGATE_A" \
  --seal-b "$SEAL_B" --aggregate-b "$AGGREGATE_B"
~~~

For an A-only report use A and omit the two B digests. The destination must be new. The archive stores the public study only. From the extracted earthquake-study directory, verify it offline with

~~~sh
python3 -B -S -m experiments.wave_bundle
~~~

Verification rebuilds the summary, checks the listed files against their recorded hashes, verifies the public decisions and checks coverage of prediction replay, [resampling](wave-resample-check.md) and [sequence stress](wave-stress.md). A missing odds floor is required when the corresponding high gain fails. A zero floor indicates every positive odds multiplier is admissible for that comparison. Contents are reproducible in the same environment. Compressed bytes can depend on the compression library. The manifest is an integrity check, so compare the outer archive hash or release digests against an independently recorded value. This copy cannot reconstruct a forecast without its original inputs and fitted state.

## Inputs and roles required for private replay

Use the same historical material described in the [pilot](fresh.md) and [expanded CatBoost comparison](decision-earth-results.md). The original archive inputs, including the station descriptors, physical scales, supplied picks and previous filtering, must match. Keep the reserved Chile evaluation outside the workflow. In particular, no command here requires opening its results.

* The default data root is `.cache`. The catalogue directories contain the prepared waveform providers and prior arrays, including `meta.npz`, `motion.npz`, `spectra.npy`, and the overlap and common-origin screens. The [source checker](../experiments/wave_features.py) uses the previous file inventory. The historical model source lives under the repository's `tailrisk` directory.
* The local fresh pilot files under `.cache/fresh/pilot` and all 75 local archives under `.cache/decision/forecasts/earthquake` must match their public identities and hashes. The historical prediction reader uses the latter fixed path independently of any waveform root override.
* New artifacts, including features, tokens, fitted states and forecast arrays, are private under `.cache/wave-study-26dec`. A model run refuses to adopt an unsigned partial directory. Preserve evidence of an interrupted run before repeating only that job. Signed completed work is reused only after checking its identity. Repeat fits can have different serialized states and runtime metadata. A fresh training run therefore needs its own forecast seal.
* Use a separate working copy with no preexisting output tables for the new run. Keep the frozen inputs, split and training-assignment CSVs and the launcher identity JSON in place. The table writer checks existing contents and refuses different bytes. Do not overwrite or reinterpret a published seal. Use the original signed states and predictions for a literal replay against that seal.

The commands below are written sequentially. In the study distinct catalogue jobs and non-overlapping tasks shared the CPU, with one math thread per job. The full-budget embeddings must exist before the primary job for the same cell. The pilot builds them first. Every training job uses the same fit and test roles at each deadline.

~~~sh
set -eu
tags="chile geofon instance stead cwa"
python -B -m experiments.fresh_files constants --study ../../tailrisk
python -B -m experiments.fresh_files check
python -B -m experiments.wave_features $tags
python -B -m experiments.wave_features $tags --tokens
python -B -m experiments.wave_support
python -B -m experiments.wave_overlap
python -B -m experiments.wave_labels
python -B -m experiments.wave_diagnostics --exposure
for tag in $tags
do
  python -B -m experiments.wave_fit "$tag" --stage pilot --budgets full half quarter records
  python -B -m experiments.wave_fit "$tag" --stage raw
  python -B -m experiments.wave_neural "$tag" --stage paired
  python -B -m experiments.wave_fit "$tag" --stage primary
  for stage in network scarcity primary
  do
    python -B -m experiments.wave_replay run "$stage" "$tag"
  done
done
python -B -m experiments.wave_seal A
shasum -a 256 results/wave/seal_a.csv
~~~

Use a POSIX shell such as `sh` for the command blocks, with the thread limits above. Record the digest and preserve the file before calculating any test errors. A literal replay must use the digest independently recorded for the original result. For a new experiment, the following commands assume `SEAL_A` contains that new experiment's recorded digest.

~~~sh
python -B -m experiments.wave_replay verify A "$SEAL_A"
python -B -m experiments.wave_diagnostics --seal-a "$SEAL_A"
python -B -m experiments.wave_score A --seal-a "$SEAL_A"
python -B -m experiments.wave_decision A
~~~

**Only after a switch decision.** Use the identical P67 rows and prior results for the single fallback. Do not run it in response to a favorable or unfavorable cell alone.

~~~sh
for tag in $tags
do
  python -B -m experiments.wave_neural "$tag" --stage fallback
  python -B -m experiments.wave_replay run fallback "$tag"
done
python -B -m experiments.wave_seal B
shasum -a 256 results/wave/seal_b.csv
~~~

Record the second digest as `SEAL_B` before scoring. Route B authenticates both sets of forecasts. A missing route or missing case cannot count as a win.

~~~sh
python -B -m experiments.wave_replay verify B "$SEAL_B"
python -B -m experiments.wave_score B --seal-a "$SEAL_A" --seal-b "$SEAL_B"
python -B -m experiments.wave_decision B
~~~

## Independent resampling check

After comparing the public files with the recorded digests, a separate [verifier](../experiments/wave_resample_check.py) rebuilds stratified draws and every single-sequence omission from the private row predictions. It checks changes, gains, interval endpoints, joint signs, sequence influence and the cross-budget contrasts. It uses its own grouping and integer arithmetic. This can detect numerical or implementation discrepancies. It uses the same data, models and resampling design. The [limitations of fixed folds](wave-exposure.md) carry through.

With `AGGREGATE_A` and, when applicable, `AGGREGATE_B` set to the recorded aggregate SHA-256 values, run the applicable commands after the corresponding decisions.

~~~sh
python -B -W error -m experiments.wave_resample_check A --seal-a "$SEAL_A" --aggregate-a "$AGGREGATE_A"
python -B -W error -m experiments.wave_resample_check B --seal-a "$SEAL_A" --aggregate-a "$AGGREGATE_A" --seal-b "$SEAL_B" --aggregate-b "$AGGREGATE_B"
~~~

## Audit trail

1. The [original design](https://github.com/AyushGupta05/Earthquake/commit/d768a4071c18992225d1ff682a21cb3104374e30) and [matched control amendment](https://github.com/AyushGupta05/Earthquake/commit/838ee9f7cc009ec43fc4697023ec7c98739dc1c2) preceded new fits. The study uses previously inspected historical data. These timestamps document choices, with no prospective claim.
2. After adding a source-version check on the new feature cache, the 15 fixed-feature and 15 temporal-token arrays were rebuilt with a different batch size. Their 18,822,834,096 bytes matched. The [independent sample checks](../results/wave/inputs.csv) cover 257 recordings sampled uniformly without replacement per case. Each deadline was reconstructed independently and checked against the existing spectral and motion inputs. All 75 original fold identities were checked.
3. The initial pilot jobs and the GEOFON raw job began before a historical row-and-weight guard was added to the launcher. [Two exact launcher versions](../results/wave/launchers.json) are recognized in those lanes only. The early version was accepted after checking every archived identity and confirming reuse at GEOFON fold 0, 1 s. The models, rows, weights and forecasts were unchanged. The two historical seed-4201 X controls were refitted once in each catalogue and old forecasts elsewhere were reused only after identity checks.
4. A test of the neural loss found that scaling by a variable packet size would let rows receive different gradient weights. One initial GEOFON fit was stopped and excluded. All admitted temporal fits use the corrected normalization by the fixed target size. The controls share the number of optimizer updates. Grouping can still change packet contents. The [exposure audit](wave-exposure.md) measures a separate effect of the exchange on auxiliary weights.
5. The [forecast seal, evaluator and decisions](https://github.com/AyushGupta05/Earthquake/commit/ef1cd7beecf5cb07d60c11febf1760c910bc4379) preceded opening new errors. The seal checks the enrolled models and outputs, source and row identities, label and grouping files, feature hashes, inner assignments, update counts and archived predictions. It hashes metadata that includes the saved state and forecast digests. The integrity check relies on an independently preserved digest.
6. [Cold replay](../experiments/wave_replay.py) reloads each newly fitted state, recreates the held features in their original roles, verifies the recorded tree settings and compares every newly fitted forecast bytewise. Historical forecasts reused without refitting are counted separately. [Independent arithmetic](../experiments/wave_verify.py) starts again from the stored row predictions. Reproducing a trained model's answers does not prove that the model is appropriate or free of all sources of information leakage.

The [pair overlap](wave-overlap.md), [additional diagnostics](wave-diagnostic-plan.md) and [same-input example](wave-match-plan.md) were added after inspecting support or working through earlier theory. They affect interpretation only. The original development screen, the separate pairing and scarcity checks, and the fallback remain fixed.
