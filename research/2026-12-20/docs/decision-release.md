# Reproducing the decision study

[Working paper](../artifacts/decision.pdf) · [Conclusion](decision-report.md) · [Design](decision-protocol.md) · [Earlier run instructions](decision-run.md) · [Scale plan](decision-scale.md)

## Check the published results without training

Use the study branch in [draft PR 1](https://github.com/AyushGupta05/Earthquake/pull/1). Record the commit you use. From the repository root run the following with Python 3.10 or later. The two checks require only the standard library.

~~~sh
cd research/2026-12-20
git rev-parse HEAD
python -m experiments.check_freezes
python -m experiments.decision_public
~~~

The first check compares historical files with their recorded hashes, allowing documented changes that preserve the original evidence. The second verifies the time and shuffle seals and checks the [published scores and paired contrasts](../results/decision) for the small earthquake fits, both public panels and both larger fits. It recomputes the decisions from the tables, including the [joint verdict](../results/decision/tables/joint.csv). Expected totals are **1,920 score rows and 9,281 paired comparisons**. This can detect inconsistent reporting. It cannot establish that the underlying data, fits or splits are correct. The checks using individual observations are separate.

## Set up a CPU reproduction

The remaining commands assume the research directory, a clean Python 3.10 environment and a shell that stops on errors. The recorded run used Python 3.10.20 on Apple silicon. Use a new working copy for any step that generates results. Leave the reference checkout unchanged.

~~~sh
set -e
python -m pip install -r requirements-decision.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m unittest discover -s tests -p 'test_decision_*.py' -q
~~~

The [mathematical checks](constrained-checks.md) run independently of all observational data. The first four commands regenerate small ledgers in `results/constrained`. The tests also exercise the [finite-design validation result](constrained-validation.md) on small enumerated experiments.

~~~sh
python -m experiments.constrained_checks
python -m experiments.constrained_certificate
python -m experiments.constrained_baseline
python -m experiments.constrained_exact_check
python -m unittest discover -s tests -p 'test_constrained_*.py' -q
~~~

Compile the [paper source](../paper/decision.tex) with Tectonic using `(cd paper && tectonic decision.tex)`. A first run can require network access for TeX packages. The typeset PDF is also included.

## Refit the four public tasks

In a **fresh copy** with no previous decision cache, keep the published evidence alongside a clean output directory. The original comparison ledger, scale source identities and pilot replay log are inputs to the freezes. Preserve all three. Run this setup once, including when planning to reproduce the earthquake part.

~~~sh
set -e
test ! -e .cache/decision
test ! -e results/decision-original
mv results/decision results/decision-original
mkdir results/decision
for file in previous.csv scale_sources.json scale_pilot.json
do
    cp "results/decision-original/$file" results/decision/
done
python -m experiments.check_freezes
~~~

Download the four [source archives](shift-data.md) from UCI. Alternatively place the identical ZIPs in `.cache/decision/raw` and omit `--download`. The program checks source digests. Each panel must be sealed in full, in the order shown. Both seals precede scoring. The second panel reuses observations under a different assignment.

~~~sh
python -m experiments.decision_data --download
python -m experiments.decision_shift time --seal
python -m experiments.decision_shift shuffle --seal
python -m experiments.decision_evaluate shift
python -m experiments.decision_verify shift
python -m experiments.decision_tables time shuffle
python -m experiments.decision_diagnostics time shuffle
~~~

Compare the regenerated files with the original set. This check reports differences without substituting original data. Run it before generating private results.

~~~python
from pathlib import Path
root = Path("results/decision")
old = root.with_name("decision-original")
files = [p.relative_to(root) for p in root.rglob("*") if p.is_file()
         and p.name not in {"previous.csv", "scale_sources.json", "scale_pilot.json"}]
changed = [str(p) for p in files if (root/p).read_bytes() != (old/p).read_bytes()]
print(len(files), "files compared. Differences", changed)
assert len(files) == 49 and not changed
~~~

A second CPU fit on the same machine reproduced **all 600 prediction array digests** across 75 outputs, four tasks and two assignments. All 49 files matched byte for byte. This checks repeatability on one platform. It adds no independent data. Different math libraries, processors or package builds can change tree splits. If hashes differ, preserve both versions and inspect the first disagreement in the per-task manifests, the unrounded paired changes and the decision signs. Do not force a match.

## Recompute scores from the earthquake banks

The public checkout does **not** contain individual predictions, seismic archives or fitted networks. These commands require the earlier private [P67 inputs](fresh.md), split metadata, stored feature and head arrays, P248, P260, P266, P268 and P274 outputs and the three matched waveform adaptations. See the [input checks](decision-run.md) and [previous ledger](../results/decision/previous.csv). Use the same new working copy after the public run. Restore the prerequisite banks under `.cache` without copying over any decision outputs.

~~~sh
python -m experiments.decision_earth geofon chile instance stead cwa
python -m experiments.decision_evaluate geofon chile instance stead cwa
python -m experiments.decision_verify geofon chile instance stead cwa
python -m experiments.decision_tables earthquake joint
python -m experiments.decision_diagnostics earthquake
python -m experiments.decision_folds earthquake
~~~

The larger comparison uses two complete sets of 75 primary networks, the original P251 manifests and the pilot forecasts for the same assignments. Run the one-fold GEOFON check before both larger fits. Each scale evaluation also runs the independent calculation and compares pilot outcomes.

~~~sh
python -m experiments.decision_scale geofon --pilot
cmp results/decision-original/scale_pilot.json results/decision/scale_pilot.json
python -m experiments.decision_scale geofon
python -m experiments.decision_scale chile
python -m experiments.decision_scale_eval geofon
python -m experiments.decision_scale_eval chile
python -m experiments.decision_diagnostics scale
python -m experiments.decision_folds scale
python -m experiments.check_freezes
python -m experiments.decision_public
~~~

## Repeat the single-record audit

This separate, lengthy CPU check requires a C++17 compiler, the original waveform archives, the P251 forecast grids and P270 step fits. It preserves the trained networks. First establish the batch result, then create the station bank, then apply the batch fits and refit the corrections on the new bank. The following uses the recorded layout, including the repository's original `tailrisk` directory.

~~~sh
set -e
for tag in geofon chile
do
    if test "$tag" = geofon
    then
        trained=.cache/fresh
        grid=.cache/serve-full/grid/full/matched/geofon
        steps=.cache/step_run/full/geofon
    else
        trained=.cache/reproduction/checkpoints
        grid=.cache/serve-chile/grid/full/primary/chile
        steps=.cache/step-primary/full/chile
    fi
    python -m experiments.clean_replay "$tag" --scale full --trained "$trained" --grid "$grid" --steps "$steps"
    python -m experiments.solo_prefix "$tag" --scale full --study ../../tailrisk --trained "$trained" --grid "$grid"
    python -m experiments.clean_replay "$tag" --scale full --trained "$trained" --grid "$grid" --steps "$steps" --cpu .cache/solo_prefix
done
~~~

The [published chunk lists](../results/solo_prefix/full) concatenate the five `fold0.csv` through `fold4.csv` files in `.cache/solo_prefix/full/<catalogue>` in fold order. Compare the identity, role and output hashes. Elapsed times will vary. The [stability analysis](station-stability.md) includes the code for the zero-signal sensitivity check. To reproduce its smaller batch comparison, use `clean_replay` with `--scale pilot`, `--trained .cache/fresh`, `--grid .cache/serve-check/grid/pilot/matched/geofon-chile-instance-stead-cwa` and `--steps .cache/step_run/pilot/<catalogue>` separately for each catalogue.

None of these commands opens the reserved Chile test partition, fits new waveform networks or requires a paid service.
