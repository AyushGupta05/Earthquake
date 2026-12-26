# Retraining with a separate calibration fold

[Design](protocol-67.md) · [Split algorithm](../experiments/fresh_split.py) · [Training](../experiments/fresh_fit.py) · [Scoring](../experiments/fresh_score.py) · [Single station](../experiments/fresh_station.py) · [Three-network test](protocol-69.md)

The purpose is to see whether a correction survives when the neural model has never trained on its calibration earthquakes. The official historical estimates and this new experiment answer different questions. The three tasks of fitting a neural network, fitting its decision rule and evaluating it use different earthquake sequences here.

## Inputs

Use a checkout containing the original top-level **tailrisk** code and this research directory. Run the commands below from **research/2026-12-20**. Python 3.10 and the [Mac package list](../requirements-mac.txt) describe the local environment. On Linux, select a compatible PyTorch CUDA build for the machine. The training CLI uses POSIX file locks. Build the C++17 routines in the README, including the station tree evaluator.

The public repository contains source, aggregated measurements, split counts and fingerprints. It omits copyrighted or access-controlled waveform archives, per-record predictions, checkpoint files and temporary caches. It cannot reproduce a waveform result solely from a git clone. For a machine that already has the verified prepared inputs in the private .cache folder, one can make an inventory without listing a single training checkpoint.

~~~sh
python -m experiments.fresh_files paths > .cache/files-to-copy.txt
python -m experiments.fresh_files check
~~~

The original prepared set has **38 files, 27,100,285,002 bytes**. The paths in the list are relative to .cache. Copy only those prepared files to the same relative location on a machine authorized to hold them. Keep the transfer private. These are the **inputs** to fresh retraining. Separately allow room for models, posterior arrays and scratch storage. An independently rebuilt copy can differ bitwise due to software, serialization or source revisions. Investigate discrepancies. To identify an explicitly new collection use `python -m experiments.fresh_files record --manifest .cache/new-inputs.json` on all five datasets and retain both manifests.

The upstream study depends on six fixed normalization constants that are absent from the public checkout. The following command verifies the [original file hashes](../results/source_hashes.json) before recreating them in the parent of tailrisk. It refuses to replace any different file.

~~~sh
python -m experiments.fresh_files constants --study ../../tailrisk
python -m experiments.fresh_files check
python -m experiments.fresh_split --dest .cache/replicated-splits
~~~

Compare the ten tables with the [reference counts and split hashes](../results/fresh/). On the Mac I tested that all ten tables reproduce byte for byte in a copy of the publication tree linked to only the 38 prepared inputs. The small CPU test below also reproduced the archived small-test forecast file exactly on the same software stack. That comparison establishes numerical reproducibility on this machine. It supplies no evidence about relative accuracy.

## Single command

Run in a clean private working directory under the research checkout. The default work folder is .cache/reproduction. The runner checks the two original scripts against their archived hashes, supplies the fixed constants only if absent, and verifies the inputs and split assignments against the published manifests. The last command is the planned run for the later compute allocation.

~~~sh
python -m experiments.fresh_pipeline --scale full --check-only
python -m experiments.fresh_pipeline --scale smoke --tags geofon --device cpu --host --samples 4
python -m experiments.fresh_pipeline --scale full --device cuda --host
~~~

The first command verified 38 files and all 25 full-scale assignments on the Mac. Two identical local GEOFON smoke invocations gave the same prediction file digest on 2,560 test records. The second run checked all 30 completed ensembles and trained zero new networks. This tests the restart path and the training and inference interfaces. The CPU timing and numerical comparison are specific to this machine. The CUDA command has not been executed.

The [runner](../experiments/fresh_pipeline.py) executes separate processes for training, matched scoring and station checks, in that order for each catalogue. It uses POSIX file locks. It stops on a failure. The subdirectories of the selected work folder contain checkpoints, reports and runs. On success the status file in runs/SCALE/TAG-LIST has complete set to true and records the prediction digests. Check the status and digests for this invocation before using any saved report, for example after an interrupted run. Inspect comparisons.csv and overview.csv there for a pilot or full run. The [summary](../experiments/fresh_summary.py) checks training counts, roles, single-station counts and the signs of the paired differences. It keeps each comparator separate. A subset run never qualifies for all_five_pass. Even a true value in that column is only a point comparison for that scale and reference. This runner covers P58 and P66 and the matched controls. Use the separate experiments for the other methods.

## Smoke test

~~~sh
set -e
export OMP_NUM_THREADS=1
python -m experiments.fresh_fit ../../tailrisk geofon --scale smoke --device cpu
python -m experiments.fresh_score geofon --scale smoke
python -m experiments.fresh_station ../../tailrisk geofon --scale smoke --samples 4
~~~

This trains 30 small networks across five folds, saves configuration and output hashes, fits the correction and checks single-record inference. Smoke mode deliberately refuses to write a scientific score table.

## Full run for a later GPU

Use a new output directory when changing the device, batch policy or experiment. Do not reuse private caches from the historical study under the new path. The defaults write .cache/fresh for states and results/fresh for reports. A GPU with limited memory can keep input tensors on the host as shown below. This still needs enough system RAM for up to three differently normalized crops per record and all role assignments. Check the smaller catalogue first.

~~~sh
set -e
export OMP_NUM_THREADS=1
for tag in geofon chile instance stead cwa
do
    python -m experiments.fresh_fit ../../tailrisk "$tag" --scale full --device cuda --host
    python -m experiments.fresh_score "$tag" --scale full
    python -m experiments.fresh_station ../../tailrisk "$tag" --scale full --samples 16
done
~~~

For the local pilot use **pilot** in place of full and **mps** on the Mac. Leave off the host option for resident input tensors. The pilot uses at most 32,768 training examples per outer fold. It still scores every outer test row. The full scale uses all eligible neural training rows. A fold contains five families times three seeds plus twelve additional free mixtures, 27 fits in total. A complete scale therefore requires 675 fits. This count excludes inference replays, CPU calibration and auxiliary experiments. Start one process per catalogue. The fold lock is per catalogue and scale. A restart with identical settings checks and reuses compatible completed artifacts. Interrupted individual fits restart at the last complete model.

For a partial run, **--phase primary** trains the five families only and **--phase free** adds the remaining 12 mixture seeds. Run the latter against the same saved configuration. Use **--folds 0 1** to stage specific folds. Scoring requires all five. For a primary-only score pass **--primary-only** to both scoring and station checks. Score tables are under **results/fresh/SCALE/primary** or **results/fresh/SCALE/matched**. In the matched table, free15 averages the exact three reference seeds plus twelve new seeds. The heterogeneous pool and both decisions depend on fifteen primary states as well.

The station export comprises the corresponding fold's station.json, compact.json.gz and primary .pt states. Load FreshStation with the study directory, fold directory, catalogue, scale and fold number. Its forecast method takes a three-channel crop, physical conversion factors, raw station features, the deadline, an acceleration indicator and optionally the known (station, family) key. Obtain examples via experiments.station_example.examples on an authorized cache. The source still requires the catalogue's unit, channel, sensor and P-pick conventions. This is an offline interface.

## Three members under a matched count

After P67 primary fits, reconstruct the three individual seed assignments for each family and apply [P69](protocol-69.md). The script builds single-member histograms temporarily, fits the lightweight decisions and retains the primary combined posterior, component medians, forecast vectors and checks. It uses all nine states only to evaluate separate controls. A deployed P69 uses the first mix, second mixdgr and third eqdgr states. The score report keeps all six allocations.

~~~sh
python -m experiments.triplet_run ../../tailrisk geofon --scale full --device cuda
python -m experiments.triplet_score geofon --scale full
~~~

Apply the same commands to each catalogue. This test can also run with **pilot**. Using **archive** requires the original [checkpoint inventory](../results/archive_manifest.csv), the pricing panels and the corresponding strict replay caches in addition to the 38 files. Supply the original checkpoint directory with **--weights**. GEOFON's archived distance models have 26 distance bins with a top center of 3.0 in log10 km. GEOFON's P67 models have 30 with a top center of 3.4. The loader chooses by experiment. Other catalogues use 3.0 in both.

Inspect the independent fold counts, mean and high-label errors and all control comparisons before drawing conclusions. A sign change in any one of the 15 primary comparisons is a failure of the five-catalogue point claim for that method and scale. Report the failures even when the average is favorable. GPU commands describe a reproduction path. The CUDA execution itself has not been verified on the Mac.
