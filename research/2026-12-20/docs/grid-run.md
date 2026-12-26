# Reproducing the leading earthquake result directly

[Plan](protocol-251.md) · [Main result](grid-results.md) · [Runner](../experiments/grid_run.py) · [Fitting and evaluation](../experiments/grid_eval.py) · [Single-station model](../experiments/grid_model.py)

This route needs the same 38 authorized prepared inputs as [the training guide](fresh.md#inputs), the original study implementation and this research checkout. **It does not require running any of the earlier decision experiments.** It can train the waveform models or use the existing P67 network files. The only optional older decision files are for verifying predictions after fitting.

## From the research directory

Use the pinned [Mac environment](../requirements-mac.txt) or a compatible PyTorch build for CUDA. On a new machine, first provide the 38 files at the locations printed by the command below. The public repository contains fingerprints, preparation code and aggregate results. It excludes the large private waveform and model files.

~~~sh
python -m experiments.fresh_files paths
python -m experiments.grid_run --scale full --check-only
python -m experiments.grid_run --scale smoke --tags geofon --host --samples 4
python -m experiments.grid_run --scale full --device cuda --host
~~~

The final command is the planned larger run. **CUDA remains untested.** The preflight checks the original code, restores six historical normalization constants when absent, verifies the input hashes and regenerates the training, calibration and test assignments. It takes one of the five sequence folds for testing and another for calibration. Training uses the remaining eligible sequences. The decision tree is cross-fitted within calibration. The reported scalar is computed at one deadline at one station. No distance, event label or other station is provided at inference.

* To use already fitted networks under .cache/fresh, run the first command below. Change the path to .cache/reproduction/checkpoints for states trained by the new runner or the P67 pipeline. Missing or inconsistent model or posterior files cause an error. A trained tree, table of earlier decisions and single-station export are unnecessary.
* The second command adds an **optional** post-issuance comparison against P248 estimates from the longer research path. The comparisons require a complete match within $10^{-9}$, and are unavailable on a smoke run.
* With `--primary-only`, skip the 12 extra homogeneous controls, keeping the original 15 heterogeneous networks in a scientific fit. Use `--tags geofon` for a single catalogue. For a new device, training budget or input configuration use a fresh work directory. Each training invocation with compatible settings can reuse completed networks.

~~~sh
python -m experiments.grid_run --scale pilot --trained .cache/fresh
python -m experiments.grid_run --scale pilot --trained .cache/fresh --verify-from .cache/grid_projection
~~~

The default work location is .cache/reproduction. Under grid/SCALE/STAGE/TAG-LIST, check that **status.json** is complete for the desired invocation and inspect **comparison.csv**. For example, the [pilot comparison](../results/grid_run/pilot/comparison.csv) retains one row per reference, catalogue and deadline. A subset run cannot pass the full five-catalogue test. The all-five flag refers only to MAE comparisons against the three ordinary mixtures and the heterogeneous pool. See each catalogue's scores.csv for the other comparisons, checks.csv for projection diagnostics and station.csv for differences from individual CPU calls. A smoke run writes no scientific comparison table.

## Results from this Mac

1. I trained the GEOFON CPU smoke test from scratch and repeated the same command. All 30 ensemble files passed the restart checks, no networks retrained, and all 2,560 test records gave a byte-identical [prediction archive digest](../results/grid_run/smoke/status.json). This also matched a run starting from the previous CPU smoke states. The small smoke configuration uses a single seed per family.
2. Rebuilding P248 from the same five sets of smaller networks produced **11,647,791 identical estimates** across 3,882,597 recordings and three deadlines. All 11,647,791 rounded quarter steps also matched. The [full GEOFON run](../results/grid_run/full/geofon/agreement.csv) matched on 93,060 decisions per method. This checks reproducibility on the same platform. The new route shares estimation code and test data.
3. In [all 15 pilot cells](../results/grid_run/pilot/comparison.csv) P248 won both MAEs against the ordinary three-network baseline, the 15-network pool and the 15 ordinary mixtures. It won 12 against the three equivariant distance-supervised networks. The direct comparison against the corrected **ordinary median of the same fitted distribution** was much less favorable. P248 won both in **5 of 15**, reduced high MAE but increased overall MAE in eight, and lost on both in CWA at 1 and 3 seconds. This ordinary median is a different control from the earlier method labelled ordinary in P67.

## Raw signal check

To use one exported fold, load trusted files from the training and grid output directories in a new CPU process. Here the training and evaluation commands used the default work directory. The four forecast arguments below are user-provided inputs. They have the same definition as in [the station example](../experiments/station_example.py).

~~~python
import json
from pathlib import Path
from experiments.grid_model import GridStation

work = Path(".cache/reproduction")
study = Path("../../tailrisk")
tag, scale, fold = "geofon", "pilot", 0
group = "geofon-chile-instance-stead-cwa"
folder = work / "grid" / scale / "matched" / group / tag
status = json.loads((folder / "status.json").read_text())
assert status["complete"]
model = GridStation(study, work / "checkpoints" / scale / tag / f"fold{fold}",
                    folder / f"rule_{fold}.json.gz", tag, scale, fold, status["run"])
# wave has shape (3, 100*seconds) for seconds in (1, 3, 5).
estimates = model.forecast(wave, factors, station, seconds)
~~~

Set the checkpoint path to the supplied training root if using the trained option. The inputs are a prepared prefix at 100 Hz, three unit conversion factors and the unnormalized station vector for that catalogue. The prefix provider crops to the actual deadline before any necessary resampling. The timing still assumes a known P arrival. The API does not detect earthquakes or make alert decisions.

The table uses 16 selected recordings per fold and deadline, 240 calls per row. Elapsed time includes the neural evaluations, the spectral features and the exported decision after loading and warm-up. These are single-process CPU measurements under varying Mac load. They exclude sample collection, telemetry and picking.

| Catalogue | Median ms | 95th percentile ms | Largest absolute P248 difference from batch |
|---|---:|---:|---:|
| [GEOFON pilot](../results/grid_run/pilot/geofon/station.csv) | 12.16 | 16.49 | .000000683 |
| [Chile pilot](../results/grid_run/pilot/chile/station.csv) | 7.62 | 10.54 | 0 |
| [INSTANCE pilot](../results/grid_run/pilot/instance/station.csv) | 6.89 | 8.36 | 0 |
| [STEAD pilot](../results/grid_run/pilot/stead/station.csv) | 7.28 | 8.68 | .01 |
| [CWA pilot](../results/grid_run/pilot/cwa/station.csv) | 9.06 | 10.72 | 0 |
| [GEOFON full](../results/grid_run/full/geofon/station.csv) | 16.25 | 23.68 | .000000386 |

All checks using the same stored probabilities produced exact agreement. Recomputing from waveforms on CPU, 1,199 of the 1,200 pilot calls differed by less than $10^{-5}$. The exception was a five-second STEAD call in fold 0. A change under $4\times10^{-8}$ in estimated tail probability crossed a split threshold near $3.97\times10^{-6}$ in one tree. The unrounded proposal moved by .00315 and the result crossed a .01 rounding boundary. Swapping the tree inputs alone reproduced the change. Swapping only the laws left the final decision unchanged. This is a numerical discontinuity. Recompute paired results on the intended inference platform before drawing conclusions about very small margins.
