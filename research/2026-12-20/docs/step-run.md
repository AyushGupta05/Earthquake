# Running the fitted step at one station

[Plan](protocol-270.md) · [Station](../experiments/step_station.py) · [Runner](../experiments/step_run.py) · [Decision fits](radial-line.md) · [Results](../results/step_run)

[The fitted step](radial-fit.md) has two endpoints, the rounded quarter step $b$ and the high-cost proposal $h$. Once the 15 waveform networks and the P248 decision rule are loaded, reporting $b+\alpha(h-b)$ costs one additional scalar interpolation. The two tested values of $\alpha$ use the conditional bound for uncertain magnitudes (P264_direct) or take the labels literally (nominal). Both still protect the calibration records below the cutoff under changes in sequence weights. An interpolated forecast can lie between catalogue ticks.

## Reproduction

Run [P251](grid-run.md) with the prepared files and the chosen scale. The following example uses existing smaller fits, with outputs in the default directories.

~~~sh
export OMP_NUM_THREADS=1
python -m experiments.grid_run --study ../../tailrisk --scale pilot --trained .cache/fresh
for tag in geofon chile instance stead cwa
do
  python -m experiments.step_run "$tag" --scale pilot --study ../../tailrisk \
    --trained .cache/fresh \
    --grid .cache/reproduction/grid/pilot/matched/geofon-chile-instance-stead-cwa
done
~~~

The second runner reconstructs and checks the shift tree, selected action plan and catalogue precision against the P251 export. It fits the scalars from the calibration folds, writes a file for each fold under .cache/step_run and checks the raw signal path against the batched outputs. The optional argument **--earlier results/radial_line** checks the coefficients and earlier P265 losses after fitting. It is unnecessary for new fits. For a single catalogue with the primary models only, change the group directory to **primary** followed by the catalogue name in place of **matched** followed by the five names.

From Python, load trusted artifacts once. Supply the waveform prefix and station inputs as in [the station example](grid-run.md#raw-signal-check).

~~~python
import json
from pathlib import Path
from experiments.step_station import StepStation

tag, scale, fold = "geofon", "pilot", 0
source = Path(".cache/reproduction/grid") / scale / "matched" / "geofon-chile-instance-stead-cwa" / tag
models = Path(".cache/fresh") / scale / tag / f"fold{fold}"
steps = Path(".cache/step_run") / scale / tag / f"step_{fold}.json"
run = json.loads((source / "status.json").read_text())["run"]
model = StepStation(Path("../../tailrisk"), models, source / f"rule_{fold}.json.gz",
                    steps, tag, scale, fold, run)
estimate = model.forecast(wave, factors, station, seconds)["nominal"]
~~~

## Repeated checks

Across the five smaller catalogue panels and full GEOFON, **180 coefficients** and **72 score comparisons** reproduced exactly. The latter check covers the two MAEs and both differences for two rules against two references at three deadlines in six panels. It uses the same hardware and underlying fits. Each raw signal check used 16 randomly chosen records per fold at each deadline. These are warm CPU timings for one station, including the network pass and both fitted steps. Reading files, loading weights and initial warm-up are excluded.

| Panel | Calls | Median | 95th percentile | Largest absolute difference from batch |
|---|---:|---:|---:|---:|
| Five smaller panels | 1,200 | 11.02 ms | 13.52 ms | .0002171 or less |
| Full GEOFON | 240 | 15.27 ms | 19.82 ms | .00000047 or less |

The largest deviation occurred on INSTANCE. Neural batches and single observations need not follow exactly the same floating-point arithmetic. This sample does not bound all possible differences or measure an operational warning delay.

## What a different reference changes

On the smaller retraining P264_direct passes all 15 paired tests against each of the three-network mixture, the equal pool, and three distance-supervised equivariant networks. It passes 14 against 15 ordinary mixtures. In Chile at one second high MAE falls by 1.132897 but overall MAE rises by .000365 against those 15. It passes four against P248 and 14 against the rounded quarter step.

Against the **corrected ordinary median** of the fitted distribution it reduces high MAE in all 15 cells and raises overall MAE in all 15. The average changes are −27.12% high and +.90% overall. This median is a stronger point of comparison than the original three-network baseline for ordinary error. It is separate from an earlier P67 control also called ordinary. The unfitted high-cost endpoint itself is difficult to beat on the smaller runs. The [historical comparison](radial-line.md) explains why shrinking that endpoint can help when the overall margin is small.
