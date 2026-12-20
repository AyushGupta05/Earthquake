# One-station experiment

Use the **research** implementation in [station.py](../experiments/station.py). Its prediction call does not read catalogue labels, other recordings, assigned folds, training panels or future samples. You choose a pre-fitted catalogue and fold first. The original code, channel normalization and checkpoint sets must be present and trusted. These are retrospective research models. They have not been validated as an alert service.

### Correct a probability forecast

The JSON files in results bundle each fold’s normalization and decisions. This interface is enough to apply the corrections given five probability vectors at a single deadline. Supply a two-dimensional N by 101 probability array for each of the five keys. They correspond to the same input rows. Use the same binning and the same ensemble as the original experiment.

```python
from experiments.station import Rules

rules = Rules("results/station_geofon.json", "geofon", fold=0)
predictions = rules.correct({
    "mix": mix, "mixgr": mixgr, "eqgr": eqgr,
    "mixdgr": mixdgr, "eqdgr": eqdgr,
}, seconds=1)
```

All values returned are point estimates. The **mix** key is the original reference. The bundle provides P1, P2, P3, P4, P5, the protected P5 variant, the free-model control, P11 and P13. The P11 and P13 tables use a 24-level marginal price grid. P13 returns the reference on fold-deadlines where its training criterion abstains. No P12 state is advanced implicitly. To use that online variant, create one [Stream](../experiments/online.py) for each station, model fold and deadline. Keep separate state for unrelated streams.

### Run the waveform model

Run the command below at the project root with the paths defined in the reproduction instructions. For an actual record, the example harness gets its input and evaluation fold from a locally prepared cache. The same harness accepts any of the five original catalogue names. The saved local fits are geofon_local and ceed_local. For those fits the model weights live inside the experiment cache. Use fresh processes between different distance grids.

```sh
python -m experiments.station_example "$STUDY" "$WEIGHTS" geofon --row 0 --seconds 3
```

For a custom record, initialize a model once. The first path after the rule is the original project’s tailrisk directory. The second is the directory above the catalogue checkpoint folders. The example is for archived models.

```python
from experiments.station import Rules, Station

rules = Rules("results/station_geofon.json", "geofon", fold=0)
model = Station(rules, study, weights, device="cpu")
out = model.forecast(wave, factors, station_features, seconds=1)
```

The interface expects a **prepared prefix**, a three-component waveform in the exact order and units of the corresponding [provider](../experiments/prefix_check.py), three multiplicative physical conversion factors and the unstandardized station metadata in the same order as the saved model. The waveform has shape (3, 100 × seconds), with no additional samples allowed. Truncate native data to the deadline before any resampling. In particular, use the original GEOFON resampling procedure on the truncated window. Italy’s representation divides counts by the original channel standard deviation before applying the factors. Other catalogues have their own instrument units. The model removes only the per-channel mean of that prefix. It cannot infer metadata order, calibration, channel conventions or units from the array shape. The evaluation harness in [station_example.py](../experiments/station_example.py) demonstrates the exact conversions.

### Validation and timing

[station_export.py](../experiments/station_export.py) uses only the training partition to prepare normalization, prevalence and P13 calibration, then compares the exported decisions with stored outputs for every held-out row. See the files named **station_check**. This verifies the decision calculation on identical probability inputs. The command without a row instead takes 12 sampled indices per fold, 60 exemplars per deadline, for a warm single-threaded CPU timing check that includes feature extraction, the 15 networks, histogram generation and the returned stateless decision family. It excludes P picking, native sample retrieval and resampling, array preparation, model loading, communication and latency to acquire the waveform itself.

The files named **station_timing** compare independent one-record CPU calculations against the strict batched Mac run. Small variation is expected from floating-point kernels and histogram rounding. Around thresholds, particularly where the score table changes step, even a small change in a probability can select a different action. The CPU check records these differences. It does not verify exact arithmetic equivalence of arbitrary hardware or promise an operational deadline.
