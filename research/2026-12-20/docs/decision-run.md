# Reproducing the two-method comparison

[Design and pass criteria](decision-protocol.md) · [Time splits](shift-data.md) · [Mathematical question](constrained-regret.md)

The design and method choices are recorded in [commit c1d162c](https://github.com/AyushGupta05/Earthquake/commit/c1d162c632b5bec7d77c07f7634e9e0219b6b5c0) before any of these new prediction runs. The code and test manifest for the new benchmark is `results/freeze-decision.sha256`. Check it from the research directory. Where later changes are necessary, retain the original file and an explanation with the existing audit procedure. This is a development log, not a registered trial.

## Public data

Use a clean Python 3.10 environment. The pinned environment used Apple silicon. Use an empty working cache for a replication. Published prediction manifests are retained as evidence, so for a fresh run first put the original `results/decision` directory aside in **a new working copy** and retain its unchanged `previous.csv` at the original relative path for the earthquake ledger check. The UCI tasks can run with no earthquake cache. Downloading the archives requires an internet connection. The training, selection and scoring commands are headless and use the CPU.

~~~sh
python -m pip install -r requirements-decision.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m experiments.check_freezes
python -m unittest discover -s tests -p 'test_decision_*.py' -q
python -m experiments.decision_data --download
python -m experiments.decision_shift time --seal
python -m experiments.decision_shift shuffle --seal
python -m experiments.decision_evaluate shift
~~~

Each prediction command can also take a subset of task names. Run the sealing command across all four after they finish. It checks existing completed manifests and skips their training. The second seal checks the first. Scoring checks both seals before accessing test targets for errors. A seal binds each archive, the fit and calibration labels, all processed features, the role assignments, the model outputs and their calibration decisions. The loader must parse outcomes for finite values, missing-label exclusion, and the separate randomized fit. Neither model construction function takes evaluation targets as an argument. The seals prevent accidental reuse in this pipeline. They cannot stop a person from examining a public dataset independently.

Forecast manifests contain only aggregate diagnostics and hashes. Individual predictions stay under `.cache/decision/forecasts`. Use the individual array digests for exact reproduction checks. Differences in native libraries, floating point or processor instructions can affect discrete trees and choices. A differing hash deserves inspection even when published aggregate errors match.

## Earthquake data

These comparisons need the private P67 pilot folds and fitted forecast banks, the P248, P260, P266, P268 and P274 stored decisions and the matched waveform adaptation predictions. The [P67 guide](fresh.md) describes the original inputs. The [previous comparison ledger](../results/decision/previous.csv) is fingerprinted. The comparisons can be audited in the aggregate without the large cache. Fresh waveform training is outside these commands.

~~~sh
python -m experiments.decision_earth geofon chile instance stead cwa
python -m experiments.decision_evaluate geofon chile instance stead cwa
~~~

The earthquake reader checks the previous assignments, posterior identities, feature hashes, threshold, fold and deadline. It reconstructs both original point decisions from the same calibrated inputs. It checks the earlier three boosted models and three waveform adaptations against their scored ledger. P248 and its quarter step reuse the stored outputs. P274 and the three score ablations replay calibration with the fixed point and scored menus. The new controlled-risk choices, CatBoost, residual-zero and neural comparisons use disjoint training and calibration roles.

## Reading the files

* The `time`, `shuffle` and `earthquake` folders under `results/decision` are separate studies. Zero seconds denotes a tabular task. Each task has a support table, a score table, and paired contrasts. Earthquakes also have an agreement table for previously available results.
* Each finalist is compared with every other method. All controls are compared with the three principal baselines. The `mix` column denotes the first reference, a waveform mixture on earthquake data or the first forest on UCI. `pool` is the median of the average histogram. `catExpandedMAE` is the fixed ordinary CatBoost model using the fitting and calibration labels. `raw_lds` and `summary_lds` are neural loss controls. The separate `LDS` and `DenseWeight` rows use boosted trees.
* `delta` is method minus reference overall MAE. `delta_high` uses high targets only. Negative differences favor the method. `paired` is the strict per-cell decision. `survives` requires the decision to hold after every single block omission and at least two high blocks. `family_pass` applies the same signs to both one-sided upper bounds. The ordinary two-sided intervals use .025 in each tail. Each simultaneous family concerns one fixed method pair and one study. They are descriptive after model search.
* `cvar05` and `cvar01` average the largest 5% and 1% of individual absolute errors with fractional mass at the boundary. This differs from high-target MAE. `cross_up` and `cross_down` count prediction crossings at the high-target threshold relative to a reference. There is no operational alarm policy in this test.
* The main arithmetic uses paired float64 losses on the stored predictions, preserving any original precision. The other checks use a difference of separately computed means, a compensated sum on near-zero differences, and float32 predictions converted back to double before scoring. The unrounded primary decision always stands.
