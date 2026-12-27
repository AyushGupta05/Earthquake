# Reproduction and evidence map

26 December 2026 · [Decision](direction-plan.md) · [Unmodified study snapshot](https://github.com/AyushGupta05/Earthquake/commit/e2bd377fd842b9138ce8fa74fca402f148060de5)

All scoring in this investigation used already inspected predictions. No model was retrained, no GPU was used and no additional test labels were opened. The previously frozen methods and scores remain in their original locations. New code lives in the modules listed below and new aggregate results in [results/direction](../results/direction/). Run generating commands in a separate checkout because they write to those same names.

## Start without the original data

Check out the revision containing this guide and [the score-order tests](../tests/test_direction_order.py). The [initial study](https://github.com/AyushGupta05/Earthquake/pull/1) was merged before that follow-up. Python 3.10.20, NumPy 2.2.6, pandas 2.3.3 and SciPy 1.15.3 were used locally. Use an isolated environment. The older release includes additional reproduction dependencies.

~~~sh
cd research/2026-12-20
git rev-parse HEAD
python -m pip install -r requirements-decision.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m experiments.check_freezes
python -m experiments.decision_public
python -W error -m unittest discover -s tests -p 'test_direction_*.py' -q
python -W error -m experiments.direction_floor_validation
python -W error -c 'from experiments.direction_average import validate; validate()'
python -W error -m experiments.direction_signal
python -W error -m experiments.direction_simulation
~~~

The average validation writes into the results directory created by the preceding command. The simulation has 620,000 paired trials on generated worlds. On the original workspace, the public verification reconciled 1,920 scores and 9,281 contrasts, 70 focused tests passed with warnings treated as errors, and the complete local suite passed 1,528 tests. The complete suite uses other project resources. This does not imply every historical module can be rerun from public aggregates. Floating LP residues can depend on package and solver versions. Reconcile signs, case counts, attained values and tolerances before comparing literal CSV bytes.

## Verify the reported decisions from aggregate tables

No private predictions are needed for this check. Run from the study directory. It recomputes the conservative Monte Carlo upper bound and primary decisions from the released rows.

~~~python
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta

root = Path("results/direction")
def read(name):
    return pd.read_csv(root / (name + ".csv"), float_precision="round_trip")

matched = ["bonferroni", "arithmetic_closure", "center_out", "two_branches",
           "split_order", "split_one", "ordered_by_risk"]
sim = read("simulation")
t = sim[sim.method.isin(matched)].copy()
assert len(t) == 201
q = .05 / (2 * len(t))
u, v, n = t.candidate_only, t.control_only, t.reps
t["upper"] = (np.where(u == n, 1, beta.ppf(1-q, u+1, n-u))
              - np.where(v == 0, 0, beta.ppf(q, v, n-v+1)))
print(t.groupby(["world", "nominal_units"]).upper.min().max())  # 0.041123...

transfer = read("transfer")
panel = transfer.query("proposal == 'P274' and rep == 0 and stage == 'earthquake'")
print(panel[(panel.gamma == .05) | panel.gamma.isna()].groupby("method")[
    ["tree", "joint", "five", "deletion", "calls", "fallback", "no_high"]].sum())

signal = read("signal").query("reference == 'joint'")
assert len(signal) == 174 and signal.affine_regime.all()
assert (signal.free - signal.affine).abs().max() < 1e-6
methods = ["aggregate", "direct", "shrink", "affine", "free",
           "perfect_high", "perfect_both", "hindsight"]
for suffix in ["_any", "_five"]:
    flags = signal[[k + suffix for k in methods]].eq("pass")
    print(flags.groupby(signal.stage).sum())
    eq = signal.stage == "earthquake"
    print(flags[eq].groupby(signal.loc[eq, "proposal"]).sum())

order = read("order")
assert len(order) == 232
print(order.groupby(["stage", "bands", "reference", "scope"])[
    ["feasible", "positive", "five"]].sum())
curves = order.query("reference == 'joint' and scope == 'all'")
print(curves.groupby(["stage", "bands", "order"]).size())
~~~

The paired simulation check treats each discordant event as a Bernoulli variable over trials. A one-sided bound for each direction of each matched comparison and a union bound give the stated familywise Monte Carlo coverage. This uncertainty concerns the random generator only. It is separate from risk on future data. The signal table's labels distinguish infeasible, strictly tied, near-boundary and passing cases. Missing numeric optima are not zero-gain actions.

## Recompute the empirical diagnostics with the original inputs

Follow the [previous reproduction guide](decision-release.md) to reconstruct the prediction caches and checksums with the required data permissions, including all four temporal and shuffled tasks, the pilot and the six larger earthquake fits. The new modules check existing seals. They do not download, refit or manufacture missing observations.

~~~sh
python -m experiments.direction_segments
python -m experiments.direction_information
python -m experiments.direction_transfer
python -m experiments.direction_floor_prices
python -m experiments.direction_average
python -m experiments.direction_signal_prices
python -W error -m experiments.direction_order
~~~

| Question and specification | Evidence and units |
|---|---|
| [Both original segments](direction-scope.md) | [58 rows](../results/direction/segments.csv), two forecasts by 29 cells. Each row gives the paired loss geometry, feasible fractions and high error ceiling. |
| [Block support](direction-support-plan.md) | [348 rows](../results/direction/information.csv) for two paths, two endpoints and three positions by cell. The [0.05 step](../results/direction/five_percent_step.csv) has 58 rows, including both reference definitions. |
| [Generated worlds](direction-simulation-plan.md) | [323 rows](../results/direction/simulation.csv), one per applicable method and configuration. [Code](../experiments/direction_simulation.py) stores hit, error and paired discordant counts. |
| [Selection inside reused scores](direction-transfer-plan.md) and [amendment](direction-transfer-addendum.md) | [8,360 rows](../results/direction/transfer.csv) by method, design, path and split. Static controls appear once. Repetitions do not add independent observations. |
| [Uniform benefit](direction-floor-plan.md) | [58 reference prices](../results/direction/floor_prices.csv) and [348 forecast comparisons](../results/direction/floor_credits.csv) in movement fractions and percentages of tree MAE. [Validation](../results/direction/floor_validation.csv) has one row per check. |
| [A single eligibility rule](direction-localization-plan.md) | [696 rows](../results/direction/localization.csv) include global and high-score eligibility. Deduplicate references before counting covered forecast–cell pairs. [Average validation](../results/direction/average_validation.csv) reports each constructed case family. |
| [Value of a second summary](direction-signal-plan.md) | [348 rows](../results/direction/signal.csv) with movement fractions, references, feasibility labels, oracle comparisons and numerical residuals. [Validation](../results/direction/signal_validation.csv) compares competing optimizers. |
| [Ordering of score groups](direction-order-plan.md) | [232 rows](../results/direction/order.csv) with two partitions, two reference comparisons and two action sets per cell. See the [ceiling calculations](direction-order-results.md) and [constructed lower bound](direction-measurements.md). |

The 29 cells comprise 15 pilot earthquake cells, six larger fits on overlapping earthquake data, four chronological tasks and four shuffled reassignments. Report each panel separately. The 174 comparisons are 29 cells times six fixed suggestions, not 174 independent datasets. Each reference adds a second row, so the signal table contains 348.

## Theory and provenance

Read the [floor result](direction-floor.md), [average reduction](direction-average.md) and [extra summary and common policy](direction-signal.md) in order. Separate [inference notes](direction-theory.md) support the [two negative screens](direction-evidence.md). The practical and theoretical interpretations are in the [information audit](direction-floor-results.md) and [prior-art review](direction-prior.md). The [measurement note](direction-measurements.md) gives a separate synthetic construction and exact population query model. The [follow-up](direction-order-results.md) explicitly rejects the simplest score groups as a lead approach.

The plans document the order of this exploratory investigation. They were written locally and released together. They are not independently time-stamped preregistrations. No original prediction arrays, raw waveforms, personal paths, credentials or new model weights are part of this addition. The work made substantive use of AI assistance for literature synthesis, mathematical reasoning, experimental design, code, analysis and drafting. Static automated review, regression tests and independent algorithms are distinct from human peer review.
