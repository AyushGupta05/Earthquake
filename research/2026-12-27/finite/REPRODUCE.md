# Learning from Sampled Matchings Without Recovering the Links

The paper asks what can be learned from noisy assignments when the original matching is unavailable. The key distinction is between scoring the supplied edges and using the connections that two assignments reveal. The results rely on a stated probability model. The validation study uses a different rule and tests a different decision.

## Use the learner

Use this rule when an assignment sampler matches uniformly and independently inside hidden groups, the aligned task pairs are identically distributed and independent of the keys, and both sides have **stable positions across draws**. A sampler that never reads the target can still use keys predictive of it. That violates the second assumption. A wrong edge across groups can also join their components. Check the sampling design before pooling. If the service can release true group membership, use that richer observation. Try a strong no-link rule first.

With `PYTHONPATH=src` the following six-row demonstration recovers a score of `2/7` for the first candidate and `−2/7` for its opposite. The service sees no task values. In an actual release do not send the plan, original indices, keys, random seeds or generator state. Random shuffling alone offers no privacy guarantee.

~~~python
import numpy as np
import cycles

# Arrays give right positions for left rows 0,...,5. Rows match across draws.
p = np.arange(6)
q = np.array([1, 2, 0, 3, 5, 4])
x = np.array([[-1], [-1], [-1], [1], [1], [1]])
y = np.array([-1, 1, -1, 1, -1, 1])
candidates = np.column_stack([x[:, 0], -x[:, 0]])

# Direct access. The assumption is equal group sizes, possibly unknown.
z = cycles.equal_weights(p, q, y)
direct = candidates.T @ z

# A provider sees the assignments only. Four marks cover this example.
route = cycles.plan(p, q, symbols=4)

# A renderer with both lists draws a fresh private shuffle.
file = cycles.release_features(route, x, y, np.random.default_rng())

# A learner sees only the file. Give weighted zero-one loss these targets.
rows, target, weight = cycles.training_data(file)
pred = np.column_stack([rows[:, 0], -rows[:, 0]])
loss = (pred != target[:, None]).T @ weight
assert np.allclose(weight.sum() - 2*loss, direct)
assert np.argmin(loss) == np.argmax(direct) == 0
print(direct)
~~~

* Use zero-based permutations mapping left positions to right positions. Use signs −1 and +1. Direct users pass labels in original right order. `equal_weights` returns signed coefficients in original left order. Use their signs for training targets and absolute values for sample weights, ignoring zero weights. This gives the proposed objective for **weighted zero-one minimization**. A different loss or approximate optimizer needs its own argument.
* To train from a restricted file, the client needs the marked pairs and both unused lists. `plan` uses up to `K−2` nontrivial cycles, reserving 0 and 1. With `K=1` the length conveys a rounded count. With `K=m+2` all cycles are covered. `release_features` and `training_data` implement the renderer and analyst. Only binary classifier outputs and labels use signs. A feature matrix may have other values.
* To choose among candidates fixed before seeing the data, give `cycles.release` the matrix of predictions, one column per candidate, in place of `x`. On the resulting file, use `cycles.choose(file, rng)` with separate analyst randomness. It uses integer comparisons and fair ties. `cycles.score(file)` returns floating-point ranking scores. The training API also outputs floating-point weights, computing exact zero numerators before conversion.
* For unequal groups with direct access use `direct_weights(p, q, y)` or `direct_weights(p, q, y, third)`. These implement the two different calibrations in Appendix A.3. They can rank candidates differently from `equal_weights` on the same small file. With three proposals the direct rule uses inverse component sizes. The separate `orbit_plan` and `orbit_vote` pair is the three-proposal **fair-sign** decision for a restricted file. Use a fair tie when its vote is zero.

## Reproduce the comparisons

Run from this directory in a Python 3.10 environment with [requirements.txt](requirements.txt) installed. Tests used Python 3.10.20 on a single Apple silicon CPU thread with NumPy 2.2.6 backed by OpenBLAS 0.3.29. The commands below keep assertions on. A different BLAS, solver or package version can change floating-point decisions and the exact file bytes. On macOS we used the same NumPy version with OpenBLAS after observing spurious floating-point warnings with Accelerate. No GPU, credentials, paid services or private data are used.

### Offline checks

~~~sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
shasum -a 256 -c SHA256SUMS
python -B -W error -m unittest discover -s src -p 'test_cycles.py'
python -B -W error -m unittest discover -s src -p 'test_air_train.py'
for script in verify_cycles verify_validation check_selection
do
    python -B -W error "src/$script.py"
done
python -B -W error src/verify_training.py results
work=$(mktemp -d)
python -B -W error src/exact_cycles.py "$work/synthetic"
python -B -W error src/cycle_study.py "$work/synthetic"
for table in cycles_exact cycles_sign cycles_pool
do
    cmp "results/$table.csv" "$work/synthetic/$table.csv"
done
~~~

Use `sha256sum -c SHA256SUMS` on Linux. The six tiny designs in [GROUPS.md](GROUPS.md) integrate over the permutations and sign arrays with integer counts. The other comparisons use 4,096 sign trials and 1,024 classifier pools per size. The exact table includes an additional centered-score control computed after the raw comparison. Finite checks support the implementations. The general statements rely on the proofs.

### Public records

Save the [nycflights13 CSV](https://vincentarelbundock.github.io/Rdatasets/csv/nycflights13/flights.csv) as `data/flights.csv`. The training study needs only that file. For the separate model-selection study also save the [raw DBLP–ACM archive](https://pages.cs.wisc.edu/~anhai/data1/deepmatcher_data/Structured/DBLP-ACM/dblp_acm_raw_data.zip) as `data/dblp-acm.zip`, without extracting. See [VALIDATION.md](VALIDATION.md) for both SHA-256 digests. The readers reject different files. The processed matching benchmark has a different population.

Continue in the same shell with the `work` directory above. The training reader uses a new label on previously used training months as set out in [TRAINING.md](TRAINING.md). Do not combine those contrasts with the validation study. For the latter, the output directory must be new.

~~~sh
python -B -W error src/air_train.py data "$work/train"
python -B -W error src/verify_training.py results data
for table in training_design training_scores training_primary
do
    cmp "results/$table.csv" "$work/train/$table.csv"
done
python -B -W error src/selection_eval.py data "$work/validation"
for table in selection_links selection_windows selection_scores selection_gains
do
    cmp "results/$table.csv" "$work/validation/$table.csv"
done
~~~

The replay outputs only aggregates. In `training_scores.csv`, `cycles_count` denotes all corrected cycle squares, `marked_count` the 256-symbol rule, `two_count` the corrected average, `unlinked_share` the prevalence threshold, and `fixed_speed` the fixed 1,350-mile cutoff. `hindsight` uses May labels and is only a reference. `gain_vs_*` columns are row minus reference in percentage points. For validation, savings compare future regret on the same episodes. Standard errors cover the simulation on these fixed records. They do not quantify a change of population, year or linkage service.
