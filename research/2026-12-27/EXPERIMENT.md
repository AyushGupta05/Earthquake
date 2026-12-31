# Hidden training links • numerical study

**The finite reversal failed the prespecified criterion at every size.** We froze [the design](PROTOCOL.md) in [commit 9b88f08](https://github.com/AyushGupta05/Earthquake/commit/9b88f0858b45758e1ad6c9cec1c04ffe1dfe9d09) and ran all 458,752 independent synthetic trials. Each trial feeds four paired panels. The designs use identical aligned data, a common budget and the full likelihood across all feasible links. These results describe optimal expected risks under known data-generating laws. They establish no improvement on recorded earthquakes.

## Frozen results

The decision requires at least 5% lower tail MAE with overall MAE at most the baseline, under each sign separately. A pass or failure requires a strict sign after accounting for Monte Carlo uncertainty. A boundary inside the interval is unresolved.

| Rows per block | Selective Global | Selective Split | Broad Global | Broad Split |
|---:|---|---|---|---|
| 31 | Unresolved | Unresolved | Pass | Pass |
| 127 | Unresolved | Unresolved | Pass | Pass |
| 509 | Unresolved | Fail | Pass | Pass |
| 2,039 | Unresolved | Unresolved | Pass | Pass |

The fully linked control passed all eight cases. The blank control failed all eight. Blank means the learner sees no downstream observations. Even two completely permuted lists can retain information in their totals. For both hidden designs the point optimum missed the selective target at every tested size. [Decision summary](results/verdict.csv) · [All 32 panels](results/finite.csv) · [Subset and linkage diagnostics](results/alignment.csv).

The normalization matters. Overall excess is divided by Dε. The tail term is the absolute difference between tail MAE and 95% of baseline tail MAE. We minimize the larger of these two quantities over randomized decisions. A negative value gives strict feasibility. The two columns with estimated MAEs describe a common solution of the empirical saddle problem. Only the interval for its optimized value enters the decision. Neither MAE column alone is a confidence bound.

## How to reproduce

Run from this directory with Python 3.10, a POSIX environment and a C++17 compiler. The reference run used Python 3.10.20, NumPy 2.2.6, SciPy 1.15.3 and Apple Clang 21.0.0 on an arm64 Mac CPU. The complete simulation took 171 seconds on that machine, excluding final analysis. Use a fresh directory for each run. All state needed for inference comes from synthetic draws.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -W error -m unittest discover -s src -v
python -W error src/simulate.py work/trials
python -W error src/analyze.py work/trials work/results
```

Floating point implementations may differ at the last digits. The large trial arrays are excluded from the release. To repeat only the decision analysis, reuse the same trial directory with a different output directory. The scripts run headlessly. No network is needed after dependency installation.

## Implementation details

* For each odd m, the Global code has m² equiprobable words. The Split sum factorizes. All posterior calculations sum the full prior support. FFT correlations must round to integers within 10⁻⁶. The native enumerator uses row-wise rescaling and positive double sums, with a guard against underflow. The test suite checks direct likelihoods, independent enumeration, translation and sign symmetry, exact projection ranks, independent numerical integration and a primal linear program.
* The simulation sets the hidden sign to +1. A simultaneous sign change of all task inputs reflects the posterior, preserving its absolute value. Shifting an entire right block by a legal codeword permutes the likelihood sum. This permits zero true shift for posterior magnitudes. The partial alignment diagnostic explicitly restores random shifts from an independent PCG64 stream with entropy [20261227,m,j,1], so deterministic tie choices cannot benefit from a known origin. Both aligned anchor signs are fair, with an independent random sign multiplier of mean sqrt(log(m)/m).
* The top-fraction means are descriptive. The requested fractions come from the limiting tail calculation. At finite size the loss is integrated over both continuous response intervals. For every scalar weight we take a weighted median, then bracket the primal optimum between a dual value and a mixture of two attainable actions. The numerical tolerance is 2×10⁻¹¹ with a 10⁻⁹ reporting buffer. These calculations use floating point.
* A Dvoretzky–Kiefer–Wolfowitz band of radius sqrt(log(2×32/0.05)/(2N)) per sampled posterior CDF gives family-wise coverage of at least 95% under iid sampling. For fixed scalar weight the optimal risk is concave in the posterior sign mean, since it minimizes affine functions. Averaging over the fair deployment sign makes it even, hence decreasing in the absolute posterior mean. Shifting the CDF to its two extremes therefore bounds the optimum, including its maximization over weights. The blank distribution is known exactly. The bands measure simulation uncertainty under the model. They say nothing about misspecification, physical data or the numerical accuracy of a particular library.
* The first test for the weighted error integral produced a NumPy runtime warning in a tiny matrix product on this Mac. Replacing the **test** calculation with the same two-term elementwise sum and checking against numerical quadrature resolved it. Simulation, decisions, operating points, seeds and sample sizes were unchanged.

## Secondary diagnostic specified after the results

The finite results motivate a separate explanation. Reconstruct only the same anchor draws from the exact recorded streams. Compute the full marginal distribution of each shift given the anchors under its own prior. Report its sum of squared probabilities C, mean of sqrt(C)−C, fractions below 0.1, between 0.1 and 0.9 and above 0.9, plus the posterior expected accuracy of an optimal per-block guess. Cross-check against direct enumeration and the original anchor diagnostics. This analysis is descriptive. It adds no prediction methods, tuning, scored tasks, decision rules for the trial outcomes or independent replication. All frozen verdicts stand.
