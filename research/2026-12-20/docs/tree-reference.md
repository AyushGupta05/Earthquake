# Which simple trees still beat the neural corrections?

[Plan](https://github.com/AyushGupta05/Earthquake/blob/50f4463b7ede6ed2efd53d5c895f8d4e5901fbc4/research/2026-12-20/docs/protocol-266.md) · [Training](../experiments/tree_reference.py) · [Pairs](../experiments/tree_comparison.py) · [Tables](../results/tree_reference)

**The neural reference wins do not carry over to all strong controls.** The [one-step rule](radial-fit.md) beats each boosted tree on both metrics in nine of the 15 smaller comparisons, but just six cells beat all three trees at once. They are the three deadlines on INSTANCE and STEAD. The earlier P153 wins one more cell.

## Comparisons on the same observations

Counts require lower MAE on the high-magnitude class and no increase in all-record MAE against the named comparator. Each column has 15 possible wins. The last column requires success against every tree in that cell.

| Method | Plain | LDS | DenseWeight | All three |
|---|---:|---:|---:|---:|
| Three-network mixture | 0 | 0 | 0 | 0 |
| Equal pool of 15 | 0 | 0 | 0 | 0 |
| Rounded quarter step | 4 | 0 | 2 | 0 |
| P248 | 8 | 6 | 8 | 5 |
| P153 | 9 | 9 | 9 | 7 |
| P264_direct | 9 | 9 | 9 | 6 |

The next table shows P264_direct's percentage change against each tree. Each entry is **overall / high**, averaged over 1, 3 and 5 seconds. Negative is favorable. Counts above use the separate deadlines before rounding.

| Catalogue | Plain | LDS | DenseWeight |
|---|---:|---:|---:|
| GEOFON | +10.05 / −2.59 | +3.71 / +15.98 | −5.06 / +14.64 |
| Chile | +1.21 / −35.71 | −3.40 / −22.05 | −9.63 / −31.98 |
| INSTANCE | −7.76 / −42.72 | −14.16 / −27.93 | −16.62 / −38.06 |
| STEAD | −5.38 / −36.45 | −8.91 / −21.76 | −17.42 / −31.05 |
| Taiwan CWA | −0.58 / −4.88 | −7.36 / +10.57 | −12.08 / +19.07 |

Plain trees lead the one-step rule on overall MAE at all three Chilean and GEOFON deadlines. The imbalance-weighted trees lead on high MAE at all three CWA and GEOFON deadlines. For example, in GEOFON at five seconds the gaps to the best tree for each metric are **+11.95% overall and +22.00% high**. These two values use different references. Ensemble diversity and the cost of improving the high subset matter even when a single unweighted model is affordable.

Equal weighting per event still gives nine paired passes per tree for P264_direct. Deleting any one sequence leaves seven passes against plain, nine against LDS and nine against DenseWeight. The approximate sequence jackknife with one-sided .05/30 bounds gives five, four and six respectively. Those bounds address a single prespecified pair of methods and the 30 metrics. They do not correct for trying several methods, selecting a paper result or reusing data. The paired tables also include below-threshold changes and counts of helped and harmed high recordings.

## What we reproduced

An earlier local comparison already supplied [summary values](../results/tree_reference/previous.csv). Here we rebuilt the 225 regressors to recover paired forecasts, including predictions on the calibration folds. The largest discrepancy in the 45 cells of two MAEs each was $2.23\times10^{-16}$ or less. All test predictions use the same [pilot assignments](protocol-67.md), the same disjoint sequences and the original test cohort. The earlier scores were known before this analysis.

Each deadline uses 32 prefix spectral features, 22 motion features and the available station variables including coordinates. Inputs exclude the true distance. Each tree model used only the original neural training subset of at most 32,768 records. The neural corrections additionally use a separate calibration panel of up to 24,000 examples. Thus the data roles and evaluation rows match, but the corrected methods have additional supervision and different compute budgets. No full-size or historical retraining of the trees is implied.

We used histogram gradient boosting with squared loss, 100 iterations, 31 leaves, learning rate .1, seed 219 and no early stopping. LDS adapts [Yang et al., ICML 2021](https://proceedings.mlr.press/v139/yang21m.html) with .1 bins, a Gaussian filter of standard deviation two bins and radius two, and inverse square-root frequency. The [DenseWeight adaptation](https://doi.org/10.1007/s10994-021-06023-5) uses .001 discretization, a Gaussian density with bandwidth $1.06\sigma n^{-1/5}$, and one minus relative density floored at $10^{-6}$. Both training weight vectors have mean one. These are local implementations of weighting ideas with a common regressor. The original papers did not report these earthquake results.

With the P67 pilot, P153, P260 and P264 outputs in place, the first command uses the checked-in summary table. The second checks the predictions against the corresponding neural and tree ledgers before issuing matched differences.

~~~sh
export OMP_NUM_THREADS=1
python -m experiments.tree_reference geofon chile instance stead cwa
python -m experiments.tree_comparison geofon chile instance stead cwa
~~~
