# What do simpler point forecasts buy?

[Plan before scoring](https://github.com/AyushGupta05/Earthquake/blob/d5ead3946d0f50f59b6405bc0679ccb0b917122d/research/2026-12-20/docs/protocol-268.md) · [Inputs](../experiments/mean_inputs.py) · [Selection](../experiments/mean_stack.py) · [Evaluation](../experiments/mean_benchmark.py) · [Tables](../results/mean_stack)

**A plain average already passes against the neural references in all 15 comparisons.** Averaging the pooled median and the unweighted tree reduces overall MAE by 6.43% and high-magnitude MAE by 14.33% against the three-network mixture. Against the 15-network pool these are 5.71% and 7.71%. Each percentage averages the 15 separate percentage changes with equal weight. But high error averages 9.07% **higher** against the plain tree. One can pass the original test and miss a simple alternative at every deadline.

## How often both criteria hold

Each count is out of 15, using the same smaller [P67](protocol-67.md) assignments and unrounded losses on the same test rows. Both requires the two neural controls. All five also requires every [boosted tree](tree-reference.md). We require nonincreasing overall MAE and strictly lower high MAE separately against each comparator in the cell.

| Report | Mixture | Pool | Plain | LDS | DenseWeight | Both | All five |
|---|---:|---:|---:|---:|---:|---:|---:|
| Simple average | 15 | 15 | 0 | 0 | 0 | 15 | 0 |
| Squared loss | 15 | 15 | 12 | 0 | 7 | 15 | 0 |
| Absolute loss | 15 | 15 | 7 | 0 | 3 | 15 | 0 |
| Four times below cutoff | 12 | 12 | 4 | 0 | 2 | 12 | 0 |
| Four times high | 14 | 14 | 9 | 11 | 13 | 14 | 8 |
| Sixteen times high | 12 | 12 | 9 | 9 | 12 | 12 | 9 |
| Sixty-four times high | 11 | 11 | 7 | 9 | 9 | 11 | 7 |
| Spend no gain | 15 | 15 | 6 | 0 | 2 | 15 | 0 |
| Spend one quarter | 15 | 15 | 12 | 5 | 9 | 15 | 5 |
| **P268, spend half** | **15** | **15** | **12** | **5** | **9** | **15** | **5** |
| Spend three quarters | 15 | 15 | 12 | 5 | 9 | 15 | 5 |
| Spend all | 15 | 15 | 11 | 6 | 9 | 15 | 5 |

The six fits predict residuals from the simple average. All use the same 50 inputs. Each fit is repeated three times holding out one sequence block of the calibration panel and once using that entire panel for the test forecast. This costs 1,800 fitted regressors. The selection rules trade part of the estimated overall gain against high error using a linear upper bound on the MAEs of a blend. These rules can mix any two of the six fitted reports, the simple average and the five reference reports. Calibration targets never enter the first-stage networks or trees.

**P268** averages −5.96% overall and −35.70% high against the mixture and −5.25% and −31.64% against the pool. It passes against P248 in eight cells, P153 in four, and P264_direct in five. Against both neural controls, deleting any one sequence or weighting events equally preserves all 15. Against all five controls, the same checks give three and six passes. The separate one-sided sequence jackknife limits leave 12 passes against the mixture, nine against the pool and three common to all five. These are exploratory sensitivity checks on reused test records.

The fixed **sixteen times high** report gives lower high MAE in every one of the 75 comparisons with the five references. It passes both criteria across all three deadlines on Chile, INSTANCE and STEAD. Overall MAE averages 13.29% higher on GEOFON and 24.59% higher on Taiwan than for the plain tree. Selecting it only on the successful datasets after seeing the results would overstate the evidence.

## Why one calibration set can mislead

Consider [GEOFON at 1 second](../results/mean_stack/geofon_decisions.csv). In assignment 4, the calibration fold has 5,848 records from 794 sequences. The test fold has 6,293 from 192. The plain tree overpredicts by .2745 on average on calibration and underpredicts by .0841 on test. P268 allocates 97.43% to the 64-fold high multiplier and the rest to LDS. Its calibration MAE is .4772 versus .5420 for the plain tree. On test this reverses to **.6758 versus .4961**. Even the residual fit for absolute loss goes from .4191 to .6663. Holding out sequences within one fold cannot simulate every shift between folds. This example was selected after scoring.

For the full comparison, follow [P266](tree-reference.md), then run the following.

~~~sh
export OMP_NUM_THREADS=1
python -m experiments.mean_inputs geofon chile instance stead cwa
python -m experiments.mean_benchmark geofon chile instance stead cwa
~~~

To reproduce the selected example after the run, use the saved predictions and the original partitions.

~~~python
from pathlib import Path
import numpy as np
from experiments.mean_benchmark import panels

target, data = panels(Path(".cache"), "geofon")
for k, j, ix, te, w, _, _, _, cal, test in data:
    if (k, j) == (4, 0):
        for ids, points, weight in ((ix, cal, w), (te, test, np.ones(len(te)))):
            err = {m: points[m] - target.y[ids] for m in ("plain", "absolute", "P268")}
            print(len(ids), len(np.unique(target.group[ids])), np.average(err["plain"], weights=weight))
            print({m: np.average(abs(z), weights=weight) for m, z in err.items()})
~~~
