# Checking the trade-off designs against independent optimization

[One simultaneous decision](coverage-design.md) · [Optimal fixed prices](report-grid.md) · [Two batches](report-batches.md) · [Implementation](../experiments/report_grid.py) · [Checks](../experiments/report_checks.py) · [Focused tests](../tests/test_report_grid.py)

These are mathematical and numerical experiments. They contain no catalogue error measurements. A scalarization oracle with known achieved risks is a stronger assumption than having small validation sets and a fitted neural network.

## Can any risk pairs break the proposed formulas?

For each linear program let the variables be **both coordinates of every returned decision** and of an extra comparator, each between zero and one. At each queried weight require that the corresponding answer costs no more than any other answer or the comparator. At a target weight maximize the amount by which *every* answer costs more than that comparator. This formulation does not use switches, the presumed optimal design or a particular number of active changes of slope. To condition on a local mean z, fix the initial endpoint answers at $(0,1-z),(z,0)$ in local coordinates.

| Check | Cases | Largest discrepancy or excess |
|---|---:|---:|
| [Direct search of pairs and their equal-loss mixture versus the support gap](../results/report_checks/coverage.csv) | 2,048 | $1.39\times10^{-16}$ |
| [Fixed-query adversarial LP versus proposed gap](../results/report_checks/fixed_lp.csv) | 2,048 | $1.78\times10^{-15}$ |
| [Known endpoints, adversarial LP versus conditional formula](../results/report_checks/cell_lp.csv) | 2,048 | $5.56\times10^{-17}$ |
| [Maxima spread on optimal fixed grids](../results/report_checks/grids.csv) | 255 | $1.77\times10^{-16}$ |
| [Integer allocation among three unequal cells versus enumeration](../results/report_checks/allocation.csv) | 128 | $1.39\times10^{-17}$ |
| [Exact and inexact two-batch inequalities](../results/report_checks/batches.csv) | 2,048 pairs | 0 positive excess |

The first comparison includes a quarter each of rounded pairs, points on a quadratic trade-off, collinear pairs and unconstrained draws. The integrals use every intersection of every pair of lines and the endpoints. There was no positive excess over the uniform, proposed mixed measure, alternative mixed measure or finite mesh bounds. The linear programs include tied prices with targets, boundary targets and interior points. They probe pointwise sharpness. They do not solve the outer design optimization over all possible grids. The fixed grid check compares the closed form to the separate conditional cell solver when z is one half and endpoints are required. In the allocation check only the assignment of numbers of calls is enumerated. The price locations inside cells use the same solver.

### Fixed cost for examples of fitting budgets

Numbers are worst simultaneous losses in normalized units. In the first two columns costs can avoid the extremes. Equal spacing then means one center per equal-width bin. In the other two columns both extremes are compulsory. These are bounds across **all** tasks, including adversarial input distributions.

| Fits | Optimal | Equal | Endpoints required | Equal with endpoints |
|---:|---:|---:|---:|---:|
| 2 | .280776 | .333333 | .500000 | .500000 |
| 5 | .077194 | .111111 | .086427 | .101020 |
| 11 | .033021 | .047619 | .034644 | .045549 |
| 16 | .022396 | .032258 | .023136 | .033333 |
| 32 | .011007 | .015873 | .011183 | .016129 |
| 128 | .002718 | .003922 | .002729 | .003937 |

For comparison with 16 exact calls in **two batches**, take six initial cells and nine additional prices. The universal upper bound from the proposed construction is $2/[6(10c-6(c-4))]$ or about .00708, where $c=4/\log 2$. This is an upper bound for this procedure. The sharp two-batch constant is asymptotic.

### What the batch tests cover

The first batch has equally spaced endpoints and intervals. The last batch uses the returned risk vectors. The synthetic systems vary from three to 29 calls per test. There are 512 cases each from a quadratic trade-off, rounded random pairs, sparse random changes of slope and more evenly spread changes. The adversary for the inexact check gives one random feasible action within the specified tolerance of optimality. The implemented inexact rule allocates **all** remaining calls by repeatedly splitting the cell with largest width times slope drop divided by its current number of pieces, redistributing its points evenly. This minimizes that upper bound by the same list argument as the exact procedure. It cannot do worse on that bound than the floor rule in the proof. The largest actual exact loss over these draws was .06550. The largest inexact loss was .11112 or less. These maxima are not estimates of the minimax constants.

**Implementation correction.** The first run stopped when two floating-point prices collapsed into one. Computing the location of a switch from the two endpoint differences fixed the exact tie. An almost exact tie in a later draw gave the same numerical problem. At a conditional bound within eight machine epsilons of zero the code now preserves that upper bound and uses any remaining calls to bisect wide gaps. Regression tests cover both examples. The [change record](../results/audit/corrections.json) preserves the link to the original fingerprints. The entire stream was rerun with the original seed and run length.

## How close is this to earlier work?

* Zitzler and colleagues' [performance indicators](https://sci2s.ugr.es/sites/default/files/files/Teaching/OtherPostGraduateCourses/MasterEstructuras/bibliografia/Zitzler_Assessment.pdf) include the additive epsilon perspective. Hayes and colleagues' [guide](https://arxiv.org/abs/2103.09568) describes convex coverage, expected utility and maximal utility loss. [R2 utilities](https://arxiv.org/abs/2305.11774) and [average regret algorithms](https://cdn.aaai.org/ojs/3975/3975-13-7034-1-10-20190703.pdf) are further reasons to avoid claiming novelty for utility averaging. The proposed distinction is the exact design of an averaging measure controlling **squared** worst loss, with matching lower bounds in regression.
* [Vitale](https://arxiv.org/abs/math/0301113) studies integral distances between support functions and the Hausdorff metric. Our particular problem has nested upward sets, unit coordinate bounds, positive directions normalized in the one-norm, and an optimized probability distribution including atoms. The exponent alone is weak evidence of novelty.
* [Rote](https://page.mi.fu-berlin.de/rote/Papers/pdf/The%2Bconvergence%2Brate%2Bof%2Bthe%2BSandwich%2Balgorithm%2Bfor%2Bapproximating%2Bconvex%2Bfunctions.pdf) already proves the quadratic rate for several sequential sandwich rules. A remark on page 19 asks for the best worst-case strategy from a given starting approximation, including the symmetric two-evaluation case. We distinguish a **single remaining simultaneous batch** from sequential choices. [Daskalakis, Diakonikolas and Yannakakis](https://people.csail.mit.edu/costis/chord.pdf) study the performance of the Chord algorithm relative to an instance's optimal approximation. [Kamenev](https://arxiv.org/abs/1810.12098) distinguishes fixed support directions from a more powerful projection oracle. [Adaptive sampling for convex regression](https://arxiv.org/abs/1808.04523) treats function estimation under a different observation model.
* [Roijers and colleagues](https://www.fransoliehoek.net/docs/Roijers14ICAPS.pdf) and [Botros and colleagues](https://ece.uwaterloo.ca/~sl2smith/papers/2024TRO-Regret_Base_Sampling.pdf) already choose new scalarization weights using regret bounds. The recent [Kalavadia et al. preprint](https://arxiv.org/abs/2612.25613) also considers sampling, with weighted maximum scalarization. A claim about choosing weights adaptively would be too broad. The narrow candidate contributions here are the **finite minimax designs** and the **sharp deterministic two-batch constant** for the specified linear optimization oracle.

I searched papers and web indexes for terms involving weighted-sum scalarization, utility metrics, approximation of convex functions and convex bodies, sandwich and chord methods, linear support, parallel queries, minimax error, sequential recovery and regret-based sampling. This was a targeted search including accessible full texts, abstracts and references. It cannot establish priority.

## Reproduction

From the study directory in the pinned environment run

~~~sh
OMP_NUM_THREADS=1 python -m experiments.report_checks --trials 2048
python -m unittest discover -s tests -p 'test_report_grid.py'
~~~

The first command writes the six linked CSV files. The seed and draw order are set in the program. A different number of trials changes subsequent draws.
