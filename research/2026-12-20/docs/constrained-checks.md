# Can a forecast tell us when rare errors can safely be reduced?

[Population problem](constrained-regret.md) · [Near-cutoff mass](constrained-margin.md) · [Certifying gains](constrained-gain.md) · [Experimental protocol](decision-protocol.md)

An earthquake with recorded magnitude just above the evaluation threshold is high. A nearly identical magnitude just below it is not. A distributional forecast can confuse the two for very little cost in an integrated score. The issue becomes consequential when the two records would justify different reporting decisions, or when the user asks whether a particular baseline can be improved.

Consider two possible populations that give a forecaster the same information. If a change would improve one but violate the overall MAE constraint in the other, that forecaster cannot promise the change is acceptable. The [working paper](../artifacts/decision.pdf) bounds how much high-target accuracy a decision maker can lose and how much real improvement must go uncertified. Both study issued point predictions under an **exact population MAE constraint**.

## Main distinctions

* A baseline that leaves no room to improve overall MAE can force a large loss of high-target accuracy, even when conditional distributions are extremely close. This is an obstruction to uniform performance. Some particular instances still admit a gain.
* With room to improve, a distance supplement to the continuous ranked probability score (CRPS) can suffice to choose a near-optimal feasible action. It can still be impossible to estimate whether that action improves on a particular baseline.
* An explicit probability term at the threshold changes both conclusions. With a bound on full relative entropy, the rare-target contribution to the rate has inverse square-root dependence on prevalence. A bound on mean squared threshold-probability error gives inverse prevalence. The source distribution, the target prevalence and the bound on the forecast divergence are assumed known to the procedure.
* If a population has little mass near the threshold, CRPS alone becomes more informative. Under a linear bound on near-threshold mass, the small-error powers for CRPS, CRPS plus distance, CRPS plus cutoff Brier and full relative entropy are $1/3$, $2/5$, $1/2$ and $1/2$ at fixed positive prevalence and ordinary improvement room.

These results are candidates for a theory contribution. Achieving any particular tolerance on one score need not cost the same number of data points as on another. The [independent validation calculation](constrained-validation.md) shows how to bound the unknown score error on a known finite input distribution when independent observations at the same input are possible. The experiments do not establish those assumptions or supply such a bound.

## A condition on the reference

[The observable-baseline analysis](constrained-baseline.md) bounds the improvement of one forecast relative to another using their actual difference in distances from the cutoff. If the reference stays sufficiently close to the threshold wherever the forecast concentrates there, positive gains can become estimable even without a condition on outcome mass. Unknown prevalence has a separate cost. The new note adds 135 paired examples to the 1,320 settings below.

## Independent finite calculations

The [finite-law solver](../experiments/constrained_regret.py) creates an action variable at every conditional outcome knot. A randomized action on adjacent knots interpolates each absolute loss exactly. For arbitrary mixtures, taking the mean action weakly improves every expected absolute loss by convexity. Thus the linear program over knot mixtures recovers the true optimum over the continuous action space. For each pair of truths a first program solves the high optimum in each world separately. A second program imposes both ordinary constraints and minimizes the larger regret. No formula for the optimal action or for the slopes of these particular examples is used by the solver.

The [examples](../experiments/constrained_examples.py) calculate the analytic values separately. The [comparison program](../experiments/constrained_checks.py) checks support, both prevalences, available ordinary gain, the budget on the score divergence, a sevenfold source-to-target density ratio, the claimed lower bounds and feasibility of the tightened forecast decision. It compares integrated squared CDF differences with a pairwise energy expression and compares the two supplementary divergences with direct expected loss differences. The [certification code](../experiments/constrained_certificate.py) uses only the common forecast, baseline, prevalence, error bound and margin parameters when it calculates the action and guaranteed amount.

| Check | Settings | Largest absolute discrepancy |
|---|---:|---:|
| [Regret, prevalence term](../results/constrained/bounds.csv) | 240 | $1.34\times10^{-17}$ |
| [Regret, small ordinary improvement term](../results/constrained/bounds.csv) | 360 | $3.42\times10^{-15}$ |
| [Zero room and the gain counterexample](../results/constrained/limits.csv) | 180 | 0 |
| [Zero versus positive available improvement](../results/constrained/gain.csv) | 480 | $6.57\times10^{-16}$ |
| [Favorable cases](../results/constrained/positive.csv) | 60 | No excessive certificate |

Settings share constructions. They are numerical checks of symbolic statements, with no interpretation as independent replications. The largest error in an individual optimum was $3.56\times10^{-15}$ or less. The tightened rule fell back to the baseline in 72 of the 360 settings with little room to improve. Every computed maximum ordinary excess in the first two sets was at most zero in the stored arithmetic.

For example, at $\pi=1/32$ and $z=10^{-8}$ in the unrestricted distance construction the same forecast is compatible with zero gain or a gain of one full normalized unit. A claim of any positive gain would therefore be invalid in one world. The certificate withheld a positive claim in all 480 such paired settings. A second check used a deliberately easy problem with a perfect supplied forecast, a unit attainable gain, and an error allowance that varies even though the forecast is exact. It certified a positive amount in 45 of 60 cases. Under the linear margin and the same numerical $\pi,z$, the conservative certified amounts were 0.553 for CRPS and the distance supplement, 0.985 for the Brier supplement, and 0.998 for relative entropy. These are illustrations of the bounds on a constructed problem. They do not rank trained methods.

### What the exact solver changed

The [rational solver](constrained-exact.md) independently optimized the same 135 examples in the reference analysis. They contribute once to the **1,455 constructed settings**. With the specified median tie rule it issued positive lower bounds in 21 of 30 prevalence-interval examples, compared with 27 for the linear program. All six discrepancies admit two exactly optimal reports with different penalties at the cutoff. Neither solver overstated the true gain in either world. A separate set of 72 small randomized optimization checks is part of the unit tests. Full precision fractions are retained in [the ledger](../results/constrained/exact.csv).

## Boundaries of the comparison

These theorems use ordinary probability laws on an interval. A tagged numerical grid can contain two separate copies of the same value at the cutoff. CRPS on that geometric grid alone cannot distinguish the copies, including at zero discrepancy. On real-valued laws with an inclusive threshold, zero CRPS discrepancy identifies the distribution. The statements about zero tolerance concern the latter model.

P274 uses a fixed training coefficient and an input-dependent scaling of the distance term. On a bounded problem where the scale stays in a fixed positive interval, this changes constants. Fitting a sample loss, forecasting on a tagged grid, choosing a point from a finite menu and certifying an optimum from known population discrepancy are different operations. No population certificate is assigned to P248 or P274.

The sharp statements concern an information problem, without a convergence theorem for learning the distribution. [Pic et al.](https://arxiv.org/abs/2205.04360) study minimax risk for estimating a distribution under CRPS. [Rothblum and Yona](https://arxiv.org/abs/2203.09852) study downstream decisions with miscalibrated estimates. [Hu et al.](https://proceedings.mlr.press/v202/hu23b.html) study predictors for constrained optimization. [Gaunt and Li](https://arxiv.org/abs/2201.12087) give bounds on Kolmogorov distances using other probability metrics. [Rigollet and Tong](https://www.jmlr.org/papers/v12/rigollet11a.html) quantify the cost of tightened constraints under strict feasibility. [Sousa and Henriques](https://arxiv.org/abs/2612.22554) provide recent empirical and theoretical evidence on the importance of which point decision a consumer reads from a forecast. The specific proposed contribution is a matched set of lower and upper rates for the two different constrained problems, including the effect of marginal mass near the cutoff. Priority remains to be independently established.

## Run the numerical checks

~~~sh
python -m experiments.constrained_checks
python -m experiments.constrained_certificate
python -m experiments.constrained_baseline
python -m experiments.constrained_exact_check
python -m unittest discover -s tests -p 'test_constrained_*.py' -q
~~~

The solver uses feasibility tolerances and the numerical checks allow $2\times10^{-8}$. Floating-point feasibility is not a proof. The earlier mathematical notes contain the analytic argument.
