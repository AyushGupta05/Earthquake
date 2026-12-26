# Checking the constrained decision with exact fractions

[Law and regret](constrained-regret.md) · [Gain formula](constrained-baseline.md) · [Solver](../experiments/constrained_exact.py) · [Independent checks](../experiments/constrained_exact_check.py) · [Results](../results/constrained/exact.csv)

This is a second way to compute the existing population procedure for the distance supplement. It runs on a finite, bounded distribution with supplied rational masses. No model is fitted and no experimental predictions are changed. The distinction between a decision and a certificate matters even when the numerical optimizer works perfectly.

## Inputs and limits

Use the deployment probabilities of finitely many covariate values, sorted response values in $[-1,1]$, and one vector of conditional forecast probabilities per covariate. Define high as at least zero. Supply the baseline, a valid bound $z$ on the deployment excess conditional score for CRPS with the weighted distance supplement, and an optional upper bound $u$ on high prevalence. Use $u=1$ when only the sign is needed.

The code accepts exact fractions, integers or rational strings. Each probability vector must sum to exactly one. The calculation cannot establish the assumptions from data. In particular the value of $z$ in the example below is a premise and would require separate justification for a real system.

## Computing the forecast optimum

For an input $x$, let $A_x(v)=E_{Q_x}|Y-v|$ and $H_x^*(v)=E_{Q_x}[\mathbf 1_{Y\ge0}|Y-v|]$. Write $m_x=E_{Q_x}|Y|$. Put $\tau=z^{1/4}$. Restrict the action to distance at most $2\tau$ from zero wherever $m_x\le\tau$, and keep it within $[-1,1]$ everywhere. The forecast MAE cap is $A_Q(b)-2\sqrt{2z}$.

1. Start at the **rightmost ordinary median** inside each interval, clipping the median to the interval when necessary. This minimizes ordinary loss. Return the baseline if this minimum exceeds the cap.
2. Consider the intervals between successive outcome values to the right of each starting point, clipped to the allowed range. Let $F$ be the cumulative forecast probability at the left end, $S$ the cumulative probability of high outcomes through that end, and $q=Q_x(Y\ge0)$. Moving right costs $2F-1$ per unit in ordinary loss and saves $q-2S$ in the high contribution. Retain only positive savings. The ordinary cost is positive beyond the rightmost median.
3. Sort the segments in descending order of savings per ordinary cost. Spend the available ordinary loss in that order, weighting costs by deployment probability. Break ties by input index and then segment position. At most one segment needs a fractional move.
4. Return the solution, including a nonnegative price for ordinary loss. Compute the lower bound on the improvement using the [one-sided jump calculation](constrained-baseline.md). Issue the solution if the bound is positive. Otherwise issue the baseline and return zero. For the separate decision-only problem retain the proposed solution whenever feasible.

**Why this works.** The conditional law given a high target is stochastically larger than the ordinary law. Moving up to the rightmost ordinary median from any smaller action cannot increase either loss. To the right the marginal costs are positive and nondecreasing, while savings are nonincreasing. Hence the sorted order respects the order along each input's path. Exchanging spend from a lower ratio to an available higher one proves optimality. The continuous action along the partial segment realizes its cost exactly. When $q=0$ the high contribution is constant. All arithmetic counts here treat each rational operation as one operation. For $K$ total response entries the sort costs $O(K\log K)$ and storage is $O(K)$. Integer bit lengths matter in practice.

**Independent optimality test.** Use the first unfilled ratio as the price $\lambda$ when the budget binds, or zero if every useful segment was taken. Check that the proposed action minimizes the sum of the high contribution and $\lambda$ times the ordinary loss at every positive-probability input. This is the weighted-median condition with weights $\lambda+\mathbf 1_{Y\ge0}$, with one-sided inequalities at the endpoints. Verify feasibility and complementary slackness. These checks establish optimality without rerunning the sort.

Square roots of rational squares are exact. Other roots are rounded upward to a dyadic fraction with relative error at most $2^{-80}$, using integer square roots. The implemented cap is conservative. Both roots used for the restriction and the two penalty terms round upward. The action may differ at an interval boundary. The feasibility and improvement statements hold for the actual action, and the optimizer is exact for the resulting rational problem.

## Example

Use three input probabilities $1/32,1/64,61/64$ and a baseline of zero. The table below encodes a forecast of one at the first input, $-1/200000000$ at the second, and minus one at the third. One possible truth agrees with the forecast. Another moves the middle outcome to zero. Both obey the supplied score and prevalence bounds.

~~~python
from experiments.constrained_exact import Table, certify

q = Table(["1/32", "1/64", "61/64"], [-1, "-1/200000000", 0, 1],
          [[0, 0, 0, 1], [0, 1, 0, 0], [1, 0, 0, 0]])
result = certify(q, [0, 0, 0], z="1/100000000", upper="3/64")
print(result.issued)
print(float(result.lower))
~~~

The issued actions are $1,-1/200000000,-1$. The guaranteed improvement in conditional high MAE is approximately **0.64245** under the premises. An empirical training score on recorded earthquakes supplies no such guarantee.

## Exact ties can change a certificate

The check repeats the 135 existing examples. It interprets each binary64 mass as a rational and adds the small missing normalization residual to the largest entry in each distribution. It allows $10^{-14}$ outward rounding on the prevalence limits, then checks the actual prevalences and score bounds as fractions. Both true laws in every pair meet the ordinary cap relative to the baseline for the issued decision and the stated conditional improvement. The maximum absolute difference in optimized unnormalized forecast high risk between the two implementations is below $2.3\times10^{-11}$.

The generic linear program returns a positive lower bound in **27 of 30** uncertain-prevalence examples. The median-based ordering returns **21 of 30**. In all six disagreements the rational check verifies that *both proposed actions are exact optimizers* under the same conservative cap and the sign difference persists when both certificates use the same rational computation. The initial solver's choice on a flat objective is consequential. Neither count estimates how frequently a learned predictor will help.

For example, increase the preceding budget to $10^{-4}$ and replace the middle outcome by $-1/20000$. The two optima are $(1,-1/20000,0)$ and $(1,-1/20000,-1)$. The forecast places no high outcomes at the last input. Its action therefore has no effect on forecast high loss. Yet the second action changes its distance to the cutoff at that input by one. This raises the one-sided uncertainty penalty enough to force a fallback. The first has a positive certificate. No selection between the implementations enters the study.

~~~sh
python -m experiments.constrained_exact_check
python -m unittest discover -s tests -p 'test_constrained_exact.py' -q
~~~

The CSV column `guaranteed_exact` is authoritative. For the display column `guaranteed`, the writer checks both the decimal text and its binary64 interpretation against the exact fraction. The other decimal columns are diagnostics.

The [tests](../tests/test_constrained_exact.py) include 72 deterministic small comparisons with an independent linear program, an ordinary cost slope below $10^{-89}$, zero-frequency rows, empty high support, interval endpoints, ties and rejection of invalid inputs.
