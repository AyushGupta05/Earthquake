# Checking the paired upper-tail calculation

[Problem and proof](paired-shortfall.md) · [Plan](protocol-240.md) · [Pair algorithm](../experiments/paired_shortfall.py) · [Comparison code](../experiments/shortfall_checks.py) · [Tables](../results/paired_shortfall)

The pair algorithm and a dense linear program agreed to within $3.65\times10^{-14}$ on **4,096** [random problems](../results/paired_shortfall/random.csv). We checked two shortcuts that would have given incorrect answers. Checking the supplied populations individually missed the maximum by more than $10^{-7}$ in 622 cases. Checking only the ends of the requested interval while allowing population mixtures missed it in 889 cases.

| Worst fraction p | Problems | Need a mixture | Need an interior p |
|---|---:|---:|---:|
| 1% to 5% | 820 | 208 | 6 |
| 10% to 90% | 819 | 46 | 348 |
| 20% only | 819 | 224 | 0 |
| 2.5% to 100% | 819 | 4 | 394 |
| 25% to 50% | 819 | 140 | 141 |

No problem needed both. This follows from the support theorem. The largest underestimates were 2.9031 and 1.5461 respectively on a loss range of 0 to 5. These counts depend on the random generator. They say nothing about the prevalence of these issues in waveform forecasts.

## Independent optimization

For each vector of reference thresholds b, allocate upper-tail mass directly to candidate loss atoms. There is no search for candidate quantiles, two-population restriction or discretization of the requested scale interval. With atomic probabilities $q_{ik}$, losses $A_{ik}$ and the notation of the proof, maximize
\[
 \sum_j\frac{w_j}{a_j}\left[
  \sum_{ik}v_{jik} A_{ik}-\sum_i\lambda_i g_{Bi}(b_j)
 \right]-\sum_jw_j b_j
\]
over $1/u\le\sum_i\lambda_i\le1/l$, $\lambda_i\ge0$, $0\le v_{jik}\le q_{ik}\lambda_i$ and $\sum_{ik}v_{jik}=a_j$ for every j. This is linear. At each fixed set of weights and tail masses, reference optimum thresholds can be taken at observed values. Enumerating those and keeping the maximum is exact. We exclude a reference threshold if too much probability lies strictly above it in every population, or too little lies at or above it in every population.

The random cases have one to seven populations and two to eight atoms per marginal law. We included discrete ties, identical laws, zero weights, zero losses, equal and unequal atom weights and the limiting mass of one. We also recompute the original two expected shortfalls at the pair algorithm's returned witness.

## More than one tail level

The [48 sharp examples](../results/paired_shortfall/sharp.csv) cover one through eight moving tail probabilities with three base scales. In the first construction a solution using all $d+1$ populations was necessary. In the second, the full d populations and a strictly interior scale were necessary. Excluding any one population when at least two were available lowered the optimum by at least .0000289. Restricting the second construction to endpoint scales lowered it by at least .0000289. The largest difference from the predicted full optimum was $5.33\times10^{-15}$. These checks complement the proof and include the maximization over reference thresholds.

## Fitting a retained correction

[P243](protocol-243.md) uses the returned witness to fit a vector of retained changes. A second [dense optimizer](../experiments/projection_checks.py) writes out the common-threshold criterion for *all* reference values and both endpoints. It introduces a fresh candidate threshold per reference value, and a slack variable per training record and threshold to represent the excess absolute loss. It does not use the witness or cut routines. The two fitting procedures agreed within $1.77\times10^{-11}$ on [2,048 small instances](../results/paired_shortfall/projection.csv). The largest number of cuts was nine. None needed the numerical fallback. These are tests of objective values. Coefficients need not be unique.

~~~sh
python -m experiments.shortfall_checks --trials 4096
python -m experiments.projection_checks --trials 2048
~~~
