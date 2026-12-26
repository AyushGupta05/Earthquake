# Keeping useful corrections when a single multiplier fails

[Plan](protocol-243.md) · [Solver](../experiments/shortfall_projection.py) · [Forecasting code](../experiments/projection_replay.py) · [Numerical checks](shortfall-checks.md) · [Earlier safeguard](shortfall-results.md)

**The most consistent option was one of the simpler controls.** On the original five catalogues, the recording-weighted rule reduced overall MAE and high-magnitude MAE against the three original mixture networks at every deadline. It reduced the mean of the worst p fraction of absolute errors at every p from 1% to 5% as well. This held on both smaller retraining and historical models and on the supplementary main splits. The averages over the original 15 cells were **−5.53% overall and −36.48% high** on smaller fits, and **−2.73% and −22.54%** on historical fits. It still increased below-M5 MAE on Taiwan at 1 and 3 seconds historically.

Our primary method gave greater historical high-magnitude gains but failed the worst-error comparison in two historical cells. The favorable control is a candidate for a future study. The same earthquakes have informed many method changes.

## Method

For each signal the three-network reference is r, the ordinary calibrated median is m, and the proposed high-magnitude correction is h. The three-quarter histogram update and the choice from 17 relative costs are the same as [P241](shortfall-results.md). All three numbers can be computed from the available prefix. P241 kept a common fraction of a proposal for all records within a fit. On later Japanese earthquakes, this often meant no change at all.

Here a fitted function shrinks different parts of **h minus r** independently. Its columns $B_{ik}$ are signed portions of the proposed move for signal i. Use two directions and three length intervals, with breakpoints at half and twice calibration MAE. Split each part into two shares according to the relative lengths of the moves from r to m and m to h. These are descriptive features that need no test labels. They sum back to the proposal even if the two original moves have opposite signs.

Issue $r_i+\sum_k B_{ik}x_k$ for 12 fitted numbers $0\le x_k\le1$. The update remains between r and h. The primary rule maximizes retained length after separately normalizing the total contribution of each of the two shares. The simpler **P243_record** maximizes weighted retained length directly. Equivalently it minimizes weighted absolute distance to h, apart from a tiny tie preference. It uses the same 12 predictors. In either case, on the held-out calibration predictions the [paired shortfall constraint](paired-shortfall.md) must hold across all mixtures of the three calibration blocks and all tail probabilities from .01 through .05.

### How to optimize a forecast with the constraint

For a violated population mixture with masses $\pi_i$ and tail fraction p, let $a_i$ be the current signed residuals. Allocate weight $0\le v_i\le\pi_i/p$ to the largest absolute residuals until $\sum_i v_i=1$. Use fractional mass at the last tie. Let C be the reference expected shortfall at the **same** mixture and p. Every feasible coefficient vector satisfies
\[
 \sum_{ik}v_i \,\mathrm{sign}(a_i)\, B_{ik} x_k
 \le C-\sum_i v_i\,\mathrm{sign}(a_i)(r_i-y_i).
\]
Indeed, this allocation is available for every decision, and signed linear losses are below absolute losses. The inequality is violated by exactly the amount found by the separator. Add it to a linear relaxation and optimize again. Its objective gives an upper bound on feasible retained length. The zero vector is always feasible. See [the independent full program](../experiments/projection_checks.py) for a different formulation without constraint generation.

In the two 75-fit panels and supplementary tests, no numerical fallback was used. The maximum number of cuts across all rules was 33. Final violations of the respective training constraints were below $10^{-8}$ magnitude. Objective gaps to the last numerical relaxation were below $10^{-14}$. Single-record and batched predictions differed by less than $2\times10^{-14}$. The one-parameter version reproduced the P241 reference-start fractions within $9.36\times 10^{-7}$, inside the bisection resolution. The identity checks for h and m also passed on individual recordings. These bounds concern arithmetic and supplied calibration distributions. Refitting the correction or applying it to another population can still worsen errors.

## Outcomes on the original problem

The tables show percent changes in all-record MAE / high-label MAE versus the three mixtures. All displayed rows use the recording-weighted **control**. High means a true magnitude at or above the indicated cutoff. Both panels use the same evaluation recordings. The historical models may already have trained on calibration data.

| Smaller retraining | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| [GEOFON M7](../results/projected_risk/pilot/geofon_other.csv) | −5.69 / −20.14 | −7.25 / −27.54 | −7.53 / −30.37 |
| [Chile M6](../results/projected_risk/pilot/chile_other.csv) | −1.36 / −32.10 | −4.27 / −71.41 | −6.24 / −75.61 |
| [INSTANCE M5](../results/projected_risk/pilot/instance_other.csv) | −3.36 / −36.74 | −5.95 / −35.55 | −8.10 / −27.56 |
| [STEAD M5](../results/projected_risk/pilot/stead_other.csv) | −6.26 / −46.39 | −7.70 / −55.02 | −9.49 / −59.06 |
| [CWA M5](../results/projected_risk/pilot/cwa_other.csv) | −1.94 / −10.29 | −3.68 / −9.17 | −4.12 / −10.23 |

| Historical models | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| [GEOFON](../results/projected_risk/archive/geofon_other.csv) | −4.68 / −10.94 | −4.85 / −18.92 | −5.33 / −21.75 |
| [Chile](../results/projected_risk/archive/chile_other.csv) | −2.31 / −31.82 | −3.27 / −49.50 | −4.78 / −52.80 |
| [INSTANCE](../results/projected_risk/archive/instance_other.csv) | −1.32 / −12.53 | −2.13 / −22.66 | −2.37 / −16.85 |
| [STEAD](../results/projected_risk/archive/stead_other.csv) | −2.23 / −17.48 | −2.52 / −29.09 | −2.71 / −32.43 |
| [CWA](../results/projected_risk/archive/cwa_other.csv) | −.27 / −6.04 | −.65 / −7.45 | −1.48 / −7.79 |

Pooling errors over all 3,882,597 recordings at each of three deadlines gives **−4.98 / −12.19** on the smaller fits and **−1.69 / −7.77** historically. Taiwan accounts for 82,763 of the 86,861 high records per deadline. The apparently dramatic Chile results have just 103 high recordings from 12 earthquakes in eight sequences. Removing any one sequence and switching to equal weighting by event both preserved all 30 MAE passes. Equal sequence weighting preserved 13/15 on each panel. The simultaneous descriptive limits passed in 10/15 and 13/15. Below-threshold MAE improved on the smaller fits in all 15 cells and historically in 13. On the historical panel CWA increased by about .0025 and .0011 below threshold at 1 and 3 seconds.

Against the **equal 15-network pool** the control passed 15/15 on smaller fits but only 7/15 historically. Against fifteen ordinary networks it passed all 15 smaller tests. Against P153 it won both metrics in 6/15 and 3/15. Threshold behavior remains a weakness. The control added 34,507 false and 27,575 true threshold crossings on the smaller fits, 24,443 and 19,390 historically. Calibration on magnitude MAE cannot substitute for evaluation of an alert policy.

## Did the original hypothesis hold?

Only partly. Every rule in the next table lowered both MAEs versus the three mixtures in 15/15 smaller and 15/15 historical comparisons. The pass columns add the entire residual tail check, with larger counts better. See the [smaller](../results/projected_risk/pilot) and [historical](../results/projected_risk/archive) decisions and reports.

| Rule | Smaller average | Passes | Historical average | Passes |
|---|---:|---:|---:|---:|
| P243, balance the two shares | −5.39 / −36.79 | 15 | −2.58 / −25.88 | 13 |
| Weight by recordings | −5.53 / −36.48 | 15 | −2.73 / −22.54 | 15 |
| One common multiplier | −4.59 / −33.98 | 15 | −2.19 / −19.00 | 15 |
| Up and down only | −4.78 / −34.50 | 15 | −2.35 / −24.30 | 15 |
| Directions and lengths only | −5.31 / −35.85 | 15 | −2.69 / −22.95 | 15 |
| Directions and shares only | −5.35 / −36.85 | 15 | −2.41 / −26.37 | 13 |
| Only separate blocks | −5.40 / −36.83 | 15 | −2.59 / −25.94 | 13 |
| One pooled population | −5.46 / −39.98 | 13 | −2.63 / −28.26 | 10 |
| Blocks halfway toward the pool | −5.48 / −38.62 | 13 | −2.62 / −27.15 | 11 |
| Also protect pooled calibration MAE | −5.34 / −35.94 | 15 | −2.57 / −25.75 | 13 |
| No constraint on h | −5.50 / −42.24 | 13 | −2.65 / −30.48 | 9 |
| Ordinary m alone | −6.08 / −18.91 | 15 | −3.08 / −12.29 | 12 |

P243 retained an average of 90.35% and 84.17% of absolute calibration movements by fit, against 74.76% and 55.34% for one multiplier. The recording-weighted method kept 91.14% and 80.76%. P243 won both metrics over P241 in 7 and 10 tests. Its pooled changes were −4.77 / −13.32 on smaller fits and −1.55 / −8.25 historically. It increased the historical worst residual mean in INSTANCE by .00207 and .00046 magnitude at 3 and 5 seconds. It added 41,368 false and 32,037 true threshold crossings on smaller fits. Only 10/15 smaller and 12/15 historical checks met the simultaneous limits.

Checking the three blocks separately rather than allowing every mixture missed violations above $10^{-7}$ in 6 of 75 smaller and 9 of 75 historical calibration fits. The counts of held-out passes were identical. Pooling and half-pooling both missed such violations in 31 smaller and 57 historical fits. A single check on the pooled distribution gave fewer passes. The necessity of mixtures **on the test sample** remains unestablished.

## Supplementary tests

These tests use the same recipe. The recording-weighted control improved both MAEs and the full residual band in all three deadlines of each row. The primary method also improved both MAEs at each deadline. Its residual band missed on the one-second uncapped USGS comparison by about .0003 magnitude.

| Evaluation | Primary average | Recording-weighted average | Recording-weighted simultaneous passes |
|---|---:|---:|---:|
| [Full GEOFON](../results/projected_risk/full/geofon_other.csv) | −5.45 / −22.78 | −5.67 / −22.03 | 3 |
| [Later Japan](../results/projected_risk/time/knet_other.csv) | −12.76 / −29.56 | −13.03 / −29.75 | 3 |
| [Japan rotation](../results/projected_risk/rotate/knet_other.csv) | −14.41 / −23.51 | −14.70 / −23.85 | 3 |
| [Capped USGS](../results/projected_risk/primary/mlaapde_other.csv) | −2.84 / −5.80 | −3.09 / −3.78 | 1 |
| [Larger test with capped calibration](../results/projected_risk/enlarged/mlaapde_other.csv) | −2.82 / −5.34 | −3.10 / −3.76 | 2 |
| [Uncapped USGS](../results/projected_risk/uncapped/mlaapde_other.csv) | −2.12 / −8.28 | −2.15 / −8.26 | 2 |
| [Corrected California](../results/verified/projected_risk/archive/ceed_local_other.csv) | −3.53 / −35.19 | −3.75 / −34.69 | 3 |

On later Japan the simpler single-multiplier update was zero at all deadlines. P243's high-magnitude gains were 17.89%, 33.87% and 36.91%. Yet using only a pooled population gave larger average reductions there, 23.30% and 32.10%. On capped USGS, zero calibration recordings had high labels. None of the primary USGS capped results cleared simultaneous limits. These overlapping supplementary tests should not be counted as independent replications. [P245](protocol-245.md) investigates the below-threshold tradeoff.

## Reproduce

After [P241](shortfall-results.md#reproduce), use `python -m experiments.projection_replay` with the same arguments for each split, including the corrected California working directory. The P243_record row is in each **other** table. P243 is in each **ledger**. The checks tables report fitting diagnostics. Generic names for coefficients use the order of the columns in the [design function](../experiments/shortfall_projection.py).
