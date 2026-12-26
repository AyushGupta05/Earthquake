# Where the two-fraction correction stops helping

26 December 2026 · [Frozen protocol at commit 1da2001](https://github.com/AyushGupta05/Earthquake/blob/1da2001d7cc907d0f991c13367ce9d55784ec1e4/research/2026-12-20/docs/14-hour-research-plan.md) · [Prior work](correction-priority.md) · [Numerical audit plan](correction-verification.md)

**Stop this empirical route.** Letting the correction move different fractions up and down added one material case, Northern Chile at one second. The ceiling rose from 8 to 9 out of 15. The predeclared threshold for spending time on a fitted rule was 10. All three GEOFON and all three Taiwan deadlines still miss. The proposal uses a known two-input Choquet integral.

The distinction matters. **Any improvement** in tail MAE with ordinary MAE protected was mathematically attainable in all 15 cases. That was already true of one fraction. **At least 5%** was the additional screen for investing in the method. The coefficients here were allowed to see the answers for every record and were chosen separately in each case. No new trained model has achieved these numbers. The original B model still passed just 4/15 against the strong tree. This calculation rules out six material wins for one common pair of coefficients per case on these predictions. It says nothing conclusive about richer features, a sequence-specific model, or what cross-fitting would have achieved.

## First question · How good could the correction be?

Use the original single station at 1, 3 and 5 seconds after the P pick. Score true high labels, including equality at the threshold. Ordinary MAE includes high labels with their original recording frequency. The limits are the best of CatBoost, the neural mixture and the neural pool, taken separately for each metric. CatBoost has the lowest high MAE in every case. The pool has the lowest ordinary MAE for INSTANCE, CatBoost for the other twelve cases. Every two-fraction solution uses the entire ordinary allowance.

All MAEs are in magnitude units. Both signed changes are relative to CatBoost. Negative is better. The two percentages compare the lowest attainable tail errors to the best reference tail error. The last column is the **minimum extra ordinary MAE** above the best ordinary reference required to reach 5% on the split path. It quantifies a failure. No relaxation was used for scoring.

| Case | Ordinary MAE at optimum | Δ ordinary | Reference tail MAE | Best split tail MAE | Δ tail | One fraction gain | Two fractions gain | Extra ordinary MAE for 5% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GEOFON 1 s | 0.492148 | 0 | 1.518330 | 1.483167 | -0.035163 | 0.88% | 2.32% | +0.001553 (0.316%) |
| GEOFON 3 s | 0.420018 | 0 | 1.196867 | 1.169184 | -0.027683 | 0.62% | 2.31% | +0.001599 (0.381%) |
| GEOFON 5 s | 0.391006 | 0 | 1.002438 | 0.966380 | -0.036058 | 1.12% | 3.60% | +0.000483 (0.123%) |
| Chile 1 s | 0.237959 | 0 | 1.443128 | 1.274024 | -0.169105 | 4.21% | 11.72% | 0 |
| Chile 3 s | 0.203758 | 0 | 0.965536 | 0.791792 | -0.173744 | 9.38% | 17.99% | 0 |
| Chile 5 s | 0.196506 | 0 | 1.198951 | 0.747150 | -0.451801 | 35.84% | 37.68% | 0 |
| INSTANCE 1 s | 0.375164 | -0.003647 | 1.259863 | 0.811116 | -0.448747 | 32.33% | 35.62% | 0 |
| INSTANCE 3 s | 0.343129 | -0.011661 | 1.159319 | 0.651846 | -0.507473 | 41.38% | 43.77% | 0 |
| INSTANCE 5 s | 0.328398 | -0.005004 | 0.992690 | 0.504293 | -0.488397 | 46.57% | 49.20% | 0 |
| STEAD 1 s | 0.293155 | 0 | 0.830449 | 0.612674 | -0.217775 | 23.36% | 26.22% | 0 |
| STEAD 3 s | 0.268789 | 0 | 0.801798 | 0.415832 | -0.385966 | 47.67% | 48.14% | 0 |
| STEAD 5 s | 0.250644 | 0 | 0.787863 | 0.393301 | -0.394562 | 49.45% | 50.08% | 0 |
| Taiwan 1 s | 0.498233 | 0 | 0.952080 | 0.908801 | -0.043278 | 0.01% | 4.55% | +0.000995 (0.200%) |
| Taiwan 3 s | 0.429824 | 0 | 0.763245 | 0.728254 | -0.034991 | 0.24% | 4.58% | +0.000851 (0.198%) |
| Taiwan 5 s | 0.407450 | 0 | 0.717823 | 0.683988 | -0.033835 | 0.35% | 4.71% | +0.000550 (0.135%) |

The only new material pass is Chile at one second. Its tail gain goes from 4.21% to 11.72%. Taiwan 1 s improves from 0.01% to 4.55%, still below 5%. Even without the cap, the common fraction cannot reach the 5% goal for Chile 1 s or any Taiwan deadline. The split family can reach it everywhere if deterioration is allowed. This identifies an ordinary-error constraint in all six remaining cases.

## Controls actually scored

Each entry gives ordinary MAE / high MAE. B is the original P274. The 0.05 step was examined previously on these same labels. A fraction of a prediction difference has no direct interpretation as a percentage reduction in error.

| Case | CatBoost | Neural mixture | Neural pool | Full B | Fixed 0.05 step |
|---|---:|---:|---:|---:|---:|
| GEOFON 1 s | 0.49215 / 1.51833 | 0.57520 / 1.71743 | 0.57597 / 1.66984 | 0.56435 / 1.35076 | 0.49200 / 1.50950 |
| GEOFON 3 s | 0.42002 / 1.19687 | 0.51077 / 1.52639 | 0.51072 / 1.47651 | 0.47667 / 1.08761 | 0.41998 / 1.19081 |
| GEOFON 5 s | 0.39101 / 1.00244 | 0.48337 / 1.43169 | 0.48015 / 1.36664 | 0.43995 / 0.89553 | 0.39087 / 0.99619 |
| Chile 1 s | 0.23796 / 1.44313 | 0.24881 / 2.26791 | 0.25023 / 2.10319 | 0.24001 / 1.37167 | 0.23746 / 1.43946 |
| Chile 3 s | 0.20376 / 0.96554 | 0.22071 / 2.15054 | 0.21839 / 1.75999 | 0.20717 / 0.88462 | 0.20317 / 0.95696 |
| Chile 5 s | 0.19651 / 1.19895 | 0.21821 / 2.13622 | 0.21518 / 1.69369 | 0.20220 / 0.64543 | 0.19576 / 1.16767 |
| INSTANCE 1 s | 0.37881 / 1.25986 | 0.37724 / 1.77386 | 0.37516 / 1.66051 | 0.37116 / 0.85258 | 0.37705 / 1.23323 |
| INSTANCE 3 s | 0.35479 / 1.15932 | 0.34945 / 1.61430 | 0.34313 / 1.49983 | 0.33960 / 0.67962 | 0.35223 / 1.13156 |
| INSTANCE 5 s | 0.33340 / 0.99269 | 0.33709 / 1.57288 | 0.32840 / 1.45578 | 0.31998 / 0.53044 | 0.33069 / 0.96470 |
| STEAD 1 s | 0.29315 / 0.83045 | 0.32076 / 1.37573 | 0.32154 / 1.25528 | 0.29823 / 0.60928 | 0.29233 / 0.81555 |
| STEAD 3 s | 0.26879 / 0.80180 | 0.28378 / 1.29831 | 0.27920 / 1.13095 | 0.26933 / 0.41785 | 0.26721 / 0.77663 |
| STEAD 5 s | 0.25064 / 0.78786 | 0.26990 / 1.29203 | 0.26332 / 1.10688 | 0.25046 / 0.39827 | 0.24896 / 0.76386 |
| Taiwan 1 s | 0.49823 / 0.95208 | 0.51116 / 1.09437 | 0.51162 / 1.09519 | 0.49666 / 0.96532 | 0.49683 / 0.95199 |
| Taiwan 3 s | 0.42982 / 0.76324 | 0.45242 / 0.87312 | 0.45165 / 0.89117 | 0.43150 / 0.77043 | 0.42852 / 0.76271 |
| Taiwan 5 s | 0.40745 / 0.71782 | 0.43388 / 0.82900 | 0.43412 / 0.84454 | 0.41049 / 0.72520 | 0.40614 / 0.71713 |

* B improves both metrics against each neural reference in all 15 cases. Against CatBoost its ordinary MAE wins five times, its tail MAE wins twelve times and both win together four times. Four also meet the all-reference 5% condition.
* The fixed step improves both against the tree in all 15, against all three references in 12, and meets the 5% condition in zero. Its three ordinary failures are on INSTANCE. It was identified after seeing outcomes.
* **Not run after the failed gate.** Fitting, the fitted common and clipped fractions, affine calibration, the direct menu, the full grid, partition sensitivity of those choices and new temporal transfer. None receives a score, including zero. The best-case diagnostic determined how to spend the remaining time. Cross-fitted rules can differ across groups.

## What happened when one sequence was removed?

Keep the exact, full-data coefficients fixed. Delete a whole sequence and recompute both metrics against each reference on the remaining records. For each endpoint the worst change is the largest difference versus the best remaining reference, across deletions. Different deletions can produce the two maxima. The last columns compare full-panel threshold counts for CatBoost and the exact split optimum. A missed high label means prediction below the cutoff. A false positive means prediction at or above it on a lower label.

| Case | High groups | Ordinary harms / deletions | Worst Δ ordinary | Worst Δ tail | Misses, tree → split | False positives, tree → split |
|---|---:|---:|---:|---:|---:|---:|
| GEOFON 1 s | 46 | 712 / 1,564 | 0.000099 | -0.031691 | 560 → 559 | 2 → 2 |
| GEOFON 3 s | 46 | 623 / 1,564 | 0.000104 | -0.025743 | 542 → 535 | 14 → 14 |
| GEOFON 5 s | 46 | 669 / 1,564 | 0.000100 | -0.032783 | 506 → 501 | 24 → 28 |
| Chile 1 s | 8 | 2,956 / 7,774 | 0.000957 | -0.118360 | 90 → 83 | 10 → 55 |
| Chile 3 s | 8 | 2,734 / 7,774 | 0.001449 | -0.090264 | 72 → 52 | 20 → 68 |
| Chile 5 s | 8 | 3,228 / 7,774 | 0.001267 | -0.399036 | 91 → 52 | 8 → 99 |
| INSTANCE 1 s | 11 | 9,342 / 19,460 | 0.002443 | -0.330369 | 1,581 → 616 | 182 → 7,232 |
| INSTANCE 3 s | 11 | 9,626 / 19,460 | 0.004046 | -0.330117 | 1,562 → 593 | 150 → 8,361 |
| INSTANCE 5 s | 11 | 8,759 / 19,460 | 0.010781 | -0.364766 | 1,453 → 334 | 176 → 8,604 |
| STEAD 1 s | 456 | 74,507 / 145,128 | 0.000130 | -0.212561 | 1,403 → 858 | 149 → 1,510 |
| STEAD 3 s | 456 | 73,516 / 145,128 | 0.000391 | -0.377048 | 1,315 → 389 | 217 → 6,350 |
| STEAD 5 s | 456 | 74,261 / 145,128 | 0.000723 | -0.385226 | 1,349 → 394 | 240 → 6,600 |
| Taiwan 1 s | 103 | 360 / 700 | 0.000826 | -0.039940 | 58,464 → 55,280 | 17,095 → 22,055 |
| Taiwan 3 s | 103 | 403 / 700 | 0.000444 | -0.033521 | 48,672 → 45,854 | 16,658 → 21,044 |
| Taiwan 5 s | 103 | 408 / 700 | 0.000536 | -0.032244 | 46,838 → 43,961 | 16,153 → 20,452 |

**All 15 tail gains survive each deletion in sign. None of the 15 joint optima survives every deletion.** The ordinary inequality fails on 262,104 of 523,878 omissions. These sensitivity checks share observations. No deletion leaves zero high support. The aggregate checks are in [verification.csv](../results/correction/verification.csv).

There is a mechanical reason. For a fixed reference at equality, write each sequence's signed sum of errors as $D_j$. The full sum is zero. Removing sequence $j$ leaves $-D_j$. Every omission can satisfy the ordinary cap only if every $D_j$ is zero. This explains instability at a binding cap without proving that *all* lower-gain policies are unstable.

Misses fall in 15 cases and false positives increase in 13. For INSTANCE at five seconds the correction changes misses from 1,453 to 334 while false positives rise from 176 to 8,604. These are already detected earthquake recordings. They cannot establish alert performance in continuous operation.

## Input and transfer checks

Before the new calculation, the original freeze check verified 1,358 entries, including 88 documented changes. The public audit reconciled 1,920 score rows and 9,281 comparisons. The separate raw replay reconstructed 1,455 old score rows across these 15 cases and four chronological tasks, with no primary sign changes. The [forecast loader](../experiments/decision_verify.py) checks source archives, row identities, forecast files and array hashes. All 38 retained preparation files matched the existing manifest. These checks protect reproducibility. They do not establish independence.

| Catalogue | Records per deadline | True high records | High threshold | High groups / all groups | Primary calibration splits without high labels |
|---|---:|---:|---:|---:|---:|
| GEOFON | 31,020 | 562 | 7 | 46 / 1,564 | 0 / 10 |
| Northern Chile | 505,666 | 103 | 6 | 8 / 7,774 | 5 / 10 |
| INSTANCE | 1,159,249 | 1,757 | 5 | 11 / 19,460 | 3 / 8 |
| STEAD | 996,894 | 1,676 | 5 | 456 / 145,128 | 0 / 10 |
| Taiwan CWA | 1,189,768 | 82,763 | 5 | 103 / 700 | 0 / 10 |

The audit checked 480 earthquake assignments over ten partitions and four time assignments without fitting a calibrator. Two original INSTANCE folds each contain a single sequence. They remain indivisible under the [existing exception](direction-transfer-addendum.md). Every sequence was confined to its original fold. Every expected scoring sequence appeared once per partition. The same membership applies at all three deadlines.

| Reused chronological task | Earlier blocks / later blocks | High rows for calibration / scoring | Later high blocks | New score |
|---|---:|---:|---:|---|
| Online news | 10 / 11 | 51 / 45 | 11 | Not run |
| Metro traffic | 46 / 46 | 75 / 64 | 26 | Not run |
| Gas turbine CO | 43 / 44 | 71 / 164 | 27 | Not run |
| Beijing PM2.5 | 26 / 27 | 73 / 23 | 5 | Not run |

The original B forecast passed both metrics against CatBoost on one of the four complete historical periods. These later halves would be different comparisons. They are not fresh tests. No reserved outcome, additional benchmark, new model training, GPU or paid resource was used.

## Why the bound is checkable

For each direction, total and high error sums are convex, piecewise linear functions of a fraction. The only interior corners occur at $(y-b)/(a-b)$ strictly between zero and one. The code keeps the stored binary inputs as integer ratios. It orients each efficient chain from the minimum ordinary loss towards the minimum high loss. It spends the ordinary allowance in increasing order of marginal ordinary cost per unit high saving. Reversing the roles computes the price for the fixed 5% target.

For any feasible answer $s$ the verifier recomputes every row, with $C$ and $H$ the total and high absolute-error sums. It verifies nonnegative $\lambda$, complementary slackness and the left and right derivatives required to minimize $H+\lambda C$ on the box. At an endpoint only the inward inequality is required. Convexity then gives a global certificate. For the reverse problem use $C+\lambda H$. A separate weighted median calculation tests the unconstrained minimum when the requested tail level is impossible. The small synthetic suite separately compares against an LP with an absolute-error variable per record.

**Numerical caveat.** Simply converting the optimal fractions to binary64 and applying the blend failed six ordinary caps on the split path. The largest excess was about $1.13\times10^{-18}$ MAE. Counting those as failures gives 9 original and 5 material passes. As specified in the [post-gate precision check](correction-verification.md), a single fixed move of $2^{-24}$ toward the ordinary minimizer yielded feasible binary64 witnesses for 15 original and 9 material cases. The largest tail-gain loss was below 0.000002 percentage points. This establishes numerical attainability using the known outcomes. The failed gate and the strict comparison rule are unchanged.

## Reproduction

The [aggregate table](../results/correction/ceiling.csv), [rational coefficients and multipliers](../results/correction/certificates.csv), and [row-level verification summary](../results/correction/verification.csv) are public. The CSV files contain no per-record predictions. Without local data one can check the control counts and run the synthetic tests. Independently checking raw loss sums requires the saved forecast bank and metadata described in the [existing evidence guide](direction-reproduce.md). Use a clean destination to keep the original results intact.

~~~sh
cd research/2026-12-20
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -W error -m unittest discover -s tests -p 'test_correction_*.py' -q
python -m experiments.check_freezes
python -m experiments.decision_public
out=$(mktemp -d)
python -W error -m experiments.correction_ceiling --dest "$out"
python -W error -m experiments.correction_verify --folder "$out"
~~~

Read [the optimizer](../experiments/correction_frontier.py), [the scorer](../experiments/correction_ceiling.py) and [the separate verifier](../experiments/correction_verify.py) together. CSV fractions are exact strings. Use round-trip binary64 parsing for decimal columns. The upper bound, reverse-price and precision checks are distinct.
