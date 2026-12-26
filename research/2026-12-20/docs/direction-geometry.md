# What the saved forecasts can and cannot do

26 December 2026 · [Exploratory plan](direction-scope.md) · [Evidence calculation plan](direction-support-plan.md) · [Original verdict](decision-report.md)

**Both previously evaluated candidates still pass only four of the fifteen pilot comparisons against expanded CatBoost at their original settings.** All analyses below reuse scored data. In particular none supports replacing a frozen result.

## The penalty for moving too far

Start with the expanded CatBoost MAE forecast $b$ and take fraction $s$ toward an old proposal $a$, so $q(s)=b+s(a-b)$. Evaluate exactly the same records and high cutoffs as before. The two requirements are overall MAE no larger and high-label MAE strictly smaller. Against multiple references use the smallest of their errors for each endpoint separately. This makes the comparator as demanding as passing against all three. A newly fitted model with different labels, features or targets is outside this calculation.

* For B, a separate fraction chosen **with hindsight for each cell** could clear both criteria against all three references in all 15 pilot cells. The best possible high gain under the overall cap reaches 5% in only eight. Taiwan at one second has a ceiling near **0.0105%**, about 0.00010 magnitude units per high record. There is essentially no useful gain here on this path.
* No single fraction can clear all 15 cells against every reference. GEOFON at three seconds caps B at 6.0939% of the move. INSTANCE at three seconds requires at least 27.5168% to match the tightest overall benchmark. Against CatBoost alone a common positive fraction up to the GEOFON limit can work on these observations.
* The illustrative 5% **fraction** was inspected after seeing the intervals. It happens to beat CatBoost on both criteria in all 15 cells. Averaging relative changes equally across cells gives −0.3596% overall and −1.3963% high. Only twelve cells survive all individual sequence deletions against CatBoost. GEOFON 3 s, Chile 1 s and Taiwan 1 s fail that check. A different set of twelve clears all three references before deletions, with the three INSTANCE cells missing. A 5% fraction of a prediction change is different from a 5% reduction in error.
* A has five pilot cells with an adverse high slope from the start. This holds after every individual deletion in those cells. Shortening the move cannot fix it. On the chronological news task B has an adverse **overall** slope from the start. B cannot clear both metrics against every original reference on Metro either. These are direct reasons to reject a universal shrinkage claim.

## How large is the opportunity?

The interval column gives the **closure** of the fractions that pass against all three references as percentages of the move toward B. A point on a strict high boundary can fail. Zero never counts as a high improvement over the tree. Use the unrounded [intervals](../results/direction/segments.csv) for analysis. The gain column is the greatest relative reduction in high MAE over the best high reference allowed by the tightest overall cap. It is an optimistic ceiling on this sample. The two signed changes deliberately use the **tree only**, at $s=0.05$, and are negative for improvement. The last columns refer to a separate artificial population described below and assess **any positive step** versus the tree.

| Catalogue | s after P | Feasible move (%) | Max high gain | Overall at 0.05 | High at 0.05 | Limiting signal | Minimum draws / blocks |
|---|---:|---:|---:|---:|---:|---|---:|
| GEOFON | 1 | 0.00–7.57 | 0.8806% | -0.0296% | -0.5819% | overall | 5.2163× |
| GEOFON | 3 | 0.00–6.09 | 0.6172% | -0.0097% | -0.5064% | overall | 8.0278× |
| GEOFON | 5 | 0.00–9.01 | 1.1192% | -0.0336% | -0.6229% | overall | 4.1190× |
| N. Chile | 1 | 0.00–82.78 | 4.2121% | -0.2078% | -0.2544% | high | 20.6682× |
| N. Chile | 3 | 0.00–77.02 | 9.3782% | -0.2871% | -0.8882% | high | 3.1011× |
| N. Chile | 5 | 0.00–70.61 | 35.8361% | -0.3809% | -2.6086% | high | 0.3155× |
| INSTANCE | 1 | 10.93–100.00 | 32.3277% | -0.4638% | -2.1140% | high | 0.0476× |
| INSTANCE | 3 | 27.52–100.00 | 41.3772% | -0.7201% | -2.3943% | overall | 0.0028× |
| INSTANCE | 5 | 9.57–100.00 | 46.5655% | -0.8138% | -2.8200% | overall | 0.0029× |
| STEAD | 1 | 0.00–75.88 | 23.3635% | -0.2827% | -1.7936% | overall | 0.0314× |
| STEAD | 3 | 0.00–98.19 | 47.6684% | -0.5884% | -3.1391% | high | 0.0054× |
| STEAD | 5 | 0.00–100.00 | 49.4499% | -0.6701% | -3.0459% | high | 0.0051× |
| Taiwan CWA | 1 | 0.00–15.89 | 0.0105% | -0.2821% | -0.0090% | high | 93.9843× |
| Taiwan CWA | 3 | 0.00–63.00 | 0.2429% | -0.3029% | -0.0696% | high | 2.3898× |
| Taiwan CWA | 5 | 0.00–67.78 | 0.3526% | -0.3210% | -0.0965% | high | 1.9424× |

**Support per deadline.** Each sequence is a group under the original study's grouping rule. The concentration-equivalent high count is $1/\sum_g(h_g/\sum_i h_i)^2$ for high counts $h_g$. It measures unequal representation. It is not an estimate of independent sample size. In particular a zero high denominator after omission would make an improvement undefined.

| Catalogue | Records | High records | Groups | Groups with highs | Concentration-equivalent high count | Largest high share |
|---|---:|---:|---:|---:|---:|---:|
| GEOFON | 31,020 | 562 | 1,564 | 46 | 32.08 | 7.7% |
| N. Chile | 505,666 | 103 | 7,774 | 8 | 5.85 | 27.2% |
| INSTANCE | 1,159,249 | 1,757 | 19,460 | 11 | 6.29 | 28.3% |
| STEAD | 996,894 | 1,676 | 145,128 | 456 | 134.80 | 3.0% |
| Taiwan CWA | 1,189,768 | 82,763 | 700 | 103 | 34.51 | 7.4% |

Across all panels, the first three result columns below are existence checks with the cell-specific fraction chosen in hindsight. The last three score a fixed fraction of 0.05. "After removal" requires the tree comparison to survive every one-block deletion at that fixed fraction. It does not require passing against the other two references. Larger fits reuse GEOFON and Chile and shuffled splits reuse the public sources.

| Panel | Proposal | Cells | Tree possible | All three possible | All three, ≥5% high gain | Tree at 0.05 | All three at 0.05 | Tree after removal |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Pilot | P248 | 15 | 10 | 10 | 5 | 10 | 8 | 8 |
| Pilot | P274 | 15 | 15 | 15 | 8 | 15 | 12 | 12 |
| Larger fits | P248 | 6 | 6 | 5 | 2 | 6 | 3 | 6 |
| Larger fits | P274 | 6 | 6 | 4 | 0 | 6 | 3 | 6 |
| Chronological | P248 | 4 | 4 | 3 | 1 | 4 | 2 | 4 |
| Chronological | P274 | 4 | 3 | 2 | 2 | 3 | 1 | 3 |
| Shuffled | P248 | 4 | 3 | 2 | 0 | 3 | 1 | 3 |
| Shuffled | P274 | 4 | 3 | 2 | 0 | 3 | 1 | 3 |

## How much evidence would even an ideal test need?

Consider an artificial population $P$ drawing an **entire** observed sequence uniformly with replacement. A draw includes its original records, labels, grouping and frozen predictions. Monitoring these iid draws is different from knowing the population frequencies or having the complete catalogue. Equal probability per group combined with group **sums** recovers the original sign of the recording-level contrast. This is a design stress test. It does not assume the real fitted folds are iid. Treating repeated records as independent would answer a different question.

At the origin a single row's right derivative is $\operatorname{sign}(b-y)(a-b)$ if $b\ne y$, or $|a-b|$ at equality. A convex finite piecewise linear loss admits a positive step versus the tree exactly when the all-record slope is nonpositive and the high slope is negative. The first nonempty linear segment justifies sufficiency in this finite setting. The general population necessity follows by convexity. Individual high and overall curves against other references have different intercepts. For them intersect the sublevel intervals, checking strictness directly.

Let $X_g$ denote the sum of derivatives for one endpoint, setting non-high contributions to zero for the high endpoint. When the mean is negative and some blocks have positive sums, consider all reweightings $Q$ on these same groups with $E_Q X\ge0$. The closest such law in the reverse direction $D(P\|Q)$ has

$$
Q_g = P_g/(1-\lambda X_g),\quad
\sum_g P_g X_g/(1-\lambda X_g)=0,\quad
0<\lambda<1/\max_g X_g.
$$

The left-hand side increases from a negative value to infinity. Normalization follows from the root equation. For any feasible $Q'$ the log-sum inequality gives $D(P\|Q')\ge E_P\log(1-\lambda X)$ since $E_{Q'}(1-\lambda X)\le1$, and the displayed law attains equality. For the weak overall criterion perturb the reweighting toward a strictly positive block and take a limit. The high boundary itself is a null. For one-sided beneficial support there is no finite such cost on that support. Missing support gives no reassurance about unseen harmful groups.

For a procedure observing $n$ iid draws, let $A$ mean it approves **some** positive step. Suppose $P(A)\ge0.80$, with false approval no greater than $0.05$ uniformly over unknown block laws. At the adverse law, no positive step works. Contraction to the indicator of $A$ requires

$$
n D(P\|Q)\ge\mathrm{kl}(0.80,0.05)=1.90644205418.
$$

This uses standard [change of measure](https://jmlr.org/papers/v17/14-328.html) and [inverse information projection](https://arxiv.org/abs/2310.01547) ideas. The table reports the larger of the available necessary bounds for the two endpoints divided by the block count. A bound under one does **not** mean a workable test exists. The [full calculation](../results/direction/information.csv) also evaluates the fixed 0.05 and full actions. Their bounds apply to approving that particular action. A method free to use a different path, additional side information, known frequencies or a different sampling scheme may escape these bounds.

**Implication.** In eight pilot B cells even the necessary bound for the tree comparison exceeds the number of historical groups. GEOFON 3 s is blocked by overall evidence, about 12,555 draws versus 1,564 groups. Chile 1 s is blocked by high evidence, about 160,675 versus 7,774. Taiwan 1 s needs at least 65,790 draws versus 700 in this model. Reweighting harmful groups by just over 1.0793 times helpful ones already reverses that high slope. These are lower bounds for a thought experiment, not field collection targets. On the active-only high distribution the same calculation rescales by the chance of drawing a group with high mass because the optimal tilt leaves all zero-contribution groups unchanged. No active-only assumption solves the overall comparison.

## Checks and reproduction

The [piecewise calculation](../experiments/direction_segments.py) reconciles both endpoints with all three frozen references, handles ties explicitly and checks candidate optima against direct risks. A separate direct search compared the maximum of the two normalized errors with the interval calculation and checked the interior boundaries. The maximum relative boundary discrepancy was $7.7\times10^{-15}$. The maximum absolute integrated-versus-direct discrepancy across all original units was $1.02\times10^{-11}$ or less. The [block calculation](../experiments/direction_information.py) independently checks slopes and single omissions, uses paired differences and compensates block sums. The largest primal residual was below $2\times10^{-13}$ and the largest dual gap below $1.4\times10^{-13}$. Numerically strengthened calculations retained every pass indicator in the [0.05 illustration](../results/direction/five_percent_step.csv).

Running these two modules in order requires the original private caches, including the prediction seals. The public outputs contain aggregates only. Unit tests cover flat segments, ties, a failed direction rescued by an omission, exact cancellation, independent simplex optimization and near-zero signals. No training or new test outcome enters this part of the study.
