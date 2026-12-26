# What the fifth second contributed

[Method and proof](bag-frontier.md) · [Earthquake design](protocol-127.md) · [Transfer design](protocol-128.md) · [Other domains](protocol-129.md) · [New evaluation plan](protocol-130.md)

The new optimizer made different decisions for different recordings. At 15 networks its historical corrections improved on the three-mixture reference at every deadline and reduced large-earthquake errors by 18.26% on average without increasing a single one. **The data give little reason to require a later forecast to learn those decisions.** Replacing the training teacher at five seconds with the one available at the decision time usually worked about as well. Keeping the original, individually paired training labels was a strong control. For raw accuracy P58 remains the better candidate.

## How the comparison works

For each station and deadline we start at the mixture median and allow an upward move of up to twice the positive gap to another prediction, limited to one magnitude. No move can cross 3.95, 4, T−.05 or T from below. The six-network version uses the distance-supervised estimate for the second point. The fifteen-network version uses P58. Fit twelve fractions using the ambiguity model in [P126](bag-frontier.md). Only the two point forecasts and the table enter prediction. The six-network cost at inference excludes the 15-member teacher used in training.

All counts below compare with the original mixture on exactly the same records. A pass requires no increase in MAE and strictly lower high-label MAE. Percentages average cell-relative changes equally, with a negative sign denoting improvement. An event pass repeats both tests with equal event weights. The residual test covers the whole worst 1–5% band. The final column counts cells where fitting even a different **constant fraction per fold with all test labels** would cost more than .0001 ordinary MAE to match the high-label gain, under the [P125](fold-fractions.md) calculation. It tests adaptivity, a distinct question from the point comparison.

| Evaluation | Networks | Ordinary | High | Pass | Event | Residual band | Beyond fold constants |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Historical](../results/bags/6/archive) | 6 | −0.73% | −10.85% | 15/15 | 6 | 14 | 9 |
| [Historical](../results/bags/15/archive) | 15 | −1.26% | −18.26% | 15/15 | 6 | 15 | 11 |
| [First four pilots](../results/bags/6/pilot) | 6 | −0.33% | −18.07% | 8/12 | 6 | 6 | 8 |
| [First four pilots](../results/bags/15/pilot) | 15 | −2.23% | −31.98% | 11/12 | 6 | 9 | 4 |
| [California source](../results/verified/bags/6/archive) | 6 | −0.89% | −19.56% | 3/3 | 2 | 3 | 3 |
| [California source](../results/verified/bags/15/archive) | 15 | −1.79% | −27.73% | 3/3 | 2 | 3 | 3 |

These rows cover GEOFON, Chile, INSTANCE and STEAD in the pilots, plus CWA historically. California is a separate corrected 2019–23 development panel. All rows had zero additional false T crossings and zero high-label harms, by construction, with the corresponding cost that a missed T crossing cannot be recovered. Only 3 and 5 of the 15 historical cells respectively passed the simultaneous uncertainty check. Giving the **earthquake** equal weight instead of each station changes the conclusion in most historical cells. Protecting each large label still leaves room for many small events to get worse. The 15-network version passed against the ordinary equal pool in only 3/15 historical and 10/12 pilot cells. Neither version passed against P58 in any of those 27 comparisons.

At six networks ordinary MAE rose by .000420 at Chile 5 s and by .000022, .000016 and .000043 at INSTANCE 1, 3 and 5 s. At fifteen it rose by .003840 at Chile 1 s. Those are failures under the original rule. Taking a fixed half of the allowed 15-network movement passed all 12 pilots, as did the unprotected P58 forecast.

## What did the teacher buy?

At 5 s the two teachers are identical. Across the ten earlier historical cells, P127 using six networks beat the same-time teacher on the joint criterion twice and lost twice. With fifteen it won once and lost twice. Across the eight earlier pilot cells the counts were 0–3 and 0–2. All other cases include ties or tradeoffs. At six networks the later teacher improved average historical ordinary MAE by about .000002 while costing .000789 on high labels relative to the same-time teacher. At fifteen it cost .000013 and saved .000463. These tiny changes do not justify a claim of useful extra temporal information.

Allowing no reassignment of training labels passed 13 and 14 historical cells respectively and 9 and 11 pilot cells. Shuffling the teacher passed 15 and 14 historical cells and 5 and 11 pilot cells. The data show that different fractions can help relative to hindsight constants in specific panels. Their success alone does not isolate a benefit of the particular uncertainty model, the later teacher or even its correspondence to individual observations.

## Out of period and outside seismology

The [first two California source fits](../results/bag_transfer) were transported without updating. Counts are six comparisons per panel, comprising the same earthquakes at three deadlines under two source fits. At six networks there were 5/6 northern and 2/6 southern passes in each of the later and earlier panels. At fifteen, the later panels gave 6/6 north and 0/6 south, and earlier panels 3/6 north and 0/6 south. Southern all-record MAE rose on average by .01680 later and .01594 earlier at fifteen networks, despite lower high-label error. There are only two M5+ events per region in the later panel. The structural guarantees survived. The average benefit did not.

[P129](../results/bag_numeric) grouped training examples by another forest, without a future signal, on 28 numeric datasets. Counting upper and lower tails separately, the primary pooled reference yielded 35/56 passes versus 34 for P124. The reference and homogeneous alternatives gave 48 and 45. Against the pool the directly paired version passed 34 times yet beat P129 head-to-head in 29 directions and lost only once. Even a constant quarter step passed 43 times. The proposed decision beat the per-fold hindsight benchmark by more than .0001 normalized units in just five directions against the pool. With no earthquake-specific locks it added 888 false crossings there. No broad performance claim follows from these tests.

These are development results. The [solver checks](../results/bag_checks) concern optimization of the specified empirical problem. The outcomes above concern the scientific value of the uncertainty model, which remains unresolved.
