# P264 · Learn a correction with uncertain rounding and changing class proportions

[Mathematical plan](protocol-263.md) · [Verified reports](transport-inputs.md) · [Earlier failures](transport-fit.md)

We have seen the P248, P261 and P262 results on these development panels. The rounded quarter step already passed the two main comparisons throughout both five-catalogue panels. A method using it has to justify any added complexity by improving the size or stability of the gains. P261 without offsets was more aggressive on the high class but lost five historical comparisons against the pool. Testing the next proposal on these recordings is exploratory.

## Rule

Use the same 165 original calibration roles as P260 with each deadline processed separately. Predictions use a single station at the assigned time. Include future full retrainings where inputs are available. Keep the [P248](protocol-248.md) price proposal h and ordinary corrected median m. Denote the equal pool median by p and the three-mixture median by v. Take the starting report
\[
             b=Q\big(p+(h-p)/4\big),
\]
where Q is the existing calibration-based rounding rule, or the identity if the calibration labels have no detected precision. The high threshold T is fixed by catalogue. Use **no P248 projection** in the primary fit.

At each station form a convex combination of b, p, m, h, and v. Interpolate between two sets of coefficients with weight $\min(1,\max(0,p-T+2))$ on the second, as in P261. Include no independent offsets. These are globally fitted coefficients within one calibration fold, available to the station. The station uses neither group membership nor any label in computing the report.

Use the [P263](protocol-263.md) label model with R equal to half the calibration step (zero if none detected). Respect the original sampling weights. Allow each sequence weight to be multiplied by any factor between 1 and 1.25, as in P245. Minimize worst high conditional excess MAE relative to b subject to nonpositive worst low conditional excess MAE relative to b. Staying at b is feasible. If a class can have arbitrarily small mass, use the conservative fallback of returning b for that fit, and report it. The two constraints together protect overall MAE on calibration under arbitrary positive changes to the relative weight of the two classes. They do not imply any guarantee on new earthquakes or against a different reference.

Use supporting planes and a certified numerical bracket. Aim for a gap of at most $10^{-7}$ magnitude with measured constraint error below $10^{-8}$. Show any failed calculations. Retain the anchor on numerical ties with no material high advantage. Verify reconstruction from coefficients.

## Ablations

1. Use only the observed labels, or all distributions on the full interval without the central probability requirement. Include the latter even if the fit returns to b often.
2. Give each station its own latent label. Keep all sequence assignments.
3. Use no reweighting of sequences. Separately, protect all records in place of low records.
4. Use one set of weights across all stations. Also test a single direction from b to h.
5. Use p as the starting report with options b, m, h and v. Separately, use P248 as the starting report with the original four other options.

## Comparisons to report

Use all the original stations and labels in each catalogue and at each time. The main target remains high MAE strictly smaller and all-record MAE no larger against both the three mixtures and the equal pool in all 15 comparisons. Require both panels separately. Compare nominal and hard half-step results to P248, the rounded quarter step, P261 without offsets, and both references. Record direct paired improvements over the quarter step and P248. Report equal-cell and pooled changes, uncertainty by earthquake sequence, actual frequency of changes, unfavorable cases and the worst 1–5% of residuals. Assess the value of the label model and reweighting separately, including cases where a simpler rule works as well. Keep all ablations visible. These panels reuse the same earthquakes.
