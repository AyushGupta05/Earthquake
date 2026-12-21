# Does an audit of some sequences justify changing the rest?

[Derivation](rays.md) · [Plan](protocol-114.md) · [Assignment](../results/rays/split.json) · [Results](../results/rays/15/archive/) · [Code](../experiments/ray_audit.py)

**The audit is too conservative for the five-catalogue objective.** It approved steps in STEAD alone. A simple clipped correction with no statistical test met the two recording-level targets in all 15 historical comparisons. It lost overall on many individual subsets and under changes of event weighting and region. The two findings are compatible.

## What was fixed

Start at the three-mixture reference $r$. Take an upward step of at most .25 magnitude toward the independently cropped P58 prediction, stopping at the high-label cutoff $T$. At five networks use the ABCDE proposal instead. Pick a fraction of that displacement. Every label at least $T$ benefits by exactly the distance actually moved. A lower label can lose. P114 uses one group of sequences to choose the fraction for a second group and reverses the roles. Each catalogue has five folds, three deadlines and two directions, giving 150 transfers across the main five. The rule accounts for all 150 at total level .05 **for one specified panel**. The test is about increased aggregate error on the withheld side. Strict high-label improvement has a separate count diagnostic.

The [rule and code](https://github.com/AyushGupta05/Earthquake/commit/4060f9d05815f8da649f40c9b5ff3cc34bbec478) were on GitHub before the single random assignment. Its [packed bits](https://github.com/AyushGupta05/Earthquake/commit/9d555f10300045b2057e52db0b3d2fd56748f39e) were then deposited before scoring. Reuse the same assignment for every comparison. Prior exploration of the data, including the selection of the two endpoints, remains relevant. A random split of these records gives no validation guarantee for new earthquakes.

## Five historical catalogues

Count a cell only if high-label MAE decreases strictly and overall MAE stays the same or decreases before rounding. Percentages are unweighted means of the recording MAE changes relative to the original mixtures in 15 cells. “Used” counts transfers with a positive step and some movement available on the withheld side. “Lost” counts those that raised overall MAE on that side. Both counts refer to **directions within folds**, so a 15/15 record can coexist with losses. Equal-event and equal-sequence scores give each group the same weight separately in each endpoint.

| Fifteen networks | Cells | All | High | Used | Lost | Equal event | Equal sequence |
|---|---:|---:|---:|---:|---:|---:|---:|
| P114, simultaneous | 3 | −.063% | −.583% | 12 | 0 | 3 | 3 |
| Same test at .05 per direction | 5 | −.147% | −1.659% | 24 | 0 | 4 | 3 |
| Equal-sequence bets | 9 | −.530% | −3.808% | 55 | 0 | 9 | 9 |
| Positive observed savings | 15 | −1.125% | −9.642% | 132 | 18 | 9 | 7 |
| Fixed half step | 15 | −.930% | −5.981% | 144 | 12 | 10 | 8 |
| Fixed full step | 15 | −1.434% | −11.963% | 144 | 19 | 10 | 6 |
| Original P58 | 15 | −2.816% | −20.744% | — | — | 15 | 14 |

Equal-sequence betting targets independent draws with a different weighting. Its zero count is descriptive. The full step raised no individual high-label error, passed every leave-one and residual-tail check in the ledger, and met the family upper bounds in nine cells. It added 7,184 false $T$ crossings and 24,191 false M4 crossings. The half step added zero at $T$ but 11,328 at M4. Counts sum over predictions at three deadlines. P58 raised 115,033 individual high-label errors across deadlines. An average reduction does not imply universal improvement.

| Fifteen networks | Median effective groups | Could pass necessary test / 30 | P114 used | Fixed full, all | Fixed full, high |
|---|---:|---:|---:|---:|---:|
| [GEOFON](../results/rays/15/archive/geofon_transfers.csv) | 62.0 | 0 | 0 | −1.806% | −9.916% |
| [Chile](../results/rays/15/archive/chile_transfers.csv) | 5.5 | 0 | 0 | −1.551% | −14.785% |
| [INSTANCE](../results/rays/15/archive/instance_transfers.csv) | 13.4 | 4 | 0 | −1.877% | −15.212% |
| [STEAD](../results/rays/15/archive/stead_transfers.csv) | 553.2 | 15 | 12 | −1.513% | −16.889% |
| [Taiwan](../results/rays/15/archive/cwa_transfers.csv) | 6.0 | 0 | 0 | −.425% | −3.012% |

Here $D_i$ is the total attainable displacement of a sequence. Effective count is $(\sum D_i)^2/\sum D_i^2$. The necessary check compares the **largest possible observed gain rate**, the right limit at zero, with the [dominant-group lower bound](rays.md#a-necessary-price-for-a-dominant-group). The target side must also have positive exposure. At most 19 transfers could work with any uniformly valid deterministic threshold of this form. Twelve passed and all twelve had positive high gain on the target and enough observed movable high groups for the separate count test. Tighter sign inequalities alone cannot solve the low power. The [next approach](balanced.md) limits how much movement we assign to each group before a new event-level audit.

[At five networks](../results/rays/5/archive/) the simultaneous test used five transfers, all in STEAD, and passed only three cells. The fixed full step passed 15, with mean changes of −1.145% and −11.233%. Twenty of 144 active sides lost overall. The fixed half step still passed 15, with mean changes of −.704% and −5.616%.

## Smaller, disjoint training experiments and California

In [the first four pilots](../results/rays/15/pilot/) through STEAD the simultaneous rule used 17 transfers, again only in STEAD. Two of its three successful cells also passed the residual-tail check. The fixed full step passed all 12 cells with mean changes of −2.631% and −13.101%, no individual high-label losses, one extra false crossing at $T$, and 12,712 at M4. Five of 114 active sides lost overall. The smaller training sets can leave the reference substantially worse.

[Corrected 2019–23 California](../results/verified/rays/15/archive/ceed_local_ledger.csv) used a separate family of 30. The simultaneous rule changed nothing. The full step passed all three with −1.791% and −17.980%. [Applying that same fixed rule across regions and years](california.md#transferring-the-protected-corrections) exposed a material overall loss in the south.

## Repeating the audit

Run from the study directory after restoring the matching proposal files. Change the model count to 5 for ABCDE. For the separate corrected California workspace use the same study modules, its own cache and results, and pass the absolute path of the recorded split. The code verifies the ordered group identifiers. Do not regenerate the file.

~~~sh
python -m experiments.ray_audit geofon chile instance stead cwa --scale archive --models 15
python -m experiments.ray_audit geofon chile instance stead --scale pilot --models 15
~~~
