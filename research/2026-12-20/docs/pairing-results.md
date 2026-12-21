# Does preventing repeated evidence improve a forecast?

[Mathematical result](pairing.md) · [Experimental design](protocol-135.md) · [Fitter](../experiments/pair_vote.py) · [Audit](../experiments/pair_vote_audit.py)

**Keep P58 as the comparison.** The alternative P135 solves a sharper calibration problem, but this did not reliably improve the two forecast errors. In particular P135 raised high-label MAE relative to P58 in **all 15 smaller retraining cells**. It reduced the number of false crossings added in that experiment from 19,169 to 16,159.

## Results

Only the fraction between P58's two endpoints changes. The fitted fraction is fixed across the three times within a fold. The reference in the first three columns is the three-mixture median. Values are equal-cell averages of percentage changes. The final column requires both point criteria against P58 itself.

| Setting | Passes | Overall change | High change | Event passes | Family checks | Beats P58 |
|---|---:|---:|---:|---:|---:|---:|
| [Five strict replays](../results/pair_vote/archive) | 15/15 | −2.78% | −21.24% | 15 | 14 | 2 |
| [Five retraining pilots](../results/pair_vote/pilot) | 15/15 | −4.22% | −33.77% | 12 | 12 | 0 |
| [Corrected California source](../results/verified/pair_vote/archive) | 3/3 | −3.36% | −42.74% | 3 | 3 | 0 |
| [Japan chronological](../results/pair_vote/time) | 0/3 | −10.82% | **+7.76%** | 0 | 0 | 3 |

For strict historical inputs P58 averaged −2.82% overall and −20.74% high. P135 improves one average and worsens the other. It beat the equal pool 15 times, the equivariant head 14 and the ordinary residual correction 12. P58 beat the first two 15 times each. In the pilots P135 beat both the pool and fifteen homogeneous networks in every cell. It lost three against the ordinary correction. In California P58 improved both errors over P135 at all three times. In Japan P135 improved both errors over P58 at all three times, yet high errors remained above the original forecast. A relative comparison alone is insufficient.

## Where the source restrictions matter

Compare with the same minimax regret problem allowing **arbitrary coupling**. Count a fraction difference above 10⁻⁸ as a change.

* Historical restrictions changed four of 25 decisions, all in Italy. In [fold 1](../results/pair_vote/archive/instance_decisions.csv), 55.16% of disagreement was useful. The mixed mass could range from about .1338 to .4484. Ignoring the constraints would allow zero. The fraction changed from .5113 to .5427. Sequence restrictions alone gave the same decisions in the historical set.
* The [GEOFON](../results/pair_vote/pilot/geofon_decisions.csv) and [Chile](../results/pair_vote/pilot/chile_decisions.csv) pilots changed one and four folds respectively. In Chile's first calibration fold there was just one high sequence contributing positive movement. Deleting equal-sequence pairs therefore left no identified decision. This happened twice in Chile and three times in Italy. The constrained method retains the evidence. The largest pilot change attributable to the constraints was .01501.
* No California decision changed. The Japanese decision changed from .01112 to .00604. P58 gave .00100. This is too little to recover from [the failure of the proxy](japan.md).
* Across these **56 fits**, no fitted fraction differed from **both** single-axis alternatives by more than 10⁻⁸. The rectangle inequalities were never needed in these real-data fits, despite being necessary in [controlled tests](pairing.md). At present the evidence supports a mathematical result on admissible pairs. It does not support a claim that both group restrictions are essential to a working predictor.

Individual high-label errors worsened by more than 10⁻⁷ on 115,103 historical, 93,147 pilot, 41 California and 614 Japanese record–deadline pairs, respectively. The published direct tables include exact changes and counts above 10⁻⁷ and .01, with the first tolerance encoded as changed_1e7. Machine-scale differences can change an exact sign.

## Verification and commands

The calculation reconstructed the stored P58 predictions exactly in all 56 fits. An initial Mac BLAS vector product in the simple deletion control emitted numerical warnings on larger rows. We replaced it with an explicit sum, preserved the [code change](../results/audit/corrections.json), and reran all five archives, pilots and California. Across the 66 output tables the largest numeric difference was below 3 × 10⁻¹⁴. This control is separate from the primary P135 optimizer.

After preparing the original forecasts, use the same work folders and studied source paths as P67. The California command runs inside the corrected California workspace with the modules on the Python path.

~~~sh
python -m experiments.pair_checks
python -m experiments.pair_vote_audit geofon chile instance stead cwa --scale archive
python -m experiments.pair_vote_audit geofon chile instance stead cwa --scale pilot
python -m experiments.pair_vote_audit ceed_local --scale archive
python -m experiments.pair_vote_audit knet --scale time --study ../../tailrisk
~~~
