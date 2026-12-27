# What explains the improvements in the pairing experiment?

**The paired model improved on the three historical references in 10 of 15 cases. It never improved on the fixed waveform features with the same final predictor on both errors together.** In all six cases where pairing reduced high-magnitude error against that control, it increased overall error. The registered decision was to end the pairing experiment and test the single fallback.

[Full pairing results](wave-a.md) · [150 rows with both MAEs](../results/wave/reference_a.csv) · [Frozen comparisons](wave-controls.md) · [Limitations](wave-exposure.md)

## Which controls were competitive?

Each case is one catalogue at one deadline. A pass requires lower MAE on truly high recordings and no higher MAE on all recordings. Tree counts passes against the expanded CatBoost MAE model alone. Overall, joint, ≥5% and stable compare with **each** of that tree and the two earlier neural references. Overall counts nonincreases. Joint requires both signs. The 5% column adds the high-MAE margin to joint. Stable requires the signs to survive dropping each test sequence in turn. The three deadline counts break down joint passes, each out of five. More misses compares threshold misses with the tree alone in all 15 cases. Both counts held requires a joint pass and no increase in either misses or false crossings against the tree.

| Predictor | Overall | Tree | Joint | ≥5% | Stable | 1 / 3 / 5 s | More misses | Both counts held |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed F, D | 15 | 12 | 12 | 6 | 11 | 2 / 5 / 5 | 6 | 8 |
| Fixed F, MAE | 12 | 10 | 8 | 5 | 8 | 1 / 3 / 4 | 4 | 7 |
| Original X, D | 14 | 8 | 7 | 1 | 5 | 2 / 3 / 2 | 8 | 4 |
| Center, D | 15 | 10 | 10 | 4 | 10 | 2 / 4 / 4 | 10 | 5 |
| Ordinary, D | 15 | 13 | 13 | 5 | 11 | 3 / 5 / 5 | 8 | 6 |
| **Paired, D** | 15 | 10 | 10 | 4 | 10 | 2 / 4 / 4 | 10 | 4 |
| Paired, MAE | 12 | 7 | 6 | 2 | 6 | 1 / 2 / 3 | 9 | 2 |
| Shuffled, D | 15 | 10 | 10 | 4 | 9 | 2 / 4 / 4 | 10 | 4 |
| Paired neural median | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | 10 | 0 |
| Paired neural probe | 0 | 2 | 0 | 0 | 0 | 0 / 0 / 0 | 11 | 0 |

Only the bold row governs this decision. These are all ten forecasts with all three historical comparisons in the frozen list for A. Their training roles differ. The table is a post-evaluation summary, and choosing a winner from it would reuse test outcomes. The three windows use the same earthquakes. The separate reserved Chile test remains closed.

* **Fixed measurements.** F adds 104 shape summaries to X, the earlier 54 measurements plus station context. Holding the D ensemble fixed, F improved both errors as required against X in 11/15 and protected overall MAE in 15/15. With a single ordinary MAE tree, the corresponding counts were 10 and 14. The archived expanded MAE tree equals the X MAE fit on these forecasts. In both comparisons nine passes survived all deletions. The same six cases met the 5% target in both comparisons, Northern Chile, INSTANCE and STEAD at 3 and 5 seconds. In GEOFON the high MAE increased at all three deadlines in both comparisons.
* **Ordinary learning.** This control predicts amplitude and deviations from a training center without using other stations as response values. It keeps event-based eligibility and weights. With D it passed all three references at 3 and 5 seconds in every catalogue. At one second high error increased by 1.36% in INSTANCE and 2.52% in STEAD relative to the tree. Two additional joint wins were sensitive to a single sequence, Chile at 3 seconds and INSTANCE at 5 seconds.
* **Correspondence.** Shuffled and center-only training reproduced the same ten historical wins and four material wins as pairing with D. Paired D beat ordinary and shuffled D together in STEAD at 3 and 5 seconds only. The smaller of the two relative gains was 0.215% and 0.838% respectively. Neither passed the 2% requirement. The [weak shuffle of rare links](wave-overlap.md) limits the conclusion. **No readout passed the 2% test in any case**, and no case passed the [scarcity test](wave-a.md).
* **Final predictor.** D averages MAE, RMSE and high-weighted MAE trees. C replaces the weighted fit with another ordinary MAE tree. On paired features, D reduced high MAE against C 15 times but preserved overall MAE only five times. D never passed against the MAE, RMSE and C readouts simultaneously. The evidence does not establish a contribution from a new loss or readout.

## Why count threshold errors?

At 5 seconds in INSTANCE, paired D reduced high MAE by 5.37% versus the tree. It missed 59 more true high recordings and generated 53 fewer false crossings. Five of the ten historical wins came with more misses. Only STEAD and Taiwan at 3 and 5 seconds passed the historical comparison with neither threshold count increasing. The counts describe recordings with supplied picks. [Selection of recordings](wave-exposure.md) and the lack of continuous background data preclude estimating operational alarm rates.

## Check the table

Run this from the study directory with Python 3.11 or later. The [reader](../experiments/wave_reference.py) verifies the saved aggregates and reconstructs all 150 rows from the precomputed comparisons. See [reproduction](wave-reproduce.md) for the forecast and simulation checks.

```sh
python3 -B -S -m experiments.wave_reference A \
  --seal-a ef1e186a51a950757a97ec739a1cbeebdab744190b580b75f7e2f78921eedfb6 \
  --aggregate-a 4c988b3611f436decf42988d5277146af1ebf19d4b869116d84fc7cb9514e5db \
  --check results/wave/reference_a.csv
```
