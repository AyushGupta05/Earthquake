# Does the result transfer to a later period in Japan?

[Design on GitHub before training](https://github.com/AyushGupta05/Earthquake/blob/80388034317cb223fcaff58aaa898c10ed6beb67/research/2026-12-20/docs/protocol-130.md) · [Data audit](protocol-131.md) · [Implementation before training](https://github.com/AyushGupta05/Earthquake/blob/f39e87c26441d8e4871c4694b35c58572afa821b/research/2026-12-20/docs/protocol-132.md) · [Allocation](../results/knet/allocation.csv) · [Reproduce](protocol-132.md)

## Chronological test

**The primary method failed at every deadline.** At 1, 3 and 5 seconds P58 decreased all-record MAE by 9.67%, 11.58% and 11.02%, but increased M6+ MAE by 5.36%, 10.48% and 8.16%. This is evidence against transporting the fitted weighting rule without further work. It also separates the quality of the second forecast from the estimate of when to use it.

We used the [Sarkar, Roy, Kumar and Das release](https://data.mendeley.com/datasets/s7rk7bj3zn/1) of [NIED K-NET](https://www.kyoshin.bosai.go.jp/en/) recordings, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected usable picks, cropped and resampled accelerograms, grouped events and analyzed model errors. This is a triggered strong-motion dataset. We trained full-width networks on the 1997–2002 Japanese records (10,182 records), calibrated on 2003–04 (3,207) and kept 2005–06 for evaluation (4,916). We discarded 2,836 earlier records from sequences extending into a later role. All 27 network fits used the same training split. This tests the transfer of the training procedure with local examples.

The test has 311 catalogue earthquakes in 135 sequences. The **305 M6+ recordings come from only ten events in seven sequences**. The calibration period has 152 high records from four sequences. No M7+ event remains in neural fitting. Two M7+ events survive in calibration and two in evaluation.

Each cell contains **ordinary / M6+ MAE**. Methods marked as controls were reported separately from the primary rule. A pass requires a strictly smaller second number and a first number no higher than the three-mixture reference, using full precision.

| Forecast | 1 s | 3 s | 5 s | Passes |
|---|---:|---:|---:|---:|
| Three-mixture reference | .40894 / 1.40128 | .37123 / .93874 | .37314 / .93581 | — |
| **P58 primary** | .36942 / 1.47641 | .32826 / 1.03716 | .33203 / 1.01219 | **0** |
| P66 station extension | .36896 / 1.47332 | .32748 / 1.03184 | .33115 / 1.00639 | 0 |
| Fifteen free mixtures | .40847 / 1.50890 | .38071 / 1.15234 | .38332 / 1.14680 | 0 |
| Equal heterogeneous pool | .38280 / 1.53813 | .34665 / 1.11370 | .35048 / 1.09089 | 0 |
| Equivariant distance head | .42816 / 1.84743 | .38289 / 1.41173 | .40186 / 1.35270 | 0 |
| Ordinary residual control | .41576 / 1.15136 | .33356 / .81190 | .33525 / .69922 | 2 |
| Fixed half step | .35491 / 1.31999 | .30091 / .76619 | .29972 / .71556 | 3 |
| Tilted endpoint only | .34781 / 1.18395 | .28529 / .56347 | .27923 / .47652 | 3 |
| P122 protected | .39633 / 1.36297 | .35730 / .90223 | .35917 / .89997 | 3 |
| P127 protected, six networks | .40209 / 1.36048 | .36101 / .90082 | .36477 / .89893 | 3 |
| P127 protected, fifteen networks | .39088 / 1.32501 | .34889 / .86612 | .35013 / .86432 | 3 |

[Full ledger](../results/knet/time/ledger.csv) · [Controls](../results/knet/time/controls.csv) · [Paired comparisons](../results/knet/time/paired.csv) · [Events](../results/knet/time/events.csv) · [Threshold crossings](../results/knet/time/alerts.csv)

## Mechanism and checks

P58 asks how much of the distance from the equal pool toward the equivariant head reduces high-label calibration error. It uses that fraction to decide how far to go from its corrected anchor to a **different** forecast, the fitted tilted median. In Japan, only 4.28% of the measured displacement was useful. The fitted [P58 fraction](../results/knet/time/decision.csv) was 0.000998. P66 raised it to just 0.01075. Both almost discarded a good forecast. Accounting for repeated evidence through [P135](pairing.md) raised it to [0.00604](../results/pair_vote/time/knet_decisions.csv) and [also failed](../results/pair_vote/time/knet_ledger.csv).

* **Weighting and rarity.** Across the ten high events and three times, P58 raised the average error in 25 of 30 event–deadline pairs. At each deadline, the high-label MAE increase remained positive under deletion of **any one** high sequence. The smallest increases after deletion were .05766, .06948 and .04644. Equal event weighting also reversed none of the primary failures. Conditional paired intervals at 3 and 5 seconds included zero. Seven sequences give little precision.
* **Secondary cutoffs.** With the same point predictions, P58 passed all three M5+ comparisons and none of the M7+ comparisons. There are 877 M5+ records in 15 sequences and 56 M7+ records in two. Changing the target would change the conclusion.
* **Tilted endpoint.** Giving the fitted tilted median the entire weight improved ordinary MAE by 21.09% and M6+ MAE by 34.85% on average. It improved the event mean in 29 of 30 high event–deadline pairs. It also caused 94 individual high errors to increase, added 173 false M6 crossings and added 483 true ones. The fixed half step averaged 17.28% and 15.91% improvements. It caused 132 high errors to increase and added just three false and 21 true crossings. These two controls cleared both family limits at 3 and 5 seconds. P58 raised 616 individual high errors across the 915 high record–deadline pairs. Its worst 1% residual mean improved at all three times, even while M6+ errors increased.
* **Protection.** P122 and both P127 variants increased zero M6+ errors and changed no high-threshold decisions, as designed. P122 also passed all three with equal event weights. P127 with fifteen networks passed one under those weights. P127's whole-step control performed almost identically by recording, and the current-deadline teacher was competitive with the later teacher. No protected method cleared both family limits at every time.
* **Strong simple comparison.** In the additional [P133 study](protocol-133.md), the calibration-selected residual comparator achieved [overall / high](../results/yardstick/time/knet_direct.csv) of .3324 / .9286, .2657 / .6498 and .2545 / .4829. It beat P58 on both at every time and beat the tilted endpoint on both at 1 second. At 3 and 5 seconds it had lower overall error but higher high-label error than the tilted endpoint. Its [choices](../results/yardstick/time/knet_decisions.csv) used a mixture of an ordinary squared and a high-weight absolute residual regressor, then squared residual regressors with high weights 4 and 16. This challenger uses the same network bank. It was specified separately before seeing Japan scores.

### Event-level check

The rows follow the local anonymous event order. Entries are changes in each event's mean station error from the reference, first P58 and then the tilted endpoint. Negative changes help. The repeated M6.0 and M6.1 labels identify distinct events.

| Magnitude | Records | 1 s | 3 s | 5 s |
|---|---:|---:|---:|---:|
| 6.4 | 31 | +.1285 / −.3364 | +.0688 / −.5511 | +.0653 / −.5809 |
| 7.0 | 30 | −.0503 / −.2613 | +.0183 / −.3161 | −.0050 / −.6406 |
| 6.1 | 14 | +.1121 / −.3034 | +.0217 / −.4694 | +.0455 / −.4752 |
| 6.0 | 42 | +.0335 / −.3501 | +.0483 / −.3080 | +.0200 / −.4020 |
| 7.2 | 26 | +.1356 / −.2943 | +.0632 / −.5251 | +.0659 / −.5215 |
| 6.3 | 41 | −.0179 / −.2909 | −.0214 / −.4529 | −.0314 / −.4980 |
| 6.0 | 22 | +.1241 / −.2511 | +.0289 / −.1709 | +.0141 / −.2976 |
| 6.6 | 20 | +.0721 / −.1362 | +.2462 / −.4271 | +.2196 / −.4487 |
| 6.1 | 31 | +.1549 / −.0473 | +.2101 / −.3005 | +.2130 / −.4212 |
| 6.1 | 48 | +.1188 / +.0047 | +.2534 / −.3030 | +.1711 / −.3492 |

The [single-record replay](../results/knet/time/single.csv) agreed with the P58 batch output on all 96 sampled comparisons. A second computation from the stored predictions and local release metadata reproduced 3,504 numeric checks including all 480 per-event means within 5 × 10⁻¹⁶. The [training manifest](../results/knet/time/network.csv) and [fingerprints](../results/knet/time/replay.csv) identify the run.

This chronological result remains the primary Japanese result. The separate blocked analysis uses the same network of stations and includes the same events. It will not provide a second independent replication. Future changes informed by these scores must be labeled exploratory on both splits.
