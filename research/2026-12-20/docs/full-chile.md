# The larger Chile retraining changes the conclusion

[Primary comparison](../results/grid_run/primary_chile/comparison.csv) · [All decisions](../results/grid_run/primary_chile/chile/scores.csv) · [Fitted steps](../results/step_run/primary/chile/scores.csv) · [Plan](protocol-270.md) · [Reproduction](grid-run.md)

The 75 primary networks completed on the Mac. They used the full architecturally matched [P67](protocol-67.md) setting, 10 epochs with 252,869 to 315,974 eligible training recordings per assignment. Each used a disjoint calibration panel of 24,000 and held out the entire test fold. The five folds cover **505,666** development recordings exactly once per deadline. Only 103 recordings from 12 events in eight sequences have magnitude at least six. The separate Chile test partition stayed closed. We saw results on the same recordings in the historical and smaller fits before this run.

## The original neural reference

Entries are **overall MAE / high MAE** in magnitude units on unrounded labels. The original mixture and the pool both use waveforms from the new fits. The mixture is a subset of the 15-network pool.

| Forecast | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| Three mixtures | .204211 / 1.396299 | .160783 / .940531 | .144185 / .960378 |
| Equal pool | .199096 / 1.392916 | .155086 / .706881 | .137590 / .658122 |
| Rounded quarter step | .199084 / 1.249330 | .154921 / .608612 | .137309 / .557301 |
| P248 | .199118 / 1.235686 | .154886 / .613466 | .137291 / .475155 |

P248 reduces overall MAE by 2.49%, 3.67% and 4.78% and high MAE by 11.50%, 34.77% and 50.52% against the mixture. Of 103 high records, 28, 11 and 5 respectively have **higher** error at those deadlines. The high average can improve without helping everyone. The single fitted step P264_direct reduces overall MAE by 1.88%, 2.99% and 3.96% and high MAE by 26.72%, 48.86% and 57.28%. Both criteria hold against this mixture for both rules after any single sequence deletion and under event averaging.

## The stronger equal pool

Each entry below gives the **difference** from the pool in the same order, overall / high. Positive numbers are worse. A pass requires nonpositive overall and strictly negative high difference, using unrounded values.

| Method | 1 s | 3 s | 5 s | Passes |
|---|---:|---:|---:|---:|
| Rounded quarter step | −.000012 / −.143586 | −.000165 / −.098269 | −.000281 / −.100821 | 3 |
| P248 | **+.000022** / −.157229 | −.000200 / −.093415 | −.000298 / −.182967 | 2 |
| P264_direct | +.001267 / −.369721 | +.000898 / −.225906 | +.000881 / −.247818 | 0 |
| Nominal label fit | +.001287 / −.371317 | +.000917 / −.226891 | +.000905 / −.248097 | 0 |
| High endpoint | +.002445 / −.537417 | +.001461 / −.284958 | +.001355 / −.305304 | 0 |
| Corrected ordinary median | +.001790 / −.097068 | +.001008 / −.071253 | +.000701 / −.146830 | 0 |

**The stronger reference leaves very little room.** At one second the quarter step wins overall by .000011694. Averaging events equally reverses this to a loss of .000018. The maximum difference after deleting a sequence is +.000158. Deleting one sequence at three seconds can reverse the quarter step as well. P248's five-second win can reverse under deletion. The high improvements survive those checks. No quarter-step or P248 comparison with the pool passes the two simultaneous upper limits here. Against the three distance-supervised equivariant networks, P248 passes only at one second.

## What the deployment sample flagged

All original batched decision checks reproduce from the same histogram inputs. Recomputing the neural predictions on one CPU record at a time revealed larger differences. In [240 P270 calls](../results/step_run/primary/chile/station.csv), 79 P264_direct forecasts differed from their batch counterparts by more than $10^{-6}$, with maximum .02248. In the same sample, 42 quarter steps and 61 P248 predictions differed by more than $10^{-6}$. The maximum for either baseline was below $5\times10^{-7}$. These are absolute record differences. They do not establish a direction for the change in average MAE.

In the first 16-record diagnostic on assignment 2 at one second, four tree outputs differed. On the worst example, the exceedance feature was zero in the batched calculation and about $1.19\times10^{-8}$ on CPU, changing the paths of 14 trees. The issue resembles the [earlier P72 test](stability.md). [An exhaustive replay](protocol-275.md) and [feature refits](protocol-276.md) address it separately. The results above retain the original implementation.

To reproduce these primary comparisons with the completed primary states, use the following commands from this research directory. The extra 12 ordinary networks per fold are a distinct control.

~~~sh
python -m experiments.grid_run --study ../../tailrisk --trained .cache/reproduction/checkpoints \
    --scale full --tags chile --primary-only --work .cache/serve-chile
python -m experiments.step_run chile --scale full --study ../../tailrisk \
    --trained .cache/reproduction/checkpoints --grid .cache/serve-chile/grid/full/primary/chile \
    --work .cache/step-primary
~~~
