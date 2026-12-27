# Analytic checks and alignment uncertainty

Read the [original numerical study](EXPERIMENT.md) first. All initial verdicts stand. The limiting calculation and the descriptive alignment check answer different questions.

## A strict reversal in the mathematical limit

The two settings were chosen from preliminary calculations. The code in [certify.py](src/certify.py) verifies the final inequalities using rational arithmetic, including outward bounds for the normal CDFs and both selection thresholds. The decision criterion is the minimax normalized violation defined in the original study. Its sign determines strict feasibility of the joint goal in the limit.

| Setting | Global | Split |
|---|---:|---:|
| Selective | −0.000661 | +0.001122 |
| Broad | +0.003143 | −0.002669 |

The [intervals](results/limit.csv) concern the specified Gaussian limit. They do not bound the approximation error at any finite catalogue size. The unscaled overall margins go to zero. The main calculation involves a near tie in the conditional median and two separated response bands.

## Why the finite approximation deserves caution

The [diagnostic](src/overlap.py) was specified [after the original results](https://github.com/AyushGupta05/Earthquake/blob/6817c080eab5136e4aa2eb9c2d3dae5eac00b763/research/2026-12-27/EXPERIMENT.md#secondary-diagnostic-specified-after-the-results). It reconstructed each original random stream and matched the stored subset and alignment statistics in every trial before using the anchor measurements alone. It introduced no new training outcomes. The prior for each design and the full anchor likelihood give the marginal probability of each shift. The probability C that two posterior draws agree on a row equals the sum of the squared marginal shift probabilities, since different shifts share no rows.

At m=2,039 the mean C in Selective was 0.5436 for Global and 0.5618 for Split. But **50.39%** and **62.07%** of their blocks still had C in [0.1,0.9]. A mean near one half can describe blocks that are individually uncertain, or a mixture of very certain and very uncertain blocks. The two have different consequences for training. Even the average of sqrt(C)−C was still 0.1332 and 0.1417 on a scale from zero to 0.25. The [full table](results/overlap.csv) includes both settings, all sizes and standard errors computed across independent trials after averaging the four blocks within each trial. This pattern is consistent with slow convergence. It does not identify the cause of each finite prediction result.

## Reproduction

Use the environment and original synthetic trial directory from [the experiment notes](EXPERIMENT.md). The first command needs only the Python standard library.

```sh
python -I -S src/certify.py work/results
python -W error src/overlap.py work/trials work/results
```
