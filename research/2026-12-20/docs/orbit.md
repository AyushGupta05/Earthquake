# What a sign flip can and cannot do

Averaging predictions over a symmetry group has a long history. In particular, [Chen, Dobriban and Lee](https://arxiv.org/abs/1907.10905) study orbit averaging in data augmentation. [Test-time augmentation for seismic picking](https://pmc.ncbi.nlm.nih.gov/articles/PMC12693796/) is a related application. Here I tested the original waveform and its negative, plus quarter turns in the horizontal plane on GEOFON.

For predicted values \(r_j\) let \(m\) be their average. A **randomly transformed prediction** has mean absolute error \(R(y)=\sum_j|r_j-y|/k\) at any given outcome. For a threshold \(T\) the entire interval giving \(|a-y|\le R(y)\) for every \(y\ge T\) is
\[
 [m,\ T+R(T)].
\]
The difference is nonincreasing up to \(y=a\) and nondecreasing thereafter by the triangle inequality. The upper constraint follows at \(T\), the lower at large \(y\). The other possible lower constraint \(T-R(T)\le m\) is redundant.

For a nominal posterior \(F\) pooled over the transformed versions, the mean has expected absolute-error savings \(J=2(\sum_j I_F(r_j)/k-I_F(m))\) against that randomized forecast, for \(I_F(x)=\int_{-\infty}^x F(t)\,dt\). Jensen's inequality gives nonnegative savings at every label. With probability density ratios in \([1/\rho,\rho]\), the expected savings are at least \(J/\rho\). I also tested raising the mean until its worst-case excess relative to the mean reaches that budget or the upper endpoint, using the [P2 envelope](method.md). The budget is a lower bound on savings. It need not give the optimizer for the randomized comparator.

The relevant comparison for the project is with the **unmodified** trace. A sign flip can change evidence about source geometry, structure, orientation and selection. The two comparators need not coincide.

| Three-seed free mixture | Overall MAE change at 1 / 3 / 5 s | High-label MAE change at 1 / 3 / 5 s |
|---|---|---|
| GEOFON polarity mean | −.001349 / −.001444 / −.001490 | +.010583 / +.008162 / +.004611 |
| GEOFON polarity with allowance | −.001016 / −.001433 / −.001307 | −.006471 / −.008175 / −.007287 |
| Chile polarity mean | +.002735 / +.001250 / +.000404 | +.142589 / +.038738 / +.028444 |
| Chile polarity with allowance | +.006853 / +.004218 / +.003073 | +.031256 / +.012129 / +.007491 |

The positive changes on Chile rule out promoting this version. Comparisons in [GEOFON](../results/orbit_geofon.csv) and [Chile](../results/orbit_chile.csv) use the identity prediction of each head as its own reference. Each row also measures the gap against the corresponding randomized prediction. The results include one-sided variants and comparisons between pooling points and distributions. These are development tests.
