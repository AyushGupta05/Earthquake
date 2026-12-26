# Can the theorem apply to the existing earthquake forecasts?

26 December 2026 · Post-gate deduction from [the published table](correction-results.md) and [the sample theorem](correction-theory.md)

**Ten of fifteen historical cases contradict a necessary condition.** Seven are above the permitted range. Three are below it because B helps too much on overall MAE for this particular normalization. In five cases this calculation cannot decide. The proposed theorem is restrictive. The empirical gate remains fixed. The calculation needs only printed numbers. It does not fit a rule, read a held-out label or change the experimental decision.

Use the full CatBoost MAE forecast as $b$ and the full B forecast as $f$. Every record is eligible to switch. Equivalently, an ineligible record must already have identical forecasts. The deduction applies to any prospective grouping of these eligible records. Masking the challenger on a subset with different predictions changes the full-switch loss and is outside this comparison.

## A necessary range from three numbers and prevalence

Write $O_b,O_f$ for ordinary MAE in a target environment, $T_b$ for its baseline high MAE and $\pi$ for its high frequency. Define

$$
Z=\frac{O_f-O_b}{\pi T_b}.
$$

If $T_b=0$, a strictly positive saving is already impossible. For $T_b>0$ either version of the theorem requires

$$
-\frac{1914}{635}\le Z\le\frac{53}{30}
\qquad\text{or approximately}\qquad
-3.01418\le Z\le1.76667 .
$$

This bound uses no fitted coefficient or estimated group boundary. It holds for every $K$, every admissible source distribution and every choice of positive unit $h$. To see why, let $S=\{i:a_i>\eta\}$, $v=|S|/K$ and $\rho=K^{-1}\sum_{i\in S}a_i$. The finite set $S$ is one of the required upper levels. By $a_i\le5/2$ and the unit mean,

$$
v\ge v_*=\frac{1-\eta}{5/2-\eta},\qquad
\rho\ge 1-\eta(1-v)\ge\rho_*=\tfrac52 v_*.
$$

The high saving from switching on $S$ is at least $h\rho$ and cannot exceed $T_b$, since all remaining absolute errors are nonnegative. Consequently $h/T_b\le1/\rho_*$. The bounded full-switch costs and the ordinary margin on $S$ imply

$$
-3\le K^{-1}\sum_i C_i=\frac{O_f-O_b}{\pi h}
\le -\gamma v + 3(1-v)\le3-(3+\gamma)v_*.
$$

Multiply the two outer bounds by the positive factor $h/T_b$. Both upper endpoints before scaling are positive. Substitution gives the following individual bounds, and their union gives the range above.

| Class | $v_*$ | $\rho_*$ | Minimum $Z$ | Maximum $Z$ |
|---|---:|---:|---:|---:|
| I | $2/5$ | $1$ | $-3$ | $53/30$ |
| II | $127/319$ | $635/638$ | $-1914/635$ | $2177/1270$ |

### Are those endpoints an artifact of the proof?

Both endpoints in each row are attainable in the general grouped problem. Use a source identical to the target and $p=\pi=1/8$, $h=1$. Choose $K=5$ with two active groups in I or $K=319$ with 127 active groups in II. Set the active $a_i$ to $5/2$ and all others to $\eta$. This gives the required mean. Let $r_i=a_i$ on the active groups and zero elsewhere. For the upper endpoint choose $c_i=-\gamma$ on active groups, $3$ elsewhere. For the lower endpoint set every $c_i=-3$.

Use distinct covariate types with fixed forecasts. On high rows of mass $pa_i/K$ per group set $Y=1$ and $(b,f)=(0,1)$ for active groups, $(1,1)$ elsewhere. The high event is $Y\ge1$. These rows give $R_i=r_i$ and contribute $-r_i$ to the normalized ordinary cost. In group $i$ add low rows with $Y=0$ of mass $p|c_i+r_i|/K$. Choose $(b,f)=(0,1)$ for a positive difference $c_i+r_i$, $(1,0)$ for a negative one. Fill any remaining probability with eligible low rows with both forecasts zero. Total mass before filling is at most $5p$. All forecast values are functions of the covariate type.

The resulting cost is exactly $C_i=c_i$, the baseline high MAE is $\rho_*$ and the only required nonempty level set is the active set. This realizes both endpoints. There is no implication that passing this one necessary check proves all the assumptions.

## Applying the bound without re-scoring

For example, at one second GEOFON has 562 high recordings out of 31,020. The five-decimal control table reports $O_b=0.49215$, $O_f=0.56435$ and $T_b=1.51833$. The ratio is about 2.62. The upper limit is 1.77 even if the grouping and unit could be chosen with full knowledge of the outcomes.

For every row, let $e=0.000005$. Take both endpoints $(O_f-O_b)\pm2e$ for the numerator and $\pi(T_b\pm e)$ for the denominator, keeping the prevalence exactly equal to the printed count ratio. Bound all four quotients using rational arithmetic, then round the lower endpoint down and the upper endpoint up to three decimals. The intervals describe printing uncertainty only. Sampling uncertainty is separate.

| Historical target | Lower | Upper | Compared with the necessary range |
|---|---:|---:|---|
| GEOFON 1 s | 2.624 | 2.626 | Above |
| GEOFON 3 s | 2.612 | 2.613 | Above |
| GEOFON 5 s | 2.694 | 2.696 | Above |
| Chile 1 s | 6.939 | 7.008 | Above |
| Chile 3 s | 17.287 | 17.390 | Above |
| Chile 5 s | 23.257 | 23.341 | Above |
| INSTANCE 1 s | -4.012 | -4.001 | Below |
| INSTANCE 3 s | -8.651 | -8.639 | Below |
| INSTANCE 5 s | -8.927 | -8.912 | Below |
| STEAD 1 s | 3.631 | 3.646 | Above |
| STEAD 3 s | 0.393 | 0.409 | Undecided |
| STEAD 5 s | -0.144 | -0.128 | Undecided |
| Taiwan 1 s | -0.024 | -0.023 | Undecided |
| Taiwan 3 s | 0.031 | 0.032 | Undecided |
| Taiwan 5 s | 0.060 | 0.062 | Undecided |

This treats each old set of recordings as an empirical distribution with its original record weighting. The statements about that distribution are arithmetic. The calculation gives no confidence level for an unknown future distribution. In particular, INSTANCE is excluded because of the absolute cost bound even though full B is genuinely better on these old rows. The theorem has a restrictive assumption in **both** directions.

For a different pair of forecasts, the same inequality is a cheap reason to stop before trying to estimate group probabilities or collect new samples. For the current full pair there is no justification for a 15-case empirical guarantee based on this theorem.
