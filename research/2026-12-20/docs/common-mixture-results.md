# A common mixture is a much stronger requirement than ordered forecasts

[Plan](protocol-244.md) · [Worst-case theorem](mixture-price.md) · [Algorithm and small witness result](common-mixture.md) · [Code](../experiments/common_mixture.py) · [Audit](../experiments/common_mixture_audit.py)

Across 9,600 pilot forecast menus, requiring nondecreasing reports raised the objective based on the two largest model regrets in only **66** menus. Requiring one fixed mixture of the five distributions to generate the entire menu raised it in **6,610**. The second restriction increased worst relative regret by an average of **16.97%**. The calculation concerns model-based excess loss. It does not establish a change in MAE against earthquake labels.

We reuse the [P236](reversal-results.md) five distributions at each station. The 17 prices multiply the loss on high labels by factors between 1 and 256. Each report is a weighted median of the issued distribution. We permit the best choice at ties subject to order. Mixture weights may depend on the signal and deadline and must stay fixed across the prices. We compare with choosing the best robust report separately for each price. Here we use masses at the 101 bin centers. A continuous distribution would give different opportunities for ties.

## Empirical factors

The factor is the largest ratio at any of the 17 prices, averaged across the [pilot](../results/common_mixture/pilot) menus or maximized as indicated. We count an extra cost above $10^{-6}$ in the ratio. The equal mixture permits the same favorable tie convention. We sampled the first 128 draws before sorting the previously specified outcome-independent sample in each fold, catalogue and deadline. There are 1,920 menus per catalogue. Rows reuse signals.

| Objective | Order costs extra | Mixture costs extra | More than 10% extra | Mean factor | Maximum | Equal mixture mean |
|---|---:|---:|---:|---:|---:|---:|
| Worst, raw | 0 | 8,809 | 8,353 | 1.459 | 2.388 | 1.880 |
| Two largest, raw | 66 | 6,610 | 4,973 | 1.170 | 1.927 | 1.319 |
| All five, raw | 0 | 0 | 0 | 1 | 1 | 1 |
| Worst, normalized | 0 | 8,809 | 8,343 | 1.482 | 2.679 | 1.911 |
| Two largest, normalized | 84 | 6,624 | 4,877 | 1.176 | 2.234 | 1.385 |
| All five, normalized | 0 | 421 | 35 | 1.001 | 1.310 | 1.091 |

For the raw two-largest objective, 6,609 of the menus cost more even **after** accounting for order. The largest ratio came from INSTANCE at five seconds and a price of 192. At that price the average weighted absolute excess over the two most dissatisfied models went from .01093 to about .02107. The mean across menus of the largest absolute increase was .02105. The largest absolute increase across the panel was 3.1493. High price multipliers inflate raw values. Under normalization we divide losses by each law's own expected price before computing regrets. The corresponding mean largest increase was .00969. The relative and absolute statistics can have different maximizing menus.

| Raw, two largest | Menus with extra cost | Mean factor | Maximum | Equal mixture mean |
|---|---:|---:|---:|---:|
| [GEOFON](../results/common_mixture/pilot/geofon.csv) | 1,587 | 1.184 | 1.866 | 1.382 |
| [Chile](../results/common_mixture/pilot/chile.csv) | 665 | 1.078 | 1.889 | 1.153 |
| [INSTANCE](../results/common_mixture/pilot/instance.csv) | 1,404 | 1.159 | 1.927 | 1.309 |
| [STEAD](../results/common_mixture/pilot/stead.csv) | 1,080 | 1.144 | 1.882 | 1.219 |
| [CWA](../results/common_mixture/pilot/cwa.csv) | 1,874 | 1.283 | 1.883 | 1.531 |
| [Full GEOFON](../results/common_mixture/full/geofon.csv) | 1,566 | 1.184 | 1.896 | 1.361 |

The aggregate raw sum is a useful identity. The equal prior optimizes that objective at every price, since subtracting each law's minimum does not change the optimizer. The same statement need not hold after separate normalization. For the worst scenario alone, cost can be substantial even though order holds automatically. The [proposed sharp bound](mixture-price.md) for five models using raw regret is 5 for the worst scenario and 2.5 for the two largest. The empirical costs are smaller. The largest verified weighted-quantile first-order residual for the fitted mixture, divided by total price weight, was below $1.1\times10^{-11}$ across the two panels.

## Independent checks

* [2,048 random problems](../results/mixture_checks/random.csv) with two or three laws. We directly integrated quantile loss, intersected slope equations and simplex boundaries, and evaluated all vertices of the resulting arrangement. Across problems this generated 20,092 feasible candidate vertices including repetitions. At a vertex all optimal reports from an incident cell remain optimal. We tested every relevant knot and pairwise line crossing. A separate joint epigraph program checked the order restriction with the minimizing mixture held fixed. The maximum discrepancy in factors was below $1.71\times 10^{-13}$. Common mixtures cost more than ordering alone in 573 cases.
* [960 block constructions](../results/mixture_checks/blocks.csv) with two to eight laws. The largest factor was 7.9993. In all 42 raw maximum-norm cases where the numbers of prices and laws were identical, deleting **any one price** reduced the required factor to one. Every smaller subcollection is then feasible too.
* [60 normalization examples](../results/mixture_checks/growth.csv) included positive and negative powers of total weight. Two laws, two prices and one cutoff sufficed for factors up to 33. The construction uses very large price ranges to expose worst-case behavior.
* A direct feasibility-only LP first returned an inconclusive status. A Chile case later exposed a numerical ambiguity between nearly flat slopes and a true repeated tie. The [algorithm note](common-mixture.md#numerical-issue-with-repeated-ties) explains the revisions. All reported results come from rerunning the revised solver.

## Reproduce

~~~sh
python -m experiments.mixture_checks --trials 2048
# Once the P67 primary fits are available
python -m experiments.common_mixture_audit geofon chile instance stead cwa --scale pilot
python -m experiments.common_mixture_audit geofon --scale full
~~~

The [independent checks](../experiments/mixture_checks.py) do not require earthquake data. The audit requires the same private inputs as the [full training instructions](fresh.md).
