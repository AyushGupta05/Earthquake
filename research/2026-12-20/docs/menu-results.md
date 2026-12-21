# How often is a family of decisions incompatible with one distribution?

The [representation theorem](posterior.md) concerns optimal decisions under different weights for large outcomes, subject to constraints tying the predictions at different inputs. [The number of distributions](menu-size.md) explains why the question is different at one cutoff. The [complete test](menu-law.md) allows a separate distribution for each observation, arbitrarily chosen after seeing every decision. These results concern the cost of that reporting interface. They cannot tell us whether a corrected magnitude improves accuracy on new earthquakes.

## Setup

The [P85](protocol-85.md) experiment fits the [shared potential](interval-rule.md) directly to calibration labels with the stated price and no prior penalty. At test a report uses only one prefix. The main pair consists of the conservative anchor and the unscaled tilted forecast from P58 or P69. Also check the full issued forecast and the distance-supervised equivariant median in place of the tilt. Keep the least fitted decision at each price and measure the range up to the greatest solution. T denotes the high-label threshold of the catalogue. Along with an unpriced fit, the menu has prices 2, 5, 7 and 18 at T, and prices 1.5 and 2 at half steps from 1 to T−.5.

Each unit below is a station recording at one deadline. The same underlying records occur at three deadlines. These counts have no independence interpretation.

## Triple obstruction

At an input consider prices 2 at S, 7 at T and 18 at T with S below T. A median below S, then one above S, then one below T can contradict every predictive distribution, including choices from median intervals. A second family uses 1.5, 2 and 5 in the same roles. Count a recording at most once per family and deadline across S. The last two columns allow the full fitted ranges at all three prices. The middle count uses a margin above 0.0000001, and the last above 0.01 magnitude. Margins in this table refer to the sufficient three-price test.

| Networks | Second endpoint | Prices | Least fit | Entire range | Entire range by >.01 |
|---:|---|---|---:|---:|---:|
| 3 | Tilt | 2, 7, 18 | 3,283 | 3,283 | 2,455 |
| 3 | Tilt | 1.5, 2, 5 | 182 | 182 | 72 |
| 3 | Issued | 2, 7, 18 | 871 | 871 | 606 |
| 3 | Issued | 1.5, 2, 5 | 199 | 199 | 64 |
| 3 | Equivariant | 2, 7, 18 | 85,393 | 85,390 | 45,185 |
| 3 | Equivariant | 1.5, 2, 5 | 21 | 21 | 7 |
| 15 | Tilt | 2, 7, 18 | 1,813 | 1,668 | 1,237 |
| 15 | Tilt | 1.5, 2, 5 | 175 | 175 | 39 |
| 15 | Issued | 2, 7, 18 | 294 | 294 | 204 |
| 15 | Issued | 1.5, 2, 5 | 400 | 341 | 116 |
| 15 | Equivariant | 2, 7, 18 | 81,009 | 80,996 | 42,753 |
| 15 | Equivariant | 1.5, 2, 5 | 6 | 6 | 1 |

A higher weight at T was not consistently better than unweighted fitting for the original pair of goals. With three networks the unpriced solution passed 14 of 15 cells against the original mix and 9 against the equal heterogeneous pool. At price 18 these fell to 13 and 4. With 15 networks the corresponding counts were 15 and 9 unpriced, 15 and 7 at 18. Against the issued P69 and P58 forecasts the unpriced solution passed zero cells at either budget. Price 18 passed three and four, respectively. [Three-network tables](../results/witness/three-prefix) and [15-network tables](../results/witness/prefix) retain the other operating points.

## Complete menu

[P86](protocol-86.md) tests the main pair jointly over all prices, with a numerical band of ±0.0000001 in unnormalized probability-mass slack. Exact refers to allowing zero movement in the forecasts. Under a .01 tolerance **each** forecast can change in either direction by .01. With the full fitted range plus a tolerance of 0.0000001 the numbers rejected are 9,676 and 7,713 at three and 15 networks. The maximum discrepancy between the two linear programs on the checked order patterns was below 0.000000000000001. The full counts distinguish strict feasibility from numerical ties.

| Historical budget | Tolerance | Rejected / 11,647,791 | Rejected high / 260,583 | Strict | Ambiguous |
|---|---|---:|---:|---:|---:|
| 3 | Exact | 9,807 | 695 | 11,494,979 | 143,005 |
| 3 | .01 | 7,828 | 563 | 11,599,050 | 40,913 |
| 15 | Exact | 7,730 | 634 | 11,461,601 | 178,460 |
| 15 | .01 | 6,204 | 520 | 11,576,150 | 65,437 |

| Catalogue | All | High | 3 rejected at .01 | Of which high | 15 rejected at .01 | Of which high |
|---|---:|---:|---:|---:|---:|---:|
| GEOFON | 93,060 | 1,686 | 21 | 2 | 33 | 6 |
| Chile | 1,516,998 | 309 | 236 | 14 | 195 | 3 |
| INSTANCE | 3,477,747 | 5,271 | 3,702 | 227 | 2,877 | 229 |
| STEAD | 2,990,682 | 5,028 | 3,869 | 320 | 3,099 | 282 |
| CWA | 3,569,304 | 248,289 | 0 | 0 | 0 | 0 |

At .01 the fraction of high-label decisions affected in STEAD was 6.36% with three networks and 5.61% with 15. The pooled fraction across catalogues is far lower because Taiwan supplies most high labels and has no detected conflict on this particular pair. This result is sensitive to the choice of second endpoint, as the previous table shows.

[P87](protocol-87.md) grouped cutoffs by which ones can share a law, with the ordinary decision included in every group. Counting ambiguous solves as feasible, one case on three networks and four on 15 networks required **three** laws at exact precision. At .01 there were zero and one. All remaining rejected cases needed two. None of the three-law cases was a high label. These are counts on the fitted finite menus. The [worst-case construction](menu-size.md) allows far larger numbers.

Separate training gave different frequencies. On GEOFON the .01 results were 184 conflicts including 29 high with three networks, and 135 including 26 high with 15. In Chile the corresponding numbers were 295 including seven, and 468 including 20. See [law checks](../results/law) and [counts by number of laws](../results/law_size).

## Can the conflict be used to correct an estimate?

**The direct test failed.** [P88](protocol-88.md) started at P82 and allowed a positive move toward the price-18 action when the .01 test rejected. A deterministic cap protected large labels and four binary thresholds. On historical replay the three-network version changed 7,815 reports and helped 562 high-label reports. It reduced high MAE in ten cells, raising all-record MAE in each of those ten. Five others had no change. At 15 networks it changed 6,196 reports, helped 520 high-label reports, reduced high MAE in nine cells and raised all-record MAE in ten. Both scored 0/15 joint gains against their starting point.

| Networks | Selector | Joint gains vs P82 | Total increase in absolute error | High-label saving | Movement |
|---:|---|---:|---:|---:|---:|
| 3 | P88 | 0 | 1,171.50 | 165.92 | 2,179.27 |
| 3 | Magnitude | 0 | 798.76 | 341.07 | 1,714.62 |
| 3 | Constant fraction | 2 | 72.13 | 33.04 | 1,688.48 |
| 3 | All | 3 | 11,153.61 | 8,035.00 | 115,272.06 |
| 15 | P88 | 0 | 661.52 | 132.75 | 1,443.47 |
| 15 | Magnitude | 0 | 484.53 | 262.30 | 1,140.11 |
| 15 | Constant fraction | 5 | 23.93 | 19.84 | 1,138.00 |
| 15 | All | 3 | 6,387.60 | 6,009.70 | 99,119.43 |

These are sums over recordings and deadlines. The constant fraction and magnitude selectors match movement on the calibration panel. Their actual movement can drift when transferred. The magnitude selector saved more high-label error per unit moved than the incompatibility signal at both budgets. Using the latter as an automatic trigger would sacrifice the overall-error requirement. [All controls](../results/signal) include threshold outcomes and per-cell comparisons.

## Correction to a secondary comparison

The three-network P79 expert control was calibrated with one equivariant member and originally evaluated with the three-member average. The P85 equivariant secondary comparison inherited the mismatch during development. Both now use the same designated third member throughout. Comparing the old and repaired P79 outputs across five historical catalogues and the separate GEOFON pilot changed the six expert arrays. The 78 other stored arrays were identical. All other control and primary score rows were checked for equality. Chile's separate three-network P79 was run after this fix. P85's main pair and the P86–88 complete-menu results use the tilted forecast independently of that secondary endpoint.
