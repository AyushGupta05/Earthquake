# B · B_positive_D on all five historical catalogues

**Close the model search.** The primary forecast passes against all three historical references in 14/15 cases. It reaches a protected 5% gain in 7/15. Both signs survive all single-sequence omissions in 12/15. The five catalogues were used in development. The Chile entries are historical.

[Protocol](wave-protocol.md) · [Controls](wave-controls.md) · [Definitions](wave-inference.md) · [Public verification](wave-public.md)

A pass requires strictly lower MAE on true high magnitudes and no greater overall MAE. The thresholds are 6 in Northern Chile, 7 in GEOFON and 5 elsewhere. The windows end 1, 3 and 5 seconds after the supplied P pick. Each case pools the same test recordings across five folds. Decisions precede rounding.

| Development criterion | Observed | Required |
| --- | ---: | ---: |
| Historical | 14 | 15 |
| At least 5% against all three | 7 | 10 |
| Same inputs, ordinary MAE, RMSE and C | 0 | 9 |
| Representation controls | 2 | 9 |
| Catalogues with representation wins | 2 | 4 |

D averages ordinary MAE, RMSE and a high-weighted MAE tree. C replaces the last with another ordinary MAE fit. In the tables, tree denotes the expanded CatBoost MAE reference. Mixture and pool are the two original neural references. Paired values give **overall / high MAE** in magnitude units.

## Primary and historical references

| Catalogue | s | Tree | Mixture | Pool | Primary |
| --- | ---: | ---: | ---: | ---: | ---: |
| N. Chile | 1 | 0.23796 / 1.44313 | 0.24881 / 2.26791 | 0.25023 / 2.10319 | 0.23318 / 1.44081 |
| N. Chile | 3 | 0.20376 / 0.96554 | 0.22071 / 2.15054 | 0.21839 / 1.75999 | 0.19180 / 0.88849 |
| N. Chile | 5 | 0.19651 / 1.19895 | 0.21821 / 2.13622 | 0.21518 / 1.69369 | 0.17756 / 1.00195 |
| GEOFON | 1 | 0.49215 / 1.51833 | 0.57520 / 1.71743 | 0.57597 / 1.66984 | 0.48690 / 1.47037 |
| GEOFON | 3 | 0.42002 / 1.19687 | 0.51077 / 1.52639 | 0.51072 / 1.47651 | 0.41539 / 1.15540 |
| GEOFON | 5 | 0.39101 / 1.00244 | 0.48337 / 1.43169 | 0.48015 / 1.36664 | 0.38613 / 0.98914 |
| INSTANCE | 1 | 0.37881 / 1.25986 | 0.37724 / 1.77386 | 0.37516 / 1.66051 | 0.36461 / 1.24096 |
| INSTANCE | 3 | 0.35479 / 1.15932 | 0.34945 / 1.61430 | 0.34313 / 1.49983 | 0.32555 / 0.95916 |
| INSTANCE | 5 | 0.33340 / 0.99269 | 0.33709 / 1.57288 | 0.32840 / 1.45578 | 0.30102 / 0.82255 |
| STEAD | 1 | 0.29315 / 0.83045 | 0.32076 / 1.37573 | 0.32154 / 1.25528 | 0.28570 / 0.86229 |
| STEAD | 3 | 0.26879 / 0.80180 | 0.28378 / 1.29831 | 0.27920 / 1.13095 | 0.24900 / 0.70673 |
| STEAD | 5 | 0.25064 / 0.78786 | 0.26990 / 1.29203 | 0.26332 / 1.10688 | 0.22753 / 0.68884 |
| Taiwan | 1 | 0.49823 / 0.95208 | 0.51116 / 1.09437 | 0.51162 / 1.09519 | 0.48587 / 0.94105 |
| Taiwan | 3 | 0.42982 / 0.76324 | 0.45242 / 0.87312 | 0.45165 / 0.89117 | 0.41055 / 0.72803 |
| Taiwan | 5 | 0.40745 / 0.71782 | 0.43388 / 0.82900 | 0.43412 / 0.84454 | 0.38425 / 0.67336 |

## Which comparisons pass?

Historical requires both signs against each reference. At 5% adds the required relative high reduction. Stable retains both signs against all three after each single-sequence omission. The last two columns test the matched heads and representations.

| Catalogue | s | Historical | At 5% | Stable | Heads | Representations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| N. Chile | 1 | yes | no | no | no | no |
| N. Chile | 3 | yes | yes | yes | no | no |
| N. Chile | 5 | yes | yes | yes | no | no |
| GEOFON | 1 | yes | no | yes | no | yes |
| GEOFON | 3 | yes | no | yes | no | no |
| GEOFON | 5 | yes | no | yes | no | no |
| INSTANCE | 1 | yes | no | no | no | yes |
| INSTANCE | 3 | yes | yes | yes | no | no |
| INSTANCE | 5 | yes | yes | yes | no | no |
| STEAD | 1 | no | no | no | no | no |
| STEAD | 3 | yes | yes | yes | no | no |
| STEAD | 5 | yes | yes | yes | no | no |
| Taiwan | 1 | yes | no | yes | no | no |
| Taiwan | 3 | yes | no | yes | no | no |
| Taiwan | 5 | yes | yes | yes | no | no |

## Matched heads on exactly the same representation

| Catalogue | s | MAE | RMSE | C | D |
| --- | ---: | ---: | ---: | ---: | ---: |
| N. Chile | 1 | 0.23390 / 1.52231 | 0.23509 / 1.48445 | 0.23294 / 1.51308 | 0.23318 / 1.44081 |
| N. Chile | 3 | 0.19264 / 0.93650 | 0.19301 / 0.94404 | 0.19140 / 0.95421 | 0.19180 / 0.88849 |
| N. Chile | 5 | 0.17839 / 1.11148 | 0.17829 / 1.03327 | 0.17706 / 1.09123 | 0.17756 / 1.00195 |
| GEOFON | 1 | 0.49079 / 1.52429 | 0.48893 / 1.41451 | 0.48695 / 1.48752 | 0.48690 / 1.47037 |
| GEOFON | 3 | 0.41982 / 1.20949 | 0.41437 / 1.10221 | 0.41468 / 1.17111 | 0.41539 / 1.15540 |
| GEOFON | 5 | 0.38988 / 1.02759 | 0.38460 / 0.94960 | 0.38527 / 1.00398 | 0.38613 / 0.98914 |
| INSTANCE | 1 | 0.37039 / 1.19443 | 0.36079 / 1.37080 | 0.36401 / 1.25543 | 0.36461 / 1.24096 |
| INSTANCE | 3 | 0.33032 / 0.93488 | 0.32207 / 1.04609 | 0.32424 / 0.95984 | 0.32555 / 0.95916 |
| INSTANCE | 5 | 0.30562 / 0.79297 | 0.29633 / 0.90992 | 0.29949 / 0.83299 | 0.30102 / 0.82255 |
| STEAD | 1 | 0.28900 / 0.83612 | 0.28059 / 0.91731 | 0.28354 / 0.86139 | 0.28570 / 0.86229 |
| STEAD | 3 | 0.25266 / 0.68894 | 0.24476 / 0.74240 | 0.24718 / 0.70260 | 0.24900 / 0.70673 |
| STEAD | 5 | 0.23113 / 0.67619 | 0.22440 / 0.72239 | 0.22601 / 0.68859 | 0.22753 / 0.68884 |
| Taiwan | 1 | 0.49144 / 0.92815 | 0.48223 / 0.97823 | 0.48633 / 0.94263 | 0.48587 / 0.94105 |
| Taiwan | 3 | 0.41553 / 0.72305 | 0.40791 / 0.74984 | 0.41104 / 0.72983 | 0.41055 / 0.72803 |
| Taiwan | 5 | 0.38937 / 0.67016 | 0.38175 / 0.69156 | 0.38469 / 0.67494 | 0.38425 / 0.67336 |

## All references compared directly with the primary forecast

Each row counts cases out of 15. A win in one column and a win in another can occur on different cases. Both at 5% and Both after deletions each also require the original joint pass. Deletion stability checks signs without reimposing the 5% margin. Historical implementations and internal candidates are described in the [historical audit](wave-history.md).

| Reference | Overall held | Tail lower | Both | Both at 5% | Both after deletions |
| --- | ---: | ---: | ---: | ---: | ---: |
| catExpandedMAE | 15 | 14 | 14 | 7 | 12 |
| mix | 15 | 15 | 15 | 15 | 15 |
| pool | 15 | 15 | 15 | 15 | 15 |
| catExpandedRMSE | 15 | 12 | 12 | 11 | 11 |
| AMAG | 15 | 15 | 15 | 15 | 15 |
| A_F_D | 13 | 11 | 10 | 2 | 10 |
| A_F_mae | 15 | 14 | 14 | 4 | 12 |
| A_F_rmse | 12 | 12 | 10 | 9 | 8 |
| A_X_D | 15 | 11 | 11 | 8 | 10 |
| A_pair_D | 14 | 11 | 11 | 4 | 11 |
| B_positive_C | 4 | 12 | 4 | 0 | 4 |
| B_positive_direct | 15 | 14 | 14 | 14 | 14 |
| B_positive_mae | 15 | 6 | 6 | 3 | 6 |
| B_positive_rmse | 4 | 12 | 3 | 1 | 3 |
| B_signed_C | 4 | 11 | 4 | 0 | 4 |
| B_signed_D | 6 | 5 | 2 | 0 | 1 |
| B_signed_mae | 15 | 6 | 6 | 3 | 6 |
| CREIME | 15 | 11 | 11 | 11 | 11 |
| DenseWeight | 15 | 9 | 9 | 9 | 9 |
| LDS | 15 | 8 | 8 | 5 | 6 |
| MagNet | 15 | 15 | 15 | 15 | 15 |
| P248 | 14 | 9 | 8 | 7 | 6 |
| P274 | 15 | 3 | 3 | 2 | 3 |
| bonferroni | 15 | 15 | 15 | 15 | 15 |
| empirical | 15 | 8 | 8 | 8 | 8 |
| ordinary | 14 | 15 | 14 | 14 | 13 |
| pareto | 15 | 15 | 15 | 15 | 15 |
| plain | 15 | 13 | 13 | 12 | 12 |
| raw_bmc | 15 | 1 | 1 | 0 | 1 |
| raw_both | 15 | 7 | 7 | 5 | 7 |
| raw_fds | 15 | 12 | 12 | 11 | 12 |
| raw_lds | 15 | 0 | 0 | 0 | 0 |
| raw_mae | 15 | 10 | 10 | 9 | 10 |
| raw_mse | 15 | 9 | 9 | 8 | 8 |

## Paired changes versus the tree

Changes subtract the reference from the primary MAE. Negative favors the primary. Gain is the percentage by which high MAE fell, so positive favors the primary. Intervals are 2.5th and 97.5th percentiles over 2,000 resamples of whole sequences within folds. Stable checks both signs after every single-sequence omission. Joint % is the share of nonempty draws passing both signs. The forecasts stay fixed. In INSTANCE two folds each contain one sequence. They keep [44.27% of records and 47.64% of high records fixed](wave-exposure.md) in every draw. These summaries do not measure variation across training draws or guarantee a future result.

| Catalogue | s | Overall Δ | Interval | High Δ | Interval | Gain % | Pass | Stable | Joint % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N. Chile | 1 | -0.00478 | [-0.00545, -0.00383] | -0.00232 | [-0.05608, +0.05952] | +0.16 | yes | no | 52.18 |
| N. Chile | 3 | -0.01196 | [-0.01408, -0.00978] | -0.07705 | [-0.13611, -0.01781] | +7.98 | yes | yes | 98.95 |
| N. Chile | 5 | -0.01895 | [-0.02242, -0.01573] | -0.19700 | [-0.38579, -0.09296] | +16.43 | yes | yes | 100.00 |
| GEOFON | 1 | -0.00525 | [-0.00725, -0.00319] | -0.04796 | [-0.06194, -0.03338] | +3.16 | yes | yes | 100.00 |
| GEOFON | 3 | -0.00463 | [-0.00666, -0.00259] | -0.04147 | [-0.06024, -0.02358] | +3.46 | yes | yes | 100.00 |
| GEOFON | 5 | -0.00488 | [-0.00745, -0.00241] | -0.01330 | [-0.02958, +0.00597] | +1.33 | yes | yes | 91.10 |
| INSTANCE | 1 | -0.01420 | [-0.01523, -0.01329] | -0.01890 | [-0.06158, +0.01302] | +1.50 | yes | no | 86.20 |
| INSTANCE | 3 | -0.02924 | [-0.03160, -0.02746] | -0.20016 | [-0.29164, -0.12642] | +17.27 | yes | yes | 100.00 |
| INSTANCE | 5 | -0.03239 | [-0.03592, -0.02980] | -0.17014 | [-0.23920, -0.11684] | +17.14 | yes | yes | 100.00 |
| STEAD | 1 | -0.00745 | [-0.00840, -0.00658] | +0.03184 | [+0.01400, +0.04884] | -3.83 | no | no | 0.20 |
| STEAD | 3 | -0.01979 | [-0.02111, -0.01861] | -0.09507 | [-0.13062, -0.06147] | +11.86 | yes | yes | 100.00 |
| STEAD | 5 | -0.02311 | [-0.02466, -0.02177] | -0.09902 | [-0.12823, -0.06879] | +12.57 | yes | yes | 100.00 |
| Taiwan | 1 | -0.01236 | [-0.01466, -0.00996] | -0.01103 | [-0.01447, -0.00756] | +1.16 | yes | yes | 100.00 |
| Taiwan | 3 | -0.01927 | [-0.02215, -0.01632] | -0.03522 | [-0.04028, -0.02908] | +4.61 | yes | yes | 100.00 |
| Taiwan | 5 | -0.02320 | [-0.02674, -0.01992] | -0.04446 | [-0.05280, -0.03619] | +6.19 | yes | yes | 100.00 |

## Influence of individual sequences versus the tree

Largest % gives the largest share of high recordings from one sequence. Empty draws and empty omissions have no high recordings. Successful omissions must pass both signs. Worst is the largest primary-minus-tree difference after an omission. Influence is the largest absolute change to that difference from omitting one sequence. The four extrema can occur on different omissions.

| Catalogue | s | Sequences | High sequences | Largest % | Empty draws | Successful omissions | Empty omissions | Worst overall Δ | Worst high Δ | Overall influence | High influence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N. Chile | 1 | 7774 | 8 | 27.18 | 1 | 7770 | 0 | -0.00446 | +0.01994 | 0.00032 | 0.02226 |
| N. Chile | 3 | 7774 | 8 | 27.18 | 1 | 7774 | 0 | -0.01100 | -0.06393 | 0.00095 | 0.01408 |
| N. Chile | 5 | 7774 | 8 | 27.18 | 1 | 7774 | 0 | -0.01733 | -0.16542 | 0.00162 | 0.05312 |
| GEOFON | 1 | 1564 | 46 | 7.65 | 0 | 1564 | 0 | -0.00496 | -0.04508 | 0.00029 | 0.00288 |
| GEOFON | 3 | 1564 | 46 | 7.65 | 0 | 1564 | 0 | -0.00432 | -0.03806 | 0.00031 | 0.00341 |
| GEOFON | 5 | 1564 | 46 | 7.65 | 0 | 1564 | 0 | -0.00449 | -0.01064 | 0.00039 | 0.00607 |
| INSTANCE | 1 | 19460 | 11 | 28.29 | 0 | 19458 | 0 | -0.01380 | +0.00969 | 0.00052 | 0.02859 |
| INSTANCE | 3 | 19460 | 11 | 28.29 | 0 | 19460 | 0 | -0.02821 | -0.10757 | 0.00103 | 0.09259 |
| INSTANCE | 5 | 19460 | 11 | 28.29 | 0 | 19460 | 0 | -0.03081 | -0.08939 | 0.00211 | 0.08076 |
| STEAD | 1 | 145128 | 456 | 2.98 | 0 | 0 | 0 | -0.00721 | +0.03581 | 0.00024 | 0.00397 |
| STEAD | 3 | 145128 | 456 | 2.98 | 0 | 145128 | 0 | -0.01955 | -0.08782 | 0.00024 | 0.00725 |
| STEAD | 5 | 145128 | 456 | 2.98 | 0 | 145128 | 0 | -0.02267 | -0.09332 | 0.00045 | 0.00570 |
| Taiwan | 1 | 700 | 103 | 7.40 | 0 | 700 | 0 | -0.01104 | -0.01036 | 0.00132 | 0.00096 |
| Taiwan | 3 | 700 | 103 | 7.40 | 0 | 700 | 0 | -0.01839 | -0.03414 | 0.00089 | 0.00131 |
| Taiwan | 5 | 700 | 103 | 7.40 | 0 | 700 | 0 | -0.02203 | -0.04167 | 0.00117 | 0.00279 |

## Event weighting and the quality screen

Event columns average within each eligible event first. Clean columns restrict the record-level calculation to the P67 quality screen. Each entry is overall / high MAE. The main decision uses all retained records.

| Catalogue | s | Tree event | Primary event | Tree clean | Primary clean |
| --- | ---: | ---: | ---: | ---: | ---: |
| N. Chile | 1 | 0.23243 / 1.52436 | 0.22901 / 1.52615 | 0.23790 / 1.44313 | 0.23313 / 1.44081 |
| N. Chile | 3 | 0.20006 / 0.95464 | 0.18819 / 0.88687 | 0.20370 / 0.96554 | 0.19174 / 0.88849 |
| N. Chile | 5 | 0.19429 / 1.21064 | 0.17478 / 0.99476 | 0.19645 / 1.19895 | 0.17750 / 1.00195 |
| GEOFON | 1 | 0.47869 / 1.48111 | 0.47956 / 1.44818 | 0.49217 / 1.51833 | 0.48693 / 1.47037 |
| GEOFON | 3 | 0.40680 / 1.17642 | 0.40457 / 1.13539 | 0.42002 / 1.19687 | 0.41538 / 1.15540 |
| GEOFON | 5 | 0.37842 / 0.98581 | 0.37555 / 0.97702 | 0.39100 / 1.00244 | 0.38613 / 0.98914 |
| INSTANCE | 1 | 0.41346 / 1.25278 | 0.39800 / 1.20815 | 0.37881 / 1.25986 | 0.36461 / 1.24096 |
| INSTANCE | 3 | 0.39204 / 1.16424 | 0.35617 / 0.92989 | 0.35479 / 1.15932 | 0.32555 / 0.95916 |
| INSTANCE | 5 | 0.37448 / 0.97842 | 0.33298 / 0.78814 | 0.33340 / 0.99269 | 0.30102 / 0.82255 |
| STEAD | 1 | 0.29099 / 0.80939 | 0.28338 / 0.86131 | 0.29315 / 0.83045 | 0.28570 / 0.86229 |
| STEAD | 3 | 0.26752 / 0.76930 | 0.24803 / 0.71600 | 0.26878 / 0.80180 | 0.24900 / 0.70673 |
| STEAD | 5 | 0.24987 / 0.76549 | 0.22765 / 0.69934 | 0.25064 / 0.78786 | 0.22753 / 0.68884 |
| Taiwan | 1 | 0.75497 / 0.96918 | 0.71333 / 0.95766 | 0.49774 / 0.95026 | 0.48530 / 0.93892 |
| Taiwan | 3 | 0.63872 / 0.78625 | 0.58031 / 0.75336 | 0.42936 / 0.76173 | 0.40990 / 0.72614 |
| Taiwan | 5 | 0.60272 / 0.74281 | 0.54160 / 0.70144 | 0.40699 / 0.71663 | 0.38370 / 0.67194 |

## Misses and false positives at the magnitude threshold

High and lower are the denominators for misses and false positives respectively. Changes subtract the tree count from the primary count. Positive means more mistakes. All observations here are already detected earthquake records. No live alert rate follows.

| Catalogue | s | High | Lower | Tree misses | Primary misses | Δ | Tree false | Primary false | Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N. Chile | 1 | 103 | 505563 | 90 | 96 | +6 | 10 | 5 | -5 |
| N. Chile | 3 | 103 | 505563 | 72 | 73 | +1 | 20 | 8 | -12 |
| N. Chile | 5 | 103 | 505563 | 91 | 89 | -2 | 8 | 8 | +0 |
| GEOFON | 1 | 562 | 30458 | 560 | 553 | -7 | 2 | 4 | +2 |
| GEOFON | 3 | 562 | 30458 | 542 | 552 | +10 | 14 | 15 | +1 |
| GEOFON | 5 | 562 | 30458 | 506 | 512 | +6 | 24 | 20 | -4 |
| INSTANCE | 1 | 1757 | 1157492 | 1581 | 1696 | +115 | 182 | 47 | -135 |
| INSTANCE | 3 | 1757 | 1157492 | 1562 | 1587 | +25 | 150 | 90 | -60 |
| INSTANCE | 5 | 1757 | 1157492 | 1453 | 1457 | +4 | 176 | 127 | -49 |
| STEAD | 1 | 1676 | 995218 | 1403 | 1494 | +91 | 149 | 74 | -75 |
| STEAD | 3 | 1676 | 995218 | 1315 | 1328 | +13 | 217 | 119 | -98 |
| STEAD | 5 | 1676 | 995218 | 1349 | 1332 | -17 | 240 | 92 | -148 |
| Taiwan | 1 | 82763 | 1107005 | 58464 | 57221 | -1243 | 17095 | 16407 | -688 |
| Taiwan | 3 | 82763 | 1107005 | 48672 | 45485 | -3187 | 16658 | 17001 | +343 |
| Taiwan | 5 | 82763 | 1107005 | 46838 | 42848 | -3990 | 16153 | 16487 | +334 |

## The single fallback

Positive restricts the amplitude slope in the direct quantile model. Signed allows either sign, with matched training resources. The downstream tree has no monotonicity constraint. Representation compares Positive D jointly with Signed D and the fixed features F under D. A is the earlier paired primary. Direct refers to the network median.

| Catalogue | s | A | F | Signed D | Positive D | Signed direct | Positive direct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N. Chile | 1 | 0.23516 / 1.47382 | 0.23525 / 1.42095 | 0.23330 / 1.43840 | 0.23318 / 1.44081 | 0.24423 / 1.70694 | 0.24461 / 1.76491 |
| N. Chile | 3 | 0.19563 / 1.03768 | 0.19516 / 0.88500 | 0.19192 / 0.88584 | 0.19180 / 0.88849 | 0.20533 / 0.93849 | 0.20520 / 1.01589 |
| N. Chile | 5 | 0.18244 / 1.23954 | 0.18167 / 1.03181 | 0.17754 / 0.98942 | 0.17756 / 1.00195 | 0.19529 / 0.65586 | 0.19557 / 0.71474 |
| GEOFON | 1 | 0.48744 / 1.46169 | 0.48741 / 1.48055 | 0.48798 / 1.47253 | 0.48690 / 1.47037 | 0.54317 / 1.63405 | 0.54139 / 1.63253 |
| GEOFON | 3 | 0.41575 / 1.14727 | 0.41501 / 1.15940 | 0.41568 / 1.15464 | 0.41539 / 1.15540 | 0.47870 / 1.33773 | 0.47775 / 1.34118 |
| GEOFON | 5 | 0.38607 / 0.97268 | 0.38500 / 0.98745 | 0.38616 / 0.98813 | 0.38613 / 0.98914 | 0.45609 / 1.19243 | 0.45573 / 1.19935 |
| INSTANCE | 1 | 0.36885 / 1.28917 | 0.36895 / 1.27903 | 0.36464 / 1.24239 | 0.36461 / 1.24096 | 0.39233 / 1.79332 | 0.39355 / 1.82812 |
| INSTANCE | 3 | 0.33782 / 1.05162 | 0.33677 / 1.03555 | 0.32452 / 0.94077 | 0.32555 / 0.95916 | 0.35287 / 1.37832 | 0.35455 / 1.43096 |
| INSTANCE | 5 | 0.31546 / 0.93937 | 0.31347 / 0.91193 | 0.30029 / 0.83221 | 0.30102 / 0.82255 | 0.33716 / 1.21953 | 0.33695 / 1.28158 |
| STEAD | 1 | 0.28795 / 0.86002 | 0.28843 / 0.85657 | 0.28557 / 0.85896 | 0.28570 / 0.86229 | 0.31931 / 1.14422 | 0.32195 / 1.15510 |
| STEAD | 3 | 0.25824 / 0.72093 | 0.25993 / 0.71844 | 0.24847 / 0.70339 | 0.24900 / 0.70673 | 0.28179 / 0.94415 | 0.28376 / 0.96366 |
| STEAD | 5 | 0.23895 / 0.70873 | 0.23991 / 0.69222 | 0.22743 / 0.68536 | 0.22753 / 0.68884 | 0.26228 / 0.92303 | 0.26341 / 0.93258 |
| Taiwan | 1 | 0.48818 / 0.94353 | 0.48715 / 0.95275 | 0.48559 / 0.94189 | 0.48587 / 0.94105 | 0.51211 / 1.11351 | 0.51367 / 1.11790 |
| Taiwan | 3 | 0.41614 / 0.73809 | 0.41546 / 0.75084 | 0.41048 / 0.72900 | 0.41055 / 0.72803 | 0.44755 / 0.87829 | 0.44795 / 0.88748 |
| Taiwan | 5 | 0.39072 / 0.69331 | 0.38948 / 0.70247 | 0.38414 / 0.67324 | 0.38425 / 0.67336 | 0.42930 / 0.82592 | 0.42968 / 0.83520 |

### Positive D versus Signed D

| Catalogue | s | Overall Δ | Interval | High Δ | Interval | Gain % | Pass | Stable | Joint % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N. Chile | 1 | -0.00012 | [-0.00054, +0.00016] | +0.00241 | [-0.01022, +0.01499] | -0.17 | no | no | 20.81 |
| N. Chile | 3 | -0.00012 | [-0.00066, +0.00020] | +0.00264 | [-0.02417, +0.02774] | -0.30 | no | no | 23.86 |
| N. Chile | 5 | +0.00002 | [-0.00040, +0.00035] | +0.01253 | [-0.00717, +0.03622] | -1.27 | no | no | 5.70 |
| GEOFON | 1 | -0.00108 | [-0.00176, -0.00043] | -0.00217 | [-0.01008, +0.00498] | +0.15 | yes | yes | 71.20 |
| GEOFON | 3 | -0.00029 | [-0.00100, +0.00040] | +0.00075 | [-0.00725, +0.00837] | -0.07 | no | no | 33.80 |
| GEOFON | 5 | -0.00003 | [-0.00070, +0.00068] | +0.00101 | [-0.00593, +0.00749] | -0.10 | no | no | 22.20 |
| INSTANCE | 1 | -0.00003 | [-0.00017, +0.00009] | -0.00142 | [-0.00774, +0.00532] | +0.11 | yes | no | 49.10 |
| INSTANCE | 3 | +0.00103 | [+0.00087, +0.00119] | +0.01840 | [+0.01180, +0.02685] | -1.96 | no | no | 0 |
| INSTANCE | 5 | +0.00073 | [+0.00040, +0.00119] | -0.00966 | [-0.01799, -0.00132] | +1.16 | no | no | 0 |
| STEAD | 1 | +0.00013 | [-0.00010, +0.00033] | +0.00333 | [-0.00132, +0.00789] | -0.39 | no | no | 1.50 |
| STEAD | 3 | +0.00053 | [+0.00033, +0.00072] | +0.00334 | [-0.00178, +0.00832] | -0.47 | no | no | 0 |
| STEAD | 5 | +0.00011 | [-0.00018, +0.00033] | +0.00348 | [-0.00183, +0.00870] | -0.51 | no | no | 2.70 |
| Taiwan | 1 | +0.00028 | [-0.00005, +0.00057] | -0.00085 | [-0.00185, +0.00019] | +0.09 | no | no | 4.40 |
| Taiwan | 3 | +0.00007 | [-0.00028, +0.00045] | -0.00098 | [-0.00172, -6.04e-06] | +0.13 | no | no | 32.20 |
| Taiwan | 5 | +0.00011 | [-0.00019, +0.00039] | +0.00013 | [-0.00074, +0.00100] | -0.02 | no | no | 11.45 |

## Underlying tables

[Decision](../results/wave/b_decision.csv) · [Cases](../results/wave/b_cells.csv) · [Forecast seal](../results/wave/seal_b.csv) · [Training roles](../results/wave/splits.csv) · [Training links](../results/wave/pairing.csv)

| Catalogue | Scores | Pairs | Support | Checks |
| --- | ---: | ---: | ---: | ---: |
| N. Chile | [CSV](../results/wave/b_chile_scores.csv) | [CSV](../results/wave/b_chile_pairs.csv) | [CSV](../results/wave/b_chile_support.csv) | [CSV](../results/wave/b_chile_checks.csv) |
| GEOFON | [CSV](../results/wave/b_geofon_scores.csv) | [CSV](../results/wave/b_geofon_pairs.csv) | [CSV](../results/wave/b_geofon_support.csv) | [CSV](../results/wave/b_geofon_checks.csv) |
| INSTANCE | [CSV](../results/wave/b_instance_scores.csv) | [CSV](../results/wave/b_instance_pairs.csv) | [CSV](../results/wave/b_instance_support.csv) | [CSV](../results/wave/b_instance_checks.csv) |
| STEAD | [CSV](../results/wave/b_stead_scores.csv) | [CSV](../results/wave/b_stead_pairs.csv) | [CSV](../results/wave/b_stead_support.csv) | [CSV](../results/wave/b_stead_checks.csv) |
| Taiwan | [CSV](../results/wave/b_cwa_scores.csv) | [CSV](../results/wave/b_cwa_pairs.csv) | [CSV](../results/wave/b_cwa_support.csv) | [CSV](../results/wave/b_cwa_checks.csv) |

These tables were generated after checking 615 scores, 855 paired comparisons and 0 scarcity contrasts. The verification used 0 exact flags to resolve rounding boundaries. An em dash denotes an undefined numeric quantity. The aggregate SHA-256 is 1ef2d61ed4099e1944f54e557ff8cedec85c0c2cb692215838074619f172a180.

[Generator](../experiments/wave_tables.py) · [Checker](../experiments/wave_public.py) · [Reproduction](wave-reproduce.md)
