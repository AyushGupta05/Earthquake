# A · A_pair_D on all five historical catalogues

**Close pairing and run the one registered fallback.** The primary forecast passes against all three historical references in 10/15 cases. It reaches a protected 5% gain in 4/15. Both signs survive all single-sequence omissions in 10/15. The five catalogues were used in development. The Chile entries are historical.

[Protocol](wave-protocol.md) · [Controls](wave-controls.md) · [Definitions](wave-inference.md) · [Public verification](wave-public.md)

A pass requires strictly lower MAE on true high magnitudes and no greater overall MAE. The thresholds are 6 in Northern Chile, 7 in GEOFON and 5 elsewhere. The windows end 1, 3 and 5 seconds after the supplied P pick. Each case pools the same test recordings across five folds. Decisions precede rounding.

| Development criterion | Observed | Required |
| --- | ---: | ---: |
| Historical | 10 | 15 |
| At least 5% against all three | 4 | 10 |
| Same inputs, ordinary MAE, RMSE and C | 0 | 9 |
| Representation controls | 0 | 9 |
| Catalogues with representation wins | 0 | 4 |
| Additional pairing requirement | no | yes |

D averages ordinary MAE, RMSE and a high-weighted MAE tree. C replaces the last with another ordinary MAE fit. In the tables, tree denotes the expanded CatBoost MAE reference. Mixture and pool are the two original neural references. Paired values give **overall / high MAE** in magnitude units.

## Primary and historical references

| Catalogue | s | Tree | Mixture | Pool | Primary |
| --- | ---: | ---: | ---: | ---: | ---: |
| N. Chile | 1 | 0.23796 / 1.44313 | 0.24881 / 2.26791 | 0.25023 / 2.10319 | 0.23516 / 1.47382 |
| N. Chile | 3 | 0.20376 / 0.96554 | 0.22071 / 2.15054 | 0.21839 / 1.75999 | 0.19563 / 1.03768 |
| N. Chile | 5 | 0.19651 / 1.19895 | 0.21821 / 2.13622 | 0.21518 / 1.69369 | 0.18244 / 1.23954 |
| GEOFON | 1 | 0.49215 / 1.51833 | 0.57520 / 1.71743 | 0.57597 / 1.66984 | 0.48744 / 1.46169 |
| GEOFON | 3 | 0.42002 / 1.19687 | 0.51077 / 1.52639 | 0.51072 / 1.47651 | 0.41575 / 1.14727 |
| GEOFON | 5 | 0.39101 / 1.00244 | 0.48337 / 1.43169 | 0.48015 / 1.36664 | 0.38607 / 0.97268 |
| INSTANCE | 1 | 0.37881 / 1.25986 | 0.37724 / 1.77386 | 0.37516 / 1.66051 | 0.36885 / 1.28917 |
| INSTANCE | 3 | 0.35479 / 1.15932 | 0.34945 / 1.61430 | 0.34313 / 1.49983 | 0.33782 / 1.05162 |
| INSTANCE | 5 | 0.33340 / 0.99269 | 0.33709 / 1.57288 | 0.32840 / 1.45578 | 0.31546 / 0.93937 |
| STEAD | 1 | 0.29315 / 0.83045 | 0.32076 / 1.37573 | 0.32154 / 1.25528 | 0.28795 / 0.86002 |
| STEAD | 3 | 0.26879 / 0.80180 | 0.28378 / 1.29831 | 0.27920 / 1.13095 | 0.25824 / 0.72093 |
| STEAD | 5 | 0.25064 / 0.78786 | 0.26990 / 1.29203 | 0.26332 / 1.10688 | 0.23895 / 0.70873 |
| Taiwan | 1 | 0.49823 / 0.95208 | 0.51116 / 1.09437 | 0.51162 / 1.09519 | 0.48818 / 0.94353 |
| Taiwan | 3 | 0.42982 / 0.76324 | 0.45242 / 0.87312 | 0.45165 / 0.89117 | 0.41614 / 0.73809 |
| Taiwan | 5 | 0.40745 / 0.71782 | 0.43388 / 0.82900 | 0.43412 / 0.84454 | 0.39072 / 0.69331 |

## Which comparisons pass?

Historical requires both signs against each reference. At 5% adds the required relative high reduction. Stable retains both signs against all three after each single-sequence omission. The last two columns test the matched heads and representations.

| Catalogue | s | Historical | At 5% | Stable | Heads | Representations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| N. Chile | 1 | no | no | no | no | no |
| N. Chile | 3 | no | no | no | no | no |
| N. Chile | 5 | no | no | no | no | no |
| GEOFON | 1 | yes | no | yes | no | no |
| GEOFON | 3 | yes | no | yes | no | no |
| GEOFON | 5 | yes | no | yes | no | no |
| INSTANCE | 1 | no | no | no | no | no |
| INSTANCE | 3 | yes | yes | yes | no | no |
| INSTANCE | 5 | yes | yes | yes | no | no |
| STEAD | 1 | no | no | no | no | no |
| STEAD | 3 | yes | yes | yes | no | no |
| STEAD | 5 | yes | yes | yes | no | no |
| Taiwan | 1 | yes | no | yes | no | no |
| Taiwan | 3 | yes | no | yes | no | no |
| Taiwan | 5 | yes | no | yes | no | no |

## Matched heads on exactly the same representation

| Catalogue | s | MAE | RMSE | C | D |
| --- | ---: | ---: | ---: | ---: | ---: |
| N. Chile | 1 | 0.23601 / 1.53602 | 0.23725 / 1.50894 | 0.23484 / 1.53527 | 0.23516 / 1.47382 |
| N. Chile | 3 | 0.19688 / 1.17933 | 0.19690 / 1.08593 | 0.19531 / 1.13751 | 0.19563 / 1.03768 |
| N. Chile | 5 | 0.18371 / 1.43913 | 0.18367 / 1.27719 | 0.18204 / 1.38133 | 0.18244 / 1.23954 |
| GEOFON | 1 | 0.49114 / 1.51883 | 0.48952 / 1.39679 | 0.48691 / 1.47925 | 0.48744 / 1.46169 |
| GEOFON | 3 | 0.42041 / 1.20056 | 0.41501 / 1.10415 | 0.41502 / 1.16787 | 0.41575 / 1.14727 |
| GEOFON | 5 | 0.39083 / 1.01647 | 0.38483 / 0.93698 | 0.38550 / 0.98986 | 0.38607 / 0.97268 |
| INSTANCE | 1 | 0.37632 / 1.27960 | 0.36508 / 1.40904 | 0.36896 / 1.31833 | 0.36885 / 1.28917 |
| INSTANCE | 3 | 0.34676 / 1.06707 | 0.33211 / 1.14686 | 0.33804 / 1.10359 | 0.33782 / 1.05162 |
| INSTANCE | 5 | 0.32491 / 0.96221 | 0.30818 / 1.03188 | 0.31508 / 0.98648 | 0.31546 / 0.93937 |
| STEAD | 1 | 0.29068 / 0.83958 | 0.28314 / 0.92086 | 0.28507 / 0.86616 | 0.28795 / 0.86002 |
| STEAD | 3 | 0.26031 / 0.71971 | 0.25413 / 0.76109 | 0.25503 / 0.72832 | 0.25824 / 0.72093 |
| STEAD | 5 | 0.24309 / 0.71935 | 0.23516 / 0.75056 | 0.23643 / 0.72256 | 0.23895 / 0.70873 |
| Taiwan | 1 | 0.49539 / 0.93160 | 0.48409 / 0.97954 | 0.48882 / 0.94555 | 0.48818 / 0.94353 |
| Taiwan | 3 | 0.42282 / 0.73280 | 0.41288 / 0.76204 | 0.41657 / 0.74028 | 0.41614 / 0.73809 |
| Taiwan | 5 | 0.39719 / 0.69081 | 0.38792 / 0.71263 | 0.39126 / 0.69610 | 0.39072 / 0.69331 |

## All references compared directly with the primary forecast

Each row counts cases out of 15. A win in one column and a win in another can occur on different cases. Both at 5% and Both after deletions each also require the original joint pass. Deletion stability checks signs without reimposing the 5% margin. Historical implementations and internal candidates are described in the [historical audit](wave-history.md).

| Reference | Overall held | Tail lower | Both | Both at 5% | Both after deletions |
| --- | ---: | ---: | ---: | ---: | ---: |
| catExpandedMAE | 15 | 10 | 10 | 4 | 10 |
| mix | 15 | 15 | 15 | 15 | 15 |
| pool | 15 | 15 | 15 | 15 | 15 |
| catExpandedRMSE | 14 | 11 | 10 | 8 | 9 |
| AMAG | 15 | 15 | 15 | 15 | 15 |
| A_F_D | 5 | 6 | 0 | 0 | 0 |
| A_F_mae | 15 | 6 | 6 | 3 | 6 |
| A_F_rmse | 5 | 10 | 1 | 0 | 0 |
| A_X_D | 15 | 9 | 9 | 4 | 9 |
| A_center_D | 3 | 6 | 2 | 0 | 0 |
| A_ordinary_D | 5 | 9 | 2 | 0 | 2 |
| A_ordinary_mae | 15 | 10 | 10 | 0 | 8 |
| A_pair_C | 5 | 15 | 5 | 0 | 3 |
| A_pair_mae | 15 | 9 | 9 | 2 | 7 |
| A_pair_rmse | 4 | 12 | 3 | 0 | 3 |
| A_shuffled_D | 9 | 7 | 4 | 0 | 4 |
| A_shuffled_mae | 15 | 9 | 9 | 2 | 7 |
| CREIME | 15 | 11 | 11 | 11 | 11 |
| DenseWeight | 15 | 9 | 9 | 8 | 9 |
| LDS | 15 | 4 | 4 | 4 | 4 |
| MagNet | 15 | 15 | 15 | 15 | 15 |
| N_ordinary_probe | 15 | 5 | 5 | 5 | 4 |
| P248 | 12 | 8 | 6 | 4 | 5 |
| P274 | 15 | 3 | 3 | 0 | 3 |
| bonferroni | 15 | 15 | 15 | 15 | 15 |
| empirical | 15 | 8 | 8 | 8 | 8 |
| ordinary | 12 | 14 | 11 | 11 | 11 |
| pareto | 15 | 15 | 15 | 15 | 15 |
| plain | 15 | 13 | 13 | 12 | 13 |
| raw_bmc | 15 | 1 | 1 | 0 | 0 |
| raw_both | 15 | 7 | 7 | 6 | 7 |
| raw_fds | 15 | 12 | 12 | 10 | 12 |
| raw_lds | 15 | 0 | 0 | 0 | 0 |
| raw_mae | 13 | 10 | 8 | 6 | 8 |
| raw_mse | 14 | 7 | 6 | 4 | 6 |

## Paired changes versus the tree

Changes subtract the reference from the primary MAE. Negative favors the primary. Gain is the percentage by which high MAE fell, so positive favors the primary. Intervals are 2.5th and 97.5th percentiles over 2,000 resamples of whole sequences within folds. Stable checks both signs after every single-sequence omission. Joint % is the share of nonempty draws passing both signs. The forecasts stay fixed. In INSTANCE two folds each contain one sequence. They keep [44.27% of records and 47.64% of high records fixed](wave-exposure.md) in every draw. These summaries do not measure variation across training draws or guarantee a future result.

| Catalogue | s | Overall Δ | Interval | High Δ | Interval | Gain % | Pass | Stable | Joint % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N. Chile | 1 | -0.00280 | [-0.00345, -0.00182] | +0.03070 | [-0.01915, +0.08097] | -2.13 | no | no | 9.90 |
| N. Chile | 3 | -0.00812 | [-0.00940, -0.00682] | +0.07215 | [+0.02497, +0.13917] | -7.47 | no | no | 0.40 |
| N. Chile | 5 | -0.01407 | [-0.01598, -0.01205] | +0.04059 | [-0.07373, +0.14041] | -3.39 | no | no | 20.61 |
| GEOFON | 1 | -0.00471 | [-0.00669, -0.00273] | -0.05664 | [-0.07662, -0.03645] | +3.73 | yes | yes | 100.00 |
| GEOFON | 3 | -0.00427 | [-0.00603, -0.00258] | -0.04959 | [-0.06254, -0.03603] | +4.14 | yes | yes | 100.00 |
| GEOFON | 5 | -0.00494 | [-0.00717, -0.00282] | -0.02976 | [-0.04702, -0.00849] | +2.97 | yes | yes | 99.55 |
| INSTANCE | 1 | -0.00996 | [-0.01102, -0.00904] | +0.02931 | [+0.00735, +0.04422] | -2.33 | no | no | 0.80 |
| INSTANCE | 3 | -0.01697 | [-0.01972, -0.01511] | -0.10769 | [-0.17467, -0.05290] | +9.29 | yes | yes | 100.00 |
| INSTANCE | 5 | -0.01794 | [-0.02165, -0.01546] | -0.05332 | [-0.10991, -0.00579] | +5.37 | yes | yes | 98.65 |
| STEAD | 1 | -0.00520 | [-0.00574, -0.00469] | +0.02957 | [+0.01671, +0.04205] | -3.56 | no | no | 0 |
| STEAD | 3 | -0.01055 | [-0.01163, -0.00954] | -0.08087 | [-0.10688, -0.05718] | +10.09 | yes | yes | 100.00 |
| STEAD | 5 | -0.01169 | [-0.01295, -0.01066] | -0.07913 | [-0.09751, -0.05958] | +10.04 | yes | yes | 100.00 |
| Taiwan | 1 | -0.01006 | [-0.01102, -0.00885] | -0.00855 | [-0.01246, -0.00464] | +0.90 | yes | yes | 100.00 |
| Taiwan | 3 | -0.01368 | [-0.01526, -0.01243] | -0.02516 | [-0.03025, -0.02013] | +3.30 | yes | yes | 100.00 |
| Taiwan | 5 | -0.01673 | [-0.01909, -0.01497] | -0.02452 | [-0.02947, -0.01882] | +3.42 | yes | yes | 100.00 |

## Influence of individual sequences versus the tree

Largest % gives the largest share of high recordings from one sequence. Empty draws and empty omissions have no high recordings. Successful omissions must pass both signs. Worst is the largest primary-minus-tree difference after an omission. Influence is the largest absolute change to that difference from omitting one sequence. The four extrema can occur on different omissions.

| Catalogue | s | Sequences | High sequences | Largest % | Empty draws | Successful omissions | Empty omissions | Worst overall Δ | Worst high Δ | Overall influence | High influence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N. Chile | 1 | 7774 | 8 | 27.18 | 1 | 0 | 0 | -0.00247 | +0.05029 | 0.00033 | 0.01960 |
| N. Chile | 3 | 7774 | 8 | 27.18 | 1 | 0 | 0 | -0.00752 | +0.08701 | 0.00060 | 0.01560 |
| N. Chile | 5 | 7774 | 8 | 27.18 | 1 | 0 | 0 | -0.01325 | +0.07850 | 0.00082 | 0.03791 |
| GEOFON | 1 | 1564 | 46 | 7.65 | 0 | 1564 | 0 | -0.00447 | -0.05117 | 0.00024 | 0.00547 |
| GEOFON | 3 | 1564 | 46 | 7.65 | 0 | 1564 | 0 | -0.00403 | -0.04756 | 0.00023 | 0.00253 |
| GEOFON | 5 | 1564 | 46 | 7.65 | 0 | 1564 | 0 | -0.00467 | -0.02547 | 0.00029 | 0.00677 |
| INSTANCE | 1 | 19460 | 11 | 28.29 | 0 | 0 | 0 | -0.00954 | +0.04392 | 0.00276 | 0.01462 |
| INSTANCE | 3 | 19460 | 11 | 28.29 | 0 | 19460 | 0 | -0.01563 | -0.03232 | 0.00421 | 0.07538 |
| INSTANCE | 5 | 19460 | 11 | 28.29 | 0 | 19460 | 0 | -0.01611 | -0.00001 | 0.00558 | 0.05330 |
| STEAD | 1 | 145128 | 456 | 2.98 | 0 | 0 | 0 | -0.00513 | +0.03163 | 0.00011 | 0.00206 |
| STEAD | 3 | 145128 | 456 | 2.98 | 0 | 145128 | 0 | -0.01029 | -0.07497 | 0.00025 | 0.00590 |
| STEAD | 5 | 145128 | 456 | 2.98 | 0 | 145128 | 0 | -0.01126 | -0.07520 | 0.00043 | 0.00393 |
| Taiwan | 1 | 700 | 103 | 7.40 | 0 | 700 | 0 | -0.00979 | -0.00788 | 0.00033 | 0.00147 |
| Taiwan | 3 | 700 | 103 | 7.40 | 0 | 700 | 0 | -0.01340 | -0.02391 | 0.00028 | 0.00130 |
| Taiwan | 5 | 700 | 103 | 7.40 | 0 | 700 | 0 | -0.01599 | -0.02343 | 0.00074 | 0.00108 |

## Event weighting and the quality screen

Event columns average within each eligible event first. Clean columns restrict the record-level calculation to the P67 quality screen. Each entry is overall / high MAE. The main decision uses all retained records.

| Catalogue | s | Tree event | Primary event | Tree clean | Primary clean |
| --- | ---: | ---: | ---: | ---: | ---: |
| N. Chile | 1 | 0.23243 / 1.52436 | 0.23109 / 1.54461 | 0.23790 / 1.44313 | 0.23511 / 1.47382 |
| N. Chile | 3 | 0.20006 / 0.95464 | 0.19195 / 1.04335 | 0.20370 / 0.96554 | 0.19558 / 1.03768 |
| N. Chile | 5 | 0.19429 / 1.21064 | 0.17925 / 1.26545 | 0.19645 / 1.19895 | 0.18239 / 1.23954 |
| GEOFON | 1 | 0.47869 / 1.48111 | 0.47806 / 1.44327 | 0.49217 / 1.51833 | 0.48746 / 1.46169 |
| GEOFON | 3 | 0.40680 / 1.17642 | 0.40451 / 1.13195 | 0.42002 / 1.19687 | 0.41575 / 1.14727 |
| GEOFON | 5 | 0.37842 / 0.98581 | 0.37459 / 0.96338 | 0.39100 / 1.00244 | 0.38607 / 0.97268 |
| INSTANCE | 1 | 0.41346 / 1.25278 | 0.40078 / 1.27087 | 0.37881 / 1.25986 | 0.36885 / 1.28917 |
| INSTANCE | 3 | 0.39204 / 1.16424 | 0.36937 / 1.03445 | 0.35479 / 1.15932 | 0.33782 / 1.05162 |
| INSTANCE | 5 | 0.37448 / 0.97842 | 0.34835 / 0.90647 | 0.33340 / 0.99269 | 0.31546 / 0.93937 |
| STEAD | 1 | 0.29099 / 0.80939 | 0.28609 / 0.85086 | 0.29315 / 0.83045 | 0.28795 / 0.86002 |
| STEAD | 3 | 0.26752 / 0.76930 | 0.25793 / 0.71001 | 0.26878 / 0.80180 | 0.25824 / 0.72093 |
| STEAD | 5 | 0.24987 / 0.76549 | 0.23874 / 0.69505 | 0.25064 / 0.78786 | 0.23895 / 0.70873 |
| Taiwan | 1 | 0.75497 / 0.96918 | 0.73744 / 0.96029 | 0.49774 / 0.95026 | 0.48780 / 0.94188 |
| Taiwan | 3 | 0.63872 / 0.78625 | 0.61585 / 0.76244 | 0.42936 / 0.76173 | 0.41571 / 0.73661 |
| Taiwan | 5 | 0.60272 / 0.74281 | 0.57550 / 0.71991 | 0.40699 / 0.71663 | 0.39032 / 0.69223 |

## Misses and false positives at the magnitude threshold

High and lower are the denominators for misses and false positives respectively. Changes subtract the tree count from the primary count. Positive means more mistakes. All observations here are already detected earthquake records. No live alert rate follows.

| Catalogue | s | High | Lower | Tree misses | Primary misses | Δ | Tree false | Primary false | Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N. Chile | 1 | 103 | 505563 | 90 | 99 | +9 | 10 | 6 | -4 |
| N. Chile | 3 | 103 | 505563 | 72 | 86 | +14 | 20 | 5 | -15 |
| N. Chile | 5 | 103 | 505563 | 91 | 99 | +8 | 8 | 1 | -7 |
| GEOFON | 1 | 562 | 30458 | 560 | 553 | -7 | 2 | 3 | +1 |
| GEOFON | 3 | 562 | 30458 | 542 | 545 | +3 | 14 | 15 | +1 |
| GEOFON | 5 | 562 | 30458 | 506 | 507 | +1 | 24 | 20 | -4 |
| INSTANCE | 1 | 1757 | 1157492 | 1581 | 1666 | +85 | 182 | 64 | -118 |
| INSTANCE | 3 | 1757 | 1157492 | 1562 | 1586 | +24 | 150 | 88 | -62 |
| INSTANCE | 5 | 1757 | 1157492 | 1453 | 1512 | +59 | 176 | 123 | -53 |
| STEAD | 1 | 1676 | 995218 | 1403 | 1425 | +22 | 149 | 104 | -45 |
| STEAD | 3 | 1676 | 995218 | 1315 | 1260 | -55 | 217 | 134 | -83 |
| STEAD | 5 | 1676 | 995218 | 1349 | 1273 | -76 | 240 | 131 | -109 |
| Taiwan | 1 | 82763 | 1107005 | 58464 | 58590 | +126 | 17095 | 14881 | -2214 |
| Taiwan | 3 | 82763 | 1107005 | 48672 | 46994 | -1678 | 16658 | 15655 | -1003 |
| Taiwan | 5 | 82763 | 1107005 | 46838 | 45079 | -1759 | 16153 | 14779 | -1374 |

## Paired training with matched inputs and readouts

X uses the original features, F adds fixed waveform summaries. Center learns the within-event amplitude correction. Pair adds two predicted distances to peer residuals. Ordinary and Shuffled use the same budget with independent-record responses and reassigned peer groups respectively. The representation requirement compares D on Pair against D on F, Ordinary and Shuffled.

| Catalogue | s | X | F | Center | Ordinary | Shuffled | Pair |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N. Chile | 1 | 0.23745 / 1.42938 | 0.23525 / 1.42095 | 0.23469 / 1.47016 | 0.23537 / 1.41654 | 0.23513 / 1.46619 | 0.23516 / 1.47382 |
| N. Chile | 3 | 0.20297 / 0.95763 | 0.19516 / 0.88500 | 0.19498 / 1.01677 | 0.19553 / 0.94227 | 0.19583 / 1.01125 | 0.19563 / 1.03768 |
| N. Chile | 5 | 0.19551 / 1.10627 | 0.18167 / 1.03181 | 0.18195 / 1.22277 | 0.18190 / 1.10431 | 0.18248 / 1.21188 | 0.18244 / 1.23954 |
| GEOFON | 1 | 0.48958 / 1.46816 | 0.48741 / 1.48055 | 0.48681 / 1.45894 | 0.48664 / 1.47027 | 0.48652 / 1.46806 | 0.48744 / 1.46169 |
| GEOFON | 3 | 0.41621 / 1.15728 | 0.41501 / 1.15940 | 0.41557 / 1.14045 | 0.41535 / 1.15117 | 0.41546 / 1.14202 | 0.41575 / 1.14727 |
| GEOFON | 5 | 0.38742 / 0.97220 | 0.38500 / 0.98745 | 0.38556 / 0.97140 | 0.38515 / 0.97521 | 0.38516 / 0.97380 | 0.38607 / 0.97268 |
| INSTANCE | 1 | 0.37313 / 1.28302 | 0.36895 / 1.27903 | 0.36989 / 1.27421 | 0.36928 / 1.27700 | 0.36972 / 1.27698 | 0.36885 / 1.28917 |
| INSTANCE | 3 | 0.34651 / 1.15015 | 0.33677 / 1.03555 | 0.33847 / 1.05185 | 0.33763 / 1.05980 | 0.33851 / 1.04932 | 0.33782 / 1.05162 |
| INSTANCE | 5 | 0.32666 / 0.99932 | 0.31347 / 0.91193 | 0.31493 / 0.93182 | 0.31398 / 0.93777 | 0.31505 / 0.93536 | 0.31546 / 0.93937 |
| STEAD | 1 | 0.29040 / 0.84950 | 0.28843 / 0.85657 | 0.28784 / 0.86468 | 0.28838 / 0.85137 | 0.28780 / 0.86341 | 0.28795 / 0.86002 |
| STEAD | 3 | 0.26605 / 0.79943 | 0.25993 / 0.71844 | 0.25831 / 0.72150 | 0.26013 / 0.72830 | 0.25856 / 0.72249 | 0.25824 / 0.72093 |
| STEAD | 5 | 0.24787 / 0.79719 | 0.23991 / 0.69222 | 0.23860 / 0.70474 | 0.24068 / 0.71472 | 0.23998 / 0.71827 | 0.23895 / 0.70873 |
| Taiwan | 1 | 0.49198 / 0.96314 | 0.48715 / 0.95275 | 0.48767 / 0.94800 | 0.48763 / 0.94990 | 0.48851 / 0.94306 | 0.48818 / 0.94353 |
| Taiwan | 3 | 0.42428 / 0.76885 | 0.41546 / 0.75084 | 0.41585 / 0.74236 | 0.41563 / 0.74595 | 0.41705 / 0.74019 | 0.41614 / 0.73809 |
| Taiwan | 5 | 0.40154 / 0.72268 | 0.38948 / 0.70247 | 0.39014 / 0.69562 | 0.39014 / 0.69954 | 0.39146 / 0.69445 | 0.39072 / 0.69331 |

The paired signal requires at least 2% lower high MAE and no larger overall MAE against **both** matched controls, with effective shuffling. Stable also retains the signs against both after every single-sequence omission. Qualification requires nine signals across four catalogues, with six stable. Only D decides advancement. Effective shuffling counts all eligible links. [Many high links can survive](wave-overlap.md), and [auxiliary weights can change](wave-exposure.md).

| Readout | Both signs | Signal | Catalogues | Stable | Qualifies |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tree ensemble D | 2 | 0 | 0 | 0 | no |
| Ordinary MAE tree | 1 | 0 | 0 | 0 | no |
| Direct neural median | 0 | 0 | 0 | 0 | no |
| MAE tree on frozen neural features | 3 | 0 | 0 | 0 | no |

The following tables align controls within each readout. Overall changes are Pair minus the indicated control. Positive high gains favor Pair, in percent. Intervals give the paired sequence bootstrap range for the relative gain. The direct network is fitted on E. Its separate tree probe is fitted on P.

### Tree ensemble D

| Catalogue | s | Δ vs ordinary | Gain % | Interval | Δ vs shuffled | Gain % | Interval | Signal | Stable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N. Chile | 1 | -0.00021 | -4.04 | [-6.70, -1.12] | +0.00003 | -0.52 | [-1.61, +0.72] | no | no |
| N. Chile | 3 | +0.00010 | -10.13 | [-26.02, -4.29] | -0.00019 | -2.61 | [-7.06, +0.45] | no | no |
| N. Chile | 5 | +0.00054 | -12.25 | [-18.83, -8.94] | -0.00004 | -2.28 | [-5.13, -0.77] | no | no |
| GEOFON | 1 | +0.00080 | +0.58 | [-0.07, +1.21] | +0.00091 | +0.43 | [-0.31, +1.32] | no | no |
| GEOFON | 3 | +0.00040 | +0.34 | [-0.44, +1.17] | +0.00029 | -0.46 | [-1.21, +0.28] | no | no |
| GEOFON | 5 | +0.00092 | +0.26 | [-0.85, +1.17] | +0.00091 | +0.12 | [-0.88, +1.03] | no | no |
| INSTANCE | 1 | -0.00043 | -0.95 | [-1.45, -0.53] | -0.00087 | -0.95 | [-1.49, -0.57] | no | no |
| INSTANCE | 3 | +0.00019 | +0.77 | [-0.54, +1.93] | -0.00070 | -0.22 | [-0.57, +0.25] | no | no |
| INSTANCE | 5 | +0.00148 | -0.17 | [-1.61, +0.94] | +0.00041 | -0.43 | [-1.23, +0.39] | no | no |
| STEAD | 1 | -0.00043 | -1.02 | [-1.72, -0.37] | +0.00015 | +0.39 | [-0.13, +1.00] | no | no |
| STEAD | 3 | -0.00189 | +1.01 | [+0.09, +1.94] | -0.00032 | +0.22 | [-0.62, +1.09] | no | no |
| STEAD | 5 | -0.00173 | +0.84 | [-0.22, +1.85] | -0.00102 | +1.33 | [+0.22, +2.48] | no | no |
| Taiwan | 1 | +0.00055 | +0.67 | [+0.55, +0.80] | -0.00033 | -0.05 | [-0.20, +0.08] | no | no |
| Taiwan | 3 | +0.00051 | +1.05 | [+0.83, +1.26] | -0.00091 | +0.28 | [+0.12, +0.45] | no | no |
| Taiwan | 5 | +0.00058 | +0.89 | [+0.66, +1.11] | -0.00074 | +0.16 | [-3.29e-04, +0.34] | no | no |

### Ordinary MAE tree

| Catalogue | s | Ordinary | Shuffled | Pair |
| --- | ---: | ---: | ---: | ---: |
| N. Chile | 1 | 0.23630 / 1.41854 | 0.23592 / 1.53336 | 0.23601 / 1.53602 |
| N. Chile | 3 | 0.19690 / 0.99969 | 0.19704 / 1.12736 | 0.19688 / 1.17933 |
| N. Chile | 5 | 0.18329 / 1.26174 | 0.18387 / 1.41097 | 0.18371 / 1.43913 |
| GEOFON | 1 | 0.49010 / 1.53205 | 0.49010 / 1.52506 | 0.49114 / 1.51883 |
| GEOFON | 3 | 0.42011 / 1.19807 | 0.41995 / 1.19633 | 0.42041 / 1.20056 |
| GEOFON | 5 | 0.39028 / 1.02092 | 0.38923 / 1.01987 | 0.39083 / 1.01647 |
| INSTANCE | 1 | 0.37564 / 1.25678 | 0.37764 / 1.25398 | 0.37632 / 1.27960 |
| INSTANCE | 3 | 0.34484 / 1.06866 | 0.34783 / 1.07648 | 0.34676 / 1.06707 |
| INSTANCE | 5 | 0.32180 / 0.94495 | 0.32507 / 0.95752 | 0.32491 / 0.96221 |
| STEAD | 1 | 0.29128 / 0.82940 | 0.29075 / 0.84792 | 0.29068 / 0.83958 |
| STEAD | 3 | 0.26277 / 0.73426 | 0.26185 / 0.71846 | 0.26031 / 0.71971 |
| STEAD | 5 | 0.24425 / 0.73569 | 0.24399 / 0.73028 | 0.24309 / 0.71935 |
| Taiwan | 1 | 0.49411 / 0.94069 | 0.49549 / 0.93194 | 0.49539 / 0.93160 |
| Taiwan | 3 | 0.42112 / 0.74205 | 0.42370 / 0.73590 | 0.42282 / 0.73280 |
| Taiwan | 5 | 0.39611 / 0.69814 | 0.39838 / 0.69236 | 0.39719 / 0.69081 |

| Catalogue | s | Δ vs ordinary | Gain % | Interval | Δ vs shuffled | Gain % | Interval | Signal | Stable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N. Chile | 1 | -0.00029 | -8.28 | [-12.48, -2.50] | +0.00010 | -0.17 | [-2.63, +2.82] | no | no |
| N. Chile | 3 | -0.00002 | -17.97 | [-53.68, -6.51] | -0.00016 | -4.61 | [-16.31, +0.88] | no | no |
| N. Chile | 5 | +0.00042 | -14.06 | [-27.18, -6.96] | -0.00016 | -2.00 | [-6.39, +1.26] | no | no |
| GEOFON | 1 | +0.00104 | +0.86 | [+0.11, +1.72] | +0.00104 | +0.41 | [-0.52, +1.53] | no | no |
| GEOFON | 3 | +0.00030 | -0.21 | [-1.28, +0.93] | +0.00046 | -0.35 | [-1.22, +0.56] | no | no |
| GEOFON | 5 | +0.00055 | +0.44 | [-0.67, +1.38] | +0.00160 | +0.33 | [-1.08, +1.62] | no | no |
| INSTANCE | 1 | +0.00068 | -1.82 | [-2.69, -1.06] | -0.00132 | -2.04 | [-3.36, -0.72] | no | no |
| INSTANCE | 3 | +0.00192 | +0.15 | [-1.82, +1.68] | -0.00107 | +0.87 | [-0.10, +1.83] | no | no |
| INSTANCE | 5 | +0.00311 | -1.83 | [-3.18, -0.68] | -0.00016 | -0.49 | [-1.16, +0.29] | no | no |
| STEAD | 1 | -0.00060 | -1.23 | [-2.22, -0.29] | -0.00007 | +0.98 | [+0.21, +1.83] | no | no |
| STEAD | 3 | -0.00246 | +1.98 | [+0.38, +3.53] | -0.00154 | -0.17 | [-1.61, +1.31] | no | no |
| STEAD | 5 | -0.00116 | +2.22 | [+0.63, +3.68] | -0.00090 | +1.50 | [+0.26, +2.81] | no | no |
| Taiwan | 1 | +0.00127 | +0.97 | [+0.82, +1.12] | -0.00010 | +0.04 | [-0.11, +0.18] | no | no |
| Taiwan | 3 | +0.00170 | +1.25 | [+0.97, +1.50] | -0.00089 | +0.42 | [+0.20, +0.63] | no | no |
| Taiwan | 5 | +0.00108 | +1.05 | [+0.78, +1.33] | -0.00118 | +0.22 | [-0.01, +0.47] | no | no |

### Direct neural median

| Catalogue | s | Ordinary | Shuffled | Pair |
| --- | ---: | ---: | ---: | ---: |
| N. Chile | 1 | 0.24702 / 1.58680 | 0.24514 / 1.63925 | 0.24718 / 1.60158 |
| N. Chile | 3 | 0.21056 / 0.86920 | 0.20765 / 0.89472 | 0.21008 / 0.88214 |
| N. Chile | 5 | 0.20132 / 0.69062 | 0.19755 / 0.68024 | 0.20155 / 0.68447 |
| GEOFON | 1 | 0.55508 / 1.55814 | 0.54541 / 1.58208 | 0.55676 / 1.55112 |
| GEOFON | 3 | 0.49972 / 1.32339 | 0.48702 / 1.35662 | 0.49934 / 1.33452 |
| GEOFON | 5 | 0.48281 / 1.22621 | 0.46791 / 1.27740 | 0.48007 / 1.24110 |
| INSTANCE | 1 | 0.40420 / 1.68274 | 0.39758 / 1.66710 | 0.40621 / 1.68383 |
| INSTANCE | 3 | 0.36828 / 1.26450 | 0.35643 / 1.25167 | 0.36971 / 1.29638 |
| INSTANCE | 5 | 0.36466 / 1.08363 | 0.34218 / 1.04927 | 0.36721 / 1.10567 |
| STEAD | 1 | 0.32401 / 1.07574 | 0.32189 / 1.02423 | 0.31982 / 1.08616 |
| STEAD | 3 | 0.28894 / 0.93244 | 0.28334 / 0.85174 | 0.28364 / 0.91135 |
| STEAD | 5 | 0.27129 / 0.89155 | 0.26352 / 0.81315 | 0.26282 / 0.86530 |
| Taiwan | 1 | 0.51899 / 1.09127 | 0.51233 / 1.08435 | 0.51772 / 1.09078 |
| Taiwan | 3 | 0.45919 / 0.87203 | 0.44993 / 0.85928 | 0.45961 / 0.86024 |
| Taiwan | 5 | 0.44363 / 0.81683 | 0.43330 / 0.80651 | 0.44441 / 0.80331 |

| Catalogue | s | Δ vs ordinary | Gain % | Interval | Δ vs shuffled | Gain % | Interval | Signal | Stable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N. Chile | 1 | +0.00016 | -0.93 | [-6.73, +4.65] | +0.00204 | +2.30 | [-6.03, +9.19] | no | no |
| N. Chile | 3 | -0.00048 | -1.49 | [-14.46, +11.61] | +0.00242 | +1.41 | [-15.68, +12.86] | no | no |
| N. Chile | 5 | +0.00023 | +0.89 | [-11.29, +15.34] | +0.00399 | -0.62 | [-25.38, +11.27] | no | no |
| GEOFON | 1 | +0.00168 | +0.45 | [-0.55, +1.40] | +0.01135 | +1.96 | [-1.42, +5.34] | no | no |
| GEOFON | 3 | -0.00038 | -0.84 | [-1.98, +0.31] | +0.01232 | +1.63 | [-2.44, +5.93] | no | no |
| GEOFON | 5 | -0.00273 | -1.21 | [-2.53, +0.02] | +0.01216 | +2.84 | [-1.77, +7.67] | no | no |
| INSTANCE | 1 | +0.00201 | -0.06 | [-2.65, +1.47] | +0.00863 | -1.00 | [-3.22, +0.84] | no | no |
| INSTANCE | 3 | +0.00142 | -2.52 | [-5.32, -0.73] | +0.01328 | -3.57 | [-9.24, +0.16] | no | no |
| INSTANCE | 5 | +0.00255 | -2.03 | [-5.85, +0.11] | +0.02503 | -5.37 | [-13.99, -0.61] | no | no |
| STEAD | 1 | -0.00419 | -0.97 | [-3.31, +1.12] | -0.00207 | -6.05 | [-8.47, -3.96] | no | no |
| STEAD | 3 | -0.00530 | +2.26 | [+0.71, +3.86] | +0.00030 | -7.00 | [-9.04, -5.00] | no | no |
| STEAD | 5 | -0.00847 | +2.94 | [+1.34, +4.56] | -0.00070 | -6.41 | [-8.57, -4.35] | no | no |
| Taiwan | 1 | -0.00128 | +0.05 | [-0.65, +0.67] | +0.00539 | -0.59 | [-2.89, +1.61] | no | no |
| Taiwan | 3 | +0.00041 | +1.35 | [+0.72, +1.99] | +0.00968 | -0.11 | [-2.28, +1.97] | no | no |
| Taiwan | 5 | +0.00078 | +1.65 | [+0.97, +2.50] | +0.01110 | +0.40 | [-1.49, +2.12] | no | no |

### MAE tree on frozen neural features

| Catalogue | s | Ordinary | Shuffled | Pair |
| --- | ---: | ---: | ---: | ---: |
| N. Chile | 1 | 0.24979 / 1.63359 | 0.24936 / 1.66777 | 0.24867 / 1.66839 |
| N. Chile | 3 | 0.20890 / 1.10247 | 0.20820 / 1.09475 | 0.20788 / 1.13579 |
| N. Chile | 5 | 0.19924 / 1.22205 | 0.19779 / 1.19011 | 0.19703 / 1.18041 |
| GEOFON | 1 | 0.55921 / 1.55906 | 0.55609 / 1.55442 | 0.55855 / 1.56577 |
| GEOFON | 3 | 0.48274 / 1.28373 | 0.48036 / 1.27037 | 0.48469 / 1.26676 |
| GEOFON | 5 | 0.45706 / 1.13176 | 0.45192 / 1.12252 | 0.45627 / 1.14786 |
| INSTANCE | 1 | 0.39075 / 1.19018 | 0.39141 / 1.18984 | 0.39142 / 1.18957 |
| INSTANCE | 3 | 0.35117 / 0.94400 | 0.34985 / 0.96613 | 0.34958 / 0.94991 |
| INSTANCE | 5 | 0.33218 / 0.81501 | 0.32853 / 0.82552 | 0.32932 / 0.83358 |
| STEAD | 1 | 0.32167 / 0.83963 | 0.32001 / 0.84525 | 0.31866 / 0.83596 |
| STEAD | 3 | 0.28498 / 0.68844 | 0.28172 / 0.68459 | 0.28058 / 0.69420 |
| STEAD | 5 | 0.26460 / 0.66467 | 0.26064 / 0.66796 | 0.25858 / 0.66595 |
| Taiwan | 1 | 0.53830 / 0.80647 | 0.53643 / 0.80595 | 0.53565 / 0.80513 |
| Taiwan | 3 | 0.46028 / 0.65918 | 0.45858 / 0.65570 | 0.45819 / 0.65784 |
| Taiwan | 5 | 0.43750 / 0.61512 | 0.43506 / 0.61529 | 0.43549 / 0.61409 |

| Catalogue | s | Δ vs ordinary | Gain % | Interval | Δ vs shuffled | Gain % | Interval | Signal | Stable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N. Chile | 1 | -0.00112 | -2.13 | [-5.29, +1.89] | -0.00069 | -0.04 | [-3.73, +5.26] | no | no |
| N. Chile | 3 | -0.00102 | -3.02 | [-9.82, +2.11] | -0.00032 | -3.75 | [-14.48, +3.85] | no | no |
| N. Chile | 5 | -0.00221 | +3.41 | [-6.61, +7.59] | -0.00076 | +0.82 | [-4.53, +6.13] | no | no |
| GEOFON | 1 | -0.00066 | -0.43 | [-1.44, +0.52] | +0.00246 | -0.73 | [-1.92, +0.39] | no | no |
| GEOFON | 3 | +0.00195 | +1.32 | [+0.12, +2.58] | +0.00433 | +0.28 | [-1.15, +2.00] | no | no |
| GEOFON | 5 | -0.00080 | -1.42 | [-2.53, -0.24] | +0.00435 | -2.26 | [-3.94, -0.61] | no | no |
| INSTANCE | 1 | +0.00067 | +0.05 | [-1.28, +1.05] | +0.00002 | +0.02 | [-0.70, +0.52] | no | no |
| INSTANCE | 3 | -0.00160 | -0.63 | [-1.31, -0.04] | -0.00027 | +1.68 | [+0.47, +2.83] | no | no |
| INSTANCE | 5 | -0.00285 | -2.28 | [-4.10, -0.58] | +0.00079 | -0.98 | [-4.43, +1.13] | no | no |
| STEAD | 1 | -0.00301 | +0.44 | [-0.56, +1.49] | -0.00135 | +1.10 | [+0.13, +2.10] | no | no |
| STEAD | 3 | -0.00439 | -0.84 | [-2.05, +0.39] | -0.00113 | -1.40 | [-2.61, -0.24] | no | no |
| STEAD | 5 | -0.00602 | -0.19 | [-1.87, +1.39] | -0.00206 | +0.30 | [-1.30, +1.86] | no | no |
| Taiwan | 1 | -0.00265 | +0.17 | [-0.02, +0.34] | -0.00078 | +0.10 | [-0.47, +0.55] | no | no |
| Taiwan | 3 | -0.00209 | +0.20 | [-0.09, +0.47] | -0.00039 | -0.33 | [-0.81, +0.12] | no | no |
| Taiwan | 5 | -0.00202 | +0.17 | [-0.26, +0.60] | +0.00043 | +0.20 | [-0.23, +0.57] | no | no |

## Scarcity of independent high sequences

**Trend in 0/15 across 0/5 catalogues.** Trend with positive lower endpoints in 0/15, matched-record condition in 0/15. The scarcity criterion fails. Thresholds are nine trends across four catalogues, at least six with positive lower endpoints against both controls and at least six meeting the record condition. The last two sets can differ.

All four budgets and all three encoders use the same smaller MAE tree. Only training changes. Full, Half and Quarter retain nested sets of rare sequences. Records matches Quarter's high and lower recording counts per role while spreading high recordings over more sequences when possible. Positive gains mean lower paired high MAE. Quarter overall Δ is paired minus control. Q−F and Q−R subtract Full and Records from Quarter in percentage points. Each interval uses within-draw differences. One nested training draw leaves training variability unmeasured.

### Paired versus ordinary

| Catalogue | s | Full % | Half % | Quarter % | Records % | Quarter overall Δ | Q−F | Interval | Q−R | Interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N. Chile | 1 | -4.69 | -3.79 | -2.35 | -6.02 | -0.00092 | +2.35 | [-1.57, +8.60] | +3.67 | [-2.38, +12.97] |
| N. Chile | 3 | -21.94 | -19.05 | -29.81 | -14.61 | -0.00035 | -7.87 | [-12.62, +2.58] | -15.20 | [-28.61, -7.70] |
| N. Chile | 5 | -13.07 | -15.22 | -9.58 | -11.88 | -0.00060 | +3.49 | [+0.88, +7.93] | +2.29 | [-4.03, +13.22] |
| GEOFON | 1 | +0.71 | +0.09 | +0.50 | -0.03 | +0.00040 | -0.20 | [-1.02, +0.63] | +0.53 | [-0.37, +1.38] |
| GEOFON | 3 | +1.27 | +0.53 | +0.73 | +0.24 | +0.00040 | -0.54 | [-1.75, +0.69] | +0.49 | [-0.56, +1.69] |
| GEOFON | 5 | +1.00 | +0.40 | -0.04 | +0.43 | +0.00126 | -1.04 | [-2.62, +0.50] | -0.47 | [-1.57, +0.50] |
| INSTANCE | 1 | -1.44 | -2.01 | -2.62 | -2.11 | +0.00067 | -1.18 | [-2.49, +0.04] | -0.51 | [-1.88, +0.73] |
| INSTANCE | 3 | +0.50 | -3.37 | -1.01 | -4.67 | +0.00076 | -1.51 | [-3.46, +0.68] | +3.66 | [+1.35, +6.22] |
| INSTANCE | 5 | -1.96 | -1.74 | -2.62 | -4.05 | +0.00126 | -0.67 | [-4.09, +3.56] | +1.43 | [-1.89, +3.65] |
| STEAD | 1 | -4.50 | -2.81 | -2.59 | -3.60 | -0.00221 | +1.91 | [+0.39, +3.52] | +1.01 | [-0.13, +2.16] |
| STEAD | 3 | -1.30 | -2.97 | -2.28 | -4.00 | -0.00307 | -0.99 | [-2.96, +1.16] | +1.72 | [-0.20, +3.49] |
| STEAD | 5 | -4.41 | -7.32 | -2.94 | -4.04 | -0.00278 | +1.46 | [-0.20, +3.27] | +1.10 | [-0.58, +2.79] |
| Taiwan | 1 | +0.75 | +0.91 | +0.94 | +0.63 | -0.00007 | +0.19 | [-0.14, +0.49] | +0.31 | [-0.02, +0.64] |
| Taiwan | 3 | +1.81 | +1.87 | +1.85 | +0.85 | -0.00165 | +0.03 | [-0.35, +0.42] | +1.00 | [+0.27, +1.65] |
| Taiwan | 5 | +1.59 | +1.95 | +1.74 | +1.39 | -0.00078 | +0.16 | [-0.37, +0.68] | +0.35 | [-0.03, +0.79] |

### Paired versus shuffled

| Catalogue | s | Full % | Half % | Quarter % | Records % | Quarter overall Δ | Q−F | Interval | Q−R | Interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N. Chile | 1 | +3.05 | +0.06 | +0.27 | +1.41 | -0.00011 | -2.78 | [-4.05, -0.09] | -1.14 | [-5.24, +3.94] |
| N. Chile | 3 | +0.35 | +1.57 | -0.17 | +2.64 | +0.00007 | -0.51 | [-6.34, +6.52] | -2.81 | [-8.79, +2.16] |
| N. Chile | 5 | -5.68 | -2.22 | -1.95 | +2.33 | -0.00033 | +3.73 | [-2.20, +10.74] | -4.28 | [-13.73, +5.33] |
| GEOFON | 1 | -0.04 | +0.29 | +0.55 | +0.02 | +0.00025 | +0.59 | [-0.12, +1.31] | +0.53 | [-0.01, +1.14] |
| GEOFON | 3 | +0.27 | -0.83 | -0.61 | -0.24 | +0.00080 | -0.89 | [-1.83, -0.06] | -0.37 | [-1.41, +0.69] |
| GEOFON | 5 | +0.66 | +0.19 | -0.30 | -0.25 | +0.00113 | -0.95 | [-2.53, +0.53] | -0.05 | [-1.49, +1.29] |
| INSTANCE | 1 | +0.24 | +1.09 | -2.24 | +0.16 | -0.00010 | -2.49 | [-4.05, -1.11] | -2.40 | [-4.02, -0.89] |
| INSTANCE | 3 | -0.04 | +0.89 | +0.14 | -0.41 | -0.00161 | +0.18 | [-1.00, +1.11] | +0.54 | [-1.15, +2.17] |
| INSTANCE | 5 | -2.04 | -2.55 | -0.54 | -1.65 | -0.00169 | +1.50 | [-1.61, +5.22] | +1.11 | [-0.99, +3.28] |
| STEAD | 1 | -1.10 | +0.80 | +1.48 | -0.04 | -0.00049 | +2.59 | [+1.28, +3.81] | +1.52 | [+0.13, +2.88] |
| STEAD | 3 | +2.04 | +1.90 | +3.41 | +2.96 | +0.00038 | +1.37 | [-0.95, +3.56] | +0.45 | [-1.06, +1.91] |
| STEAD | 5 | +1.95 | +0.27 | +2.30 | +0.38 | +0.00017 | +0.36 | [-1.36, +2.02] | +1.92 | [+0.34, +3.54] |
| Taiwan | 1 | +0.15 | +0.18 | +0.42 | +0.26 | -0.00019 | +0.27 | [+0.01, +0.52] | +0.16 | [-0.03, +0.34] |
| Taiwan | 3 | +0.15 | +0.56 | +0.07 | +0.25 | -0.00075 | -0.08 | [-0.34, +0.20] | -0.18 | [-0.64, +0.27] |
| Taiwan | 5 | +0.24 | +0.54 | +0.29 | +0.54 | +0.00005 | +0.05 | [-0.24, +0.31] | -0.25 | [-0.50, +0.02] |

Trend requires gains against both controls to rise or stay level at each step, with at least two points of growth from Full to Quarter and both error signs at Quarter. Lower also needs positive Q−F lower endpoints. More sequences checks the training counts. Record check requires Trend, More sequences and nonnegative Q−R against both.

| Catalogue | s | Trend | Lower | More sequences | Record check |
| --- | ---: | ---: | ---: | ---: | ---: |
| N. Chile | 1 | no | no | yes | no |
| N. Chile | 3 | no | no | yes | no |
| N. Chile | 5 | no | no | yes | no |
| GEOFON | 1 | no | no | yes | no |
| GEOFON | 3 | no | no | yes | no |
| GEOFON | 5 | no | no | yes | no |
| INSTANCE | 1 | no | no | yes | no |
| INSTANCE | 3 | no | no | yes | no |
| INSTANCE | 5 | no | no | yes | no |
| STEAD | 1 | no | no | yes | no |
| STEAD | 3 | no | no | yes | no |
| STEAD | 5 | no | no | yes | no |
| Taiwan | 1 | no | no | yes | no |
| Taiwan | 3 | no | no | yes | no |
| Taiwan | 5 | no | no | yes | no |

## Underlying tables

[Decision](../results/wave/a_decision.csv) · [Cases](../results/wave/a_cells.csv) · [Forecast seal](../results/wave/seal_a.csv) · [Training roles](../results/wave/splits.csv) · [Training links](../results/wave/pairing.csv)

| Catalogue | Scores | Pairs | Support | Checks | Scarcity |
| --- | ---: | ---: | ---: | ---: | ---: |
| N. Chile | [CSV](../results/wave/a_chile_scores.csv) | [CSV](../results/wave/a_chile_pairs.csv) | [CSV](../results/wave/a_chile_support.csv) | [CSV](../results/wave/a_chile_checks.csv) | [CSV](../results/wave/a_chile_scarcity.csv) |
| GEOFON | [CSV](../results/wave/a_geofon_scores.csv) | [CSV](../results/wave/a_geofon_pairs.csv) | [CSV](../results/wave/a_geofon_support.csv) | [CSV](../results/wave/a_geofon_checks.csv) | [CSV](../results/wave/a_geofon_scarcity.csv) |
| INSTANCE | [CSV](../results/wave/a_instance_scores.csv) | [CSV](../results/wave/a_instance_pairs.csv) | [CSV](../results/wave/a_instance_support.csv) | [CSV](../results/wave/a_instance_checks.csv) | [CSV](../results/wave/a_instance_scarcity.csv) |
| STEAD | [CSV](../results/wave/a_stead_scores.csv) | [CSV](../results/wave/a_stead_pairs.csv) | [CSV](../results/wave/a_stead_support.csv) | [CSV](../results/wave/a_stead_checks.csv) | [CSV](../results/wave/a_stead_scarcity.csv) |
| Taiwan | [CSV](../results/wave/a_cwa_scores.csv) | [CSV](../results/wave/a_cwa_pairs.csv) | [CSV](../results/wave/a_cwa_support.csv) | [CSV](../results/wave/a_cwa_checks.csv) | [CSV](../results/wave/a_cwa_scarcity.csv) |

These tables were generated after checking 1,110 scores, 1,290 paired comparisons and 150 scarcity contrasts. The verification used 0 exact flags to resolve rounding boundaries. An em dash denotes an undefined numeric quantity. The aggregate SHA-256 is 4c988b3611f436decf42988d5277146af1ebf19d4b869116d84fc7cb9514e5db.

[Generator](../experiments/wave_tables.py) · [Checker](../experiments/wave_public.py) · [Reproduction](wave-reproduce.md)
