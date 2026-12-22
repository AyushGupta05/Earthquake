# Four previously unused time splits

[Scope and stop](decision-window.md) · [Existing forest panels](grid-transfer.md)

The project has used 53 tabular datasets in two broader panels and four UCI tasks in an earlier exercise. Their random folds or previously scored time splits cannot serve as fresh evidence. This benchmark uses four other UCI archives. At the point of writing I had inspected the repository, UCI descriptions, file names, checksums, headers and row counts. I had not fitted on the four archives, computed target distributions, selected targets using test support or examined any test errors. These are new to this project. They are public research data.

## Observations and roles

| Task | Recorded target | Fit | Calibrate | Final |
|---|---|---|---|---|
| [Gas turbine](https://archive.ics.uci.edu/dataset/551/gas+turbine+co+and+nox+emission+data+set) | CO emission in mg/m³ | 2011–12 | 2013 | 2014–15 |
| [Beijing](https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data) | Hourly PM2.5 concentration in µg/m³ | 2010–12 | 2013 | 2014 |
| [Online news](https://archive.ics.uci.edu/dataset/332/online+news+popularity) | Number of shares | First 60% of publication days | Next 20% | Last 20% |
| [Metro traffic](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume) | Hourly westbound traffic volume | Through 2015 | 2016 | 2017 onward |

Use the **99th percentile of fit labels only**, linear interpolation, inclusive membership, in each task. Preserve raw labels in scoring, including unseen values outside the training range. Compare original-frequency MAE and MAE on the high subset on the same records. Report sample sizes, prevalence shift across roles and distinct supporting blocks. A missing high subset is inconclusive and never a pass. Do not pick a second threshold if sample sizes are small.

* Use the turbine's nine non-emission measurements. Exclude NOx, file year and record position. UCI specifies the first three years for training and cross-validation and the final two for evaluation. Hours are ordered within each file but have no timestamp. Group consecutive runs of 168 rows separately per year for dependence checks.
* For Beijing use the six numeric meteorological variables and wind direction. Omit the row counter. Exclude rows with missing labels. For both hourly calendar datasets add month, day of month, weekday, hour and sine and cosine of month, weekday and hour. Do not include year or raw timestamp.
* For news, order distinct days by decreasing days since publication at acquisition. Use floor positions at .6 and .8 of the number of distinct days. Retain one record per URL, the earliest published occurrence and then the first file row on a tie. Exclude the URL, time since publication, keyword and reference share histories, and the five topic proportions that may depend on a whole-corpus fit. This leaves content, channel, weekday and sentiment summaries. The label has varying exposure time. The exercise measures transfer across publication dates with exposure confounded. It cannot establish prospective popularity over a common duration.
* Collapse multiple weather rows at the same Metro timestamp to the first file occurrence before sorting. Include holiday, temperature, rain, snow, cloud proportion and the broad weather category. Treat the literal holiday value None as a category. Omit the fine-grained weather description. Weather and turbine measurements concern the same hour as the label. These are contemporary regressions.
* Group Beijing, news and Metro by consecutive seven-calendar-day blocks within each role, with the first observed day of each role as origin. Do not divide a day between roles. Learn any numeric imputation and categorical vocabularies from fit records only. Unseen categories have all zero indicators. Exclude the time block identifier from the predictors.
* For an additional comparison to a randomized design, permute these complete blocks once with seed 90241 per task, keeping the three original numbers of blocks. Refit everything on this assignment, including the training percentile. Treat this as a paired diagnostic. The chronological results are primary. Seal all four chronological sets of predictions before training on the randomized splits. Finish predictions for both designs before scoring either on test outcomes. Randomized fits may include records from the chronological evaluation period. Keep their parameters and transformations separate and do not use randomized results to modify the chronological procedure.

The aim is transfer under changes in time and prevalence. Temporal ordering alone does not identify the type of shift. The four sources have distinct labels, units and collection processes. They cannot support a claim about every future regression task.

## Sources and integrity

* [Gas Turbine CO and NOx Emission Data Set](https://doi.org/10.24432/C5WC95), UCI Machine Learning Repository, 2019.
* [Chen, Beijing PM2.5](https://doi.org/10.24432/C5JS49), UCI Machine Learning Repository, 2015.
* [Fernandes, Vinagre, Cortez and Sernadela, Online News Popularity](https://doi.org/10.24432/C5NS3V), UCI Machine Learning Repository, 2015.
* [Metro Interstate Traffic Volume](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume), UCI Machine Learning Repository.

These SHA-256 values identify the unchanged source archives retained locally. No records or article URLs are republished.

~~~text
55fdb1acc25f05bd9c77aac285c424e9154ffb0dbf1bbadb56b69a1142231295  turbine.zip
40cdd29c24918e855133dce280ff59779bb0b5852898e05bafcf422a4cc0a175  beijing.zip
dba2ae526f62ccef6f2f8efb53b0268319f4d0d2719bb98d88958cfe31d58a22  news.zip
b99aeabcbd6cc86f642da3a79d90883425798f58abd3b3302da2fa19dda73768  metro.zip
~~~
