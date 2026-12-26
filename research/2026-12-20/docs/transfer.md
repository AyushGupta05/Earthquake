# Additional regression tasks

The decision method should apply to an ordered target outside earthquakes. This local protocol was written at 12:18 UTC on 20 December 2026 after checking the schemas and before fitting the forests. The four public UCI datasets have distinct units. There is no pooled error in their original units. The historical five-catalogue success test does not include these tasks.

## Data

* [Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), hourly Washington, DC demand. Exclude the record index and the two counts whose sum is the target.
* [Seoul Bike Sharing Demand](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand), hourly rented bikes. Include the functioning-day indicator and weather.
* [Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction), appliance energy use in Wh. Exclude lights and both random variables.
* [Abalone](https://archive.ics.uci.edu/dataset/1/abalone), ring count from physical measurements and sex. Use one-hot sex indicators.

For the first three tasks, use calendar features and measured covariates for the same interval. These are contemporaneous regressions, not future demand forecasts. Hold out the final 20% of distinct days in chronological order. Also report a random 20% of distinct days using seed 3671, to separate ordinary generalization from changes over time. For abalone use an 80/20 random row split only. For each task define the high tail as values at least the training sample 95th percentile. Use the first floor(0.8 n) units for training after ordering or random permutation. Keep ties. If a test tail is empty, leave its MAE undefined.

## Forecasts and comparisons

Use empirical leaf distributions as in [quantile regression forests](https://www.jmlr.org/papers/v7/meinshausen06a.html). Each tree contributes the observed label histogram of all training points in its terminal leaf. Use 101 equal-width bins centered between the training minimum and maximum, with linear interpolation inside a bin. Translate the grid so the lowest bin starts at 3.95 to deactivate the earthquake-specific alert guard, then convert all predictions back to the original units. All outcomes are evaluated as observed even outside the training range.

Use independent banks of 64 trees each. The reference is a bootstrapped random forest with 75% feature subsampling and minimum leaf size five. The equal pool also uses extremely randomized trees at the same settings without bootstrap, a fully grown random forest with all features, extra trees with all features and minimum leaf size two, and a random forest with half the features and minimum leaf size twenty. Add four independent banks matching the reference to obtain a pure 320-tree control. Runtime and number of leaves can differ.

Use exactly the original P2 and P3 risk settings. Price on the training inputs only. Compare with the reference, the pure ensemble, direct pooling, the corresponding unguarded and protected weighted median at the same price, zero price, absence of the probability band and a half move toward the pooled median. Report absolute MAE, high-label MAE, individual high-label harm counts, and the maximum empirical CVaR change across 95–99%. Report failures. The chronological split is intentionally demanding and may also leave few high labels. Extrapolation beyond observed labels is not expected from the forest.
