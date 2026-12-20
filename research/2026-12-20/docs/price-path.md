# How hard is it to beat an ordinary score threshold?

[Full price path](../experiments/quantile_path.py) · [fold-wise envelope](../experiments/price_envelope.py) · [checks](../tests/test_quantile_budget.py)

This is a retrospective upper benchmark for a restricted class of competitors. It uses the evaluation labels. No candidate consults the results when acting. A win here is more demanding than beating the corresponding fitted probability rule. A loss does not tell us that a particular trainable method can achieve that result.

## Rival class

Use the exact same reference, pooled probability, 24 positive prices, nonpositive gain and protected movements as in [P11](quantile-budget.md). Score each positive-price piece by \(s_i^\gamma/c_k\) where \(s_i\) is estimated exceedance probability. Consider powers \(\gamma=1/2,1,2\). Buy every piece above a threshold, and an arbitrary **common fraction** of the pieces tied at the boundary. Only positive scores enter. A row has strictly decreasing efficiency in price. Its own purchases are consequently consistent with a single point forecast.

## Entire price path

Sweep from the highest efficiency to the lowest. For a tied group let \(a_i\) be the signed error immediately before buying any of the group, and \(d_i\) the available length. At fraction \(v\) the numerator of the absolute-loss change within the group is
\[
 \sum_i\{|a_i+v d_i|-|a_i|\}.
\]
The tail difference is affine in \(v\), since every moving forecast stays below the threshold. Overall difference is continuous and linear between the endpoints and the interior crossings \(v_i=-a_i/d_i\). The gap from the chord at any \(v\) equals
\[
 2(1-v)\sum_{v_i\le v}(-a_i)+2v\sum_{v_i>v}(a_i+d_i)
\]
where both sums run only over interior crossings. Sorting and cumulative sums insert every kink efficiently. For any actual mean-error budget, find the last feasible point along the resulting polyline, including interpolation within the last segment. This is exact in real arithmetic for the stated class, including partial purchases with tied scores. It cannot choose arbitrary tie breakers or a different threshold for each case.

The first output series, named *price_path* in the results directory, uses a common price across all folds within one cell. It is a diagnostic for a simpler class than the actual fitted policies.

## Independent choices per fold

Give the competitor access to the outcomes in each of the five held-out folds. It can choose a separate price in each fold and randomize between rules. Include the unchanged reference. The comparison concerns the expected errors under that randomization. Retain the lower convex efficient boundary of each fold in the plane of overall and high-label MAE differences. Weight the two coordinates by the respective shares of the catalogue's records and high records. Empty tail folds contribute zero to the tail coordinate.

The attainable set for the whole catalogue is the Minkowski sum of these weighted convex sets. Its efficient boundary starts with the sum of the least costly vertices and follows the merged list of edges sorted by slope. This follows by minimizing a common nonnegative linear combination of the two errors within each fold. The output series *price_hull* gives the vertices, with *union* allowing a mixture over the three powers **within** each fold.

*price_envelope* reports the best achievable high-label error at a candidate's mean change. It also inverts that frontier. The field **cost_to_match** gives the extra overall MAE the comparator needs to equal or beat the candidate's tail error. A small positive value makes a nominal frontier win fragile. The columns starting with **wins** allow 0.000001 to 0.002 extra overall error for this comparison only. They do not relax the strict requirement against the original reference. A tolerance of \(10^{-11}\) handles numerical comparisons on the hull. It is absent from the pass/fail rule on the original observed MAE.

The envelope should always contain the same-power fitted probability rule. The code checks that fact. Competing families can still be stronger, particularly methods with a different ranking or different features. Further, matching a point on the full retrospective curve is a different question from demonstrating superiority with sequence uncertainty or after correcting for selection.
