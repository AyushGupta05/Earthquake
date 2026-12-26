# P269 · Test the inverse on held-out station predictions

The [P267 checks](threshold-checks.md) are numerical only. The [stacked point comparisons](protocol-268.md) are fitting. I have seen some calibration choices but no held-out results from those fits. All P266 results and earlier catalogue development studies are known.

## Continuous labels

Use the [P268](protocol-268.md) features, weights, partitions and squared-error regression settings. Let b be its plain and pool midpoint. Work on the residual $Y-b$ and add b back when issuing each action. Use the sorted residual grid made from

$$
 0,\quad\pm(.05,.1,.15,.25,.35,.5,.7,1,1.5,2,3,20),\quad T-b .
$$

Equal neighboring values are harmless. The maximum residual support is a modeling assumption. Explicitly check that it covers the calibration records and report coverage on test. In each interval $[l,h]$ let $v(z)$ be $(z-l)/(h-l)$ clipped to $[0,1]$, or $1_{z\ge h}$ at zero width. Train a weighted squared-error model at multiplier four with per-record weight and response

$$
 d=1+3v(z),\qquad y'=[z+3\{h\,v(z)+(z-h)_+\}]/d .
$$

Multiply d by the sampling weight. This corresponds to splitting each label between its bracketing actions in proportions preserving the mean. It gives the exact expected absolute error at each action, without rounding the observations. For the reported population mean m on this interval, $E[d]\,(m-h)=Z(h)$ and $E[d]\,(m-l)=Z(l)$ as in the [two-pass decoder](threshold-means.md). Thus the error proof applies verbatim on positive-width intervals. Collapse a zero-width interval by copying the two recursions across it. Recover the inclusive high probability using the P268 mean, up4 and down4 reports, with the extra up4 report needed because fractional membership differs from the exact cutoff indicator. Apply the same nonnegative stop-loss clipping as P267. Use the decoder directly, with no coherent-law fit required.

## Forecast and ablations

For a high-to-low loss ratio $2^{j/2}$ with $j=0,\ldots,16$, minimize estimated cost over grid actions. Use the lowest action in a tie. Obtain all calibration candidates from predictions holding out the entire calibration block. Apply the half-gain selection rule of P268 to this menu together with all original and point-control options, including the anchor. Call this P269. Compare separately with the new menu and the five original points only, and with other fractions of the gain allowed by P268. Give fixed ratio 1, 4, 16 and 64 results and count whether the new actions are used.

* Omit the lower-weight query and use only the equation for the upper-weighted mean at the cutoff. At an exact singularity use .5. Keep the point-control menu for a matched comparison.
* Use the inverse for the ordinary term with a direct probability regressor at the cutoff instead of either cutoff equation. Train it with weighted squared loss and clip the prediction to $[0,1]$.
* Train the same regressors of $v(z)$ directly for every interval and integrate their clipped values over interval lengths to get the stop-loss curve. Use the direct probability regressor for inclusive high membership. Apply the same action grid, price menu and selection. Include variants restricted to the five original references plus the new menu for the comparisons.
* Retain calibration and test diagnostics for reconstructed call values, probabilities and decision costs where feasible. Specifically compare cutoff Brier errors against direct regression, and the contribution of the added lower-class query.

## Evaluation

Use all 15 pilot comparisons and the same paired criteria as [P268](protocol-268.md). First measure joint success against the original three mixtures and the 15-network pool. Then require both MAEs also to pass against all three tree baselines. Report direct results versus the P268 point method and P264_direct even when the primary test passes. Keep the same assignment and deadline for all methods. The target is still 15/15 against the original neural baseline. To show an improvement from the inverse, require it to change decisions, improve the comparison with the stronger controls and justify its cost against the straightforward probability regressions. Report the limitations of any follow-up selection. No tuned per-catalogue fallback or mixture of test winners.
