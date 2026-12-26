# Holding the input and response marginals fixed

The [four-input proof](wave-order.md) detects every crossing by changing the prediction task. It uses two response intervals which can be extremely narrow. It leaves open whether changing the response distribution is essential.

This follow-up asks whether the same information comparison holds with **one fixed, smooth, everywhere positive response density** on $[0,1]$, a uniform scalar input, and smooth, positive joint densities under each population. Keep the threshold, the relative high-MAE improvement and zero overall tolerance unchanged. The test law can still depend on the two experiments through its conditional response distribution. Seek upper and lower bounds for the unavoidable violation when one experiment passes and the other cannot.

Proposed route after deriving the reduction, before opening waveform outcomes. Map one continuous coordinate into the four input groups and a within-group quantile. Couple lower and upper responses at that quantile. Then smooth both ranks with beta kernels preserving their margins. Verify that the benchmark median converges and that no new rule can exploit the perturbation to invalidate the bound. Check both crossing examples with a single polynomial response distribution by rational arithmetic. This concerns existence. Allowing arbitrarily large density derivatives may matter.

This is the final planned theoretical extension in the study. It changes none of the empirical decisions.
