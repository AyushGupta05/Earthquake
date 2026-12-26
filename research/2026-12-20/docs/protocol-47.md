# P47. Allocate a specialist's corrections to inputs enriched for high labels

20 December 2026, 21:21 UTC. Exploratory. I know all prior P36 and P45 archive results, including their comparisons with eqdgr and the five-family pool. The P45 rule I have been discussing is excellent versus the mix and pool medians but loses to eqdgr on many high-label errors. P36 beats eqdgr in all 15 archive comparisons but typically gives up some mean accuracy against the pool. No California magnitude results yet. Do not change P03 or P39.

Take u from P45_peer because its improvement over the pool was less fragile. Take v from P36_binary_mean because it had stronger mean results than P36 while still outperforming the prior project method. Let q be the five-family pooled probability of a label at least T for this input. Use the *training-fold* high-label frequency p, computed before panel sampling.

For a fraction g between zero and one and any nonnegative movement weight w(x), maximize

    E[w(X) (g(X) - g(X)^2/2) | Y >= T] - k E[w(X) g(X)].

This is a surrogate for giving a specialist more control over cases enriched for the high labels. Under conditional probability q the maximizing g is (1 - k p / q) clipped to [0,1]. Return zero when p or q is zero. This is a standard positive-part density-ratio calculation. It does not optimize actual MAE and gives no guarantee of improving the chosen pair of forecasts. Test **P47**, k=1 and u + g(v-u). Issue it continuously. The absolute movement is a natural w. For the squared regret against a full intervention the surrogate uses that same weight in both expectations. Test k=0.5, 2, 4, a square-root ratio, the equal-prior squared classification rule q/(q+p), only upward movements (recompute the anchor at the original u), swapping P45 or the pool for u, swapping P36 for v and using P36_raw for v. Compare constant 1/4, 1/2 and 3/4 interpolation and a binary threshold. No per-catalogue setting or test prior.

Apply the original ledger, P39 and P40, including alternate labels and individual deadlines. Report paired all-record and high-label MAE against the reference, pool and eqdgr together as a stricter exploratory objective. Repeat at strict deadlines and independent trigger. Report all three comparators even if only a few cells pass. Use the same mapping on the retrained catalogues. A win would identify a useful decision, not establish that this gate is a new contribution.
