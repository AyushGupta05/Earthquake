# P221. Can one learn a whole robust price path for future signals?

22 December 2026 at 03:09 UTC. [P216](universal-rank.md) gives an exact finite-sample identity. The [P218](protocol-218.md) experiment just reproduced a failure of empirical optimization on a growing single-price example. P219 and P220 are still running. This is a separate theory question.

For independent signals with the maps, masses, order, references and fixed CDF bounds taken as given, find **one learned distribution per new signal**. Ask for a uniform population bound for every mixture price chosen after seeing the training data, with no logarithm in the number of prices, windows, ranks or signal types. Look for a matching lower bound for two classes with positive probabilities and restricted prices. Do not assume the class probabilities or CDF bounds are correct in any real catalogue.

## Proposed approach

For each window W aim to make the loss from replacing the original coupled game by separable absolute losses as small as possible. In the notation of P216, at a population prefix S let h(S) denote the minimum expected cost over ranks in W. For candidate atoms z define the difference
$$
2h(S)+E[b(1-2\,1_S)(z-a)]-E[b(|a-Q(r)|-|z-Q(r)|)] .
$$
The first two terms are upper bounds on the true worst gain of z. The last term is a pure-rank gain. At the population greedy assignment the maximum over both S and r should be zero. Prove this with ties and arbitrary distributions of signals. Relate the defect to regret over all prices. Enforce monotonicity in the probability windows across all atoms of a signal.

Investigate a data split with empirical prefix costs and variation estimates on the first sample. On the second sample use a previsible player maximizing over ranks and thresholds in each window and a joint isotonic quantile best response. Average the fitted atoms as functions of the new signal. Try to get the sampling rate by learning each ordered coordinate at the scales of its physical variation. Verify the reduction independently on small examples. Compare to smoothing the cost, discretizing scores or using the exact finite method. If an easier derivation works, use it.
