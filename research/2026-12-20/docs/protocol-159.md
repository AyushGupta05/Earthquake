# P159. Reassign whole labels while preserving both margins

21 December 2026, 19:01 UTC. The P156 station example, signed calculations and GEOFON pilot are known. I have seen which regression tasks have finished in P157 but have no summary from them. The first P155 pilots and earlier five-catalogue, Japan and capped USGS results informed this proposal. The uncapped USGS and full Chile fits have not finished. All earlier comparisons keep their stated roles. This is an exploratory method for comparing forecasts.

## What is assumed?

For inputs x and outcomes y, suppose the joint law has density or mass proportional to $a(x)b(y)f(x,y)$ with **both** a and b unknown. Only the positive compatibility function f is supplied. For independent records, conditioning on the inputs and the collection of outcomes eliminates both multipliers. Nuisance changes may affect the marginal frequency of high labels. Correlated measurements of the same event do not give independent records.

## What to do

Start with the actual assignment of labels to inputs. Pair rows by a fresh uniform random permutation, leaving the last row unused when the count is odd. In each pair with current labels y,z and inputs i,j, exchange the labels with probability

$$
\frac{f(i,z)f(j,y)}{f(i,y)f(j,z)+f(i,z)f(j,y)}.
$$

Use independent uniforms within each step. Record the mean of all forecast gains and of the same gains multiplied by the high indicator in each state, including the initial one. Weights belong to the recipients. Average these tables before fitting the decision. This is the parallel pairing transition used by [Berrett et al.](https://arxiv.org/abs/1807.05405) for conditional permutation testing. We investigate what *estimation* efficiency it can give when the observed assignment starts in conditional stationarity.

## Mathematical targets

Show unbiasedness, monotone covariance reduction for the full menu and an observable estimate of the reduction at any finite trajectory length. For independent identical records and additive gains, relate the risk to the conditional expectation given the margins and to the orthogonal projection of a single gain on functions of the input plus functions of the label. Bound the error of a spectral calculation involving just two records, uniformly in trajectory length, without requiring rapid mixing of all the assignments. Show when a near-linear amount of work reaches first-order efficiency. Include lack of overlap, dependence, mistaken compatibility and a spectrum concentrated on slow modes.

With no observed high labels every assignment has zero high gain. As an auxiliary experiment, consider replacing one observed label token by a fixed e at or above the cutoff. At each visited assignment, give row i with label y the replacement weight

$$
v_i(e)=\frac{f(i,e)/f(i,y)}{\sum_j f(j,e)/f(j,y)}.
$$

Average weighted contributions to gains at e across all possible replaced tokens. Show exactly which mixture of conditional distributions this estimates. An unidentified distribution of unobserved high magnitudes cannot be recovered this way.

## Validation

Enumerate small discrete paired laws, odd panels, repeated labels and joint gain vectors. Compare to exact probabilities over permutations, check row and column rescaling invariance, the covariance polynomial and its bound, the trajectory dispersion identity, deterministic limits and an intentionally wrong kernel. Check the auxiliary calculation by replacing one token at a time and enumerating afresh. Test actual finite computations against an independent implementation using the same uniforms. Search for equivalent estimators and distinguish existing conditional tests, MCMC variance identities, sufficiency, entropy-regularized transport and projection results.
