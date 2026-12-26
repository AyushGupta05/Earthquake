# One learned cutoff is sufficient for each pair of forecasts

[P68 experiment](protocol-68.md) · [Python implementation](../experiments/cut_gates.py) · [Native code](../experiments/cut_gates.cpp) · [Checks](../tests/test_cut_gates.py)

## What changes

Suppose a service has one magnitude estimate for ordinary users and another for users who care more about large earthquakes. The second estimate can be smaller. We want to enforce the order **on every input** while preserving expected absolute error **separately for each user** under the law used for fitting. The law can be empirical. The [two-portion construction](finite-order.md) can do this with two binary choices for an earthquake threshold. There is a simpler solution. For a crossing \(a>b\) give both users

\[
        c=\operatorname{clip}(t,b,a).
\]

Every crossing in this comparison uses the **same learned scalar** \(t\). Ordinary, large-event and all intermediate prices defined using a single threshold T need only three options. Choose the lower input, clip T between the inputs, or choose the upper input. In general three is minimal. For continuously varying label weights one scalar still suffices. This is a result about the menu. It does not imply better earthquake forecasts at a chosen operating point.

## The exact condition

Write \(p\preceq q\) for strictly positive label weights with \(q(y)/p(y)\) nondecreasing. Prices are such weights. Risk is \(R_p(f)=E[p(Y)|f(X)-Y|]\), including a normalization if desired. Scale factors independent of y have no effect. Assume bounded forecasts and finite risks with integrable price weights. We allow a finite ordered menu of arbitrary supplied forecasts. Each position i may stand for a set of prices with a least and greatest element under this order. The greatest price on the left must precede the least on the right for every required comparison. This applies in particular to consecutive intervals of a price curve.

**Theorem.** For every joint law of forecasts and labels there is an ordered repair preserving or improving every position's risk at every one of its assigned prices, with one fitted cut per comparable pair. Prediction uses only the forecast vector and these cuts. Conversely, if for two assigned prices the stated ratio order fails, no such universal result is possible even with unrestricted fitting and arbitrary postprocessing of the forecast vector.

### Construction

On the current inverted pairs \(a(X)>b(X)\) take an intermediate price w, e.g. the least price on the right. Minimize \(R_w\) of the common clipped value restricted to these rows only. This is a global minimum along a one-parameter path, and the objective need not be convex. Both extreme cuts are available, including limits represented by the known forecast bounds. Take any minimizer. Apply it to this pair's inversions and leave other rows unchanged. Visit all pairs in decreasing gap or in the [optimal parallel schedule](parallel.md). The earlier order proof applies directly to any common replacement between the two endpoints. It also works on a finite partially ordered set by decreasing gap in a linear extension, skipping incomparable pairs.

### Proof of risk protection

For level z and price w put

\[
 H_w(z)=E[{\bf1}\{b<z<a\} w(Y) (2{\bf1}\{Y>z\}-1)] .
\]

Integrating this function between two levels gives the risk **saving** from raising the clipped prediction between them. This follows by integrating the slope of absolute error and exchanging expectation and integration. Endpoint and tie conventions affect a set of levels of measure zero. Let \([A,B]\) contain all forecasts. The chosen t maximizes \(F_w(s)=\int_A^s H_w(z)\,dz\). Consequently

* \(\int_{u}^{t}H_w\ge0\) for every \(u\le t\).
* \(\int_t^{v}H_w\le0\) for every \(v\ge t\).

For any right price \(q\succeq w\), multiplying the positive part above z by \(q(Y)/w(Y)\) multiplies it by at least \(q(z)/w(z)\). The negative part is multiplied by at most this amount. Thus \(H_q(z)\ge(q(z)/w(z))H_w(z)\). A nonnegative nondecreasing function is an integral of nonnegative upper-step functions. The first set of inequalities gives \(\int_A^t H_q\ge0\). Hence the right user benefits weakly by moving from b to the clipped value. For the left price \(p\preceq w\), \(H_p(z)\le (p(z)/w(z))H_w(z)\) and \(p/w\) is nonincreasing. The second set gives \(\int_t^B H_p\le0\). Therefore moving **back** from a to the common value also cannot increase risk. One can use Stieltjes integration or the layer-cake formula in both steps. For finite positive weights on a compact real interval the monotone ratios are bounded there.

For necessity choose \(y_1<y_2\) at which \(q/p\) falls. Put the ratio of the probabilities of \(y_2\) and \(y_1\) strictly between \(p(y_1)/p(y_2)\) and \(q(y_1)/q(y_2)\). Let the inputs be constant. The unique minimizer for p is now \(y_2\), and for q it is \(y_1\). Use these as the crossed inputs. Any rule matching both minima must reproduce both constants almost surely. That contradicts order even if independent randomization is allowed.

### Finite representation and its lower bound

If all the required ratios are constant within K common consecutive label bands, maximize F over the **K+1 band endpoints** only, including the two extremes. Every integral in the proof is then a finite sum over entire bands. Monotone sequences of ratios are nonnegative sums of indicator vectors of final or initial segments. The proof still goes through. This includes the earthquake price
\[
 p_s(y)=1-s+s{\bf1}\{y\ge T\}/\pi .
\]
Here \(\pi\) is fixed and positive. A right price of 1 is covered by taking a limit when the intermediate price is below 1. When the intermediate price is 1 itself take the best cut at or above T. Raising b to T on inversions where possible cannot increase high-label error, and the best of the remaining options can only improve the result. Any reduction from a now benefits low labels and cannot harm high labels in expectation. This also covers a finer grid containing T.

**Sharpness for one pair.** Fix K possible inputs \(j=0,\ldots,K-1\), with \(b_j=3j,\ a_j=b_j+1\). Each pair lies strictly inside its own band. Use common probabilities proportional to \(Q^{-j}\), \(Q>3\), and prices \(p=1,\ q=Q^{2j}\) on band j. Consider K+1 deterministic label laws indexed by k. The label is \(a_j\) when \(j<k\) and \(b_j\) otherwise. The left user's old total, ignoring the common normalizer, is \(\sum_{l\ge k}Q^{-l}\). For any \(j<k\) this permits absolute error at most \(1/(Q-1)<1/2\) at j. Similarly the right user's old total is \(\sum_{l<k}Q^l\). For \(j\ge k\) the right user's pointwise error is less than \(1/2\). Order forces **both** outputs above the midpoint on the first k inputs and below on the rest.

The input law, scores and price functions are identical across these laws. Any deterministic encoder and decoder allowing the decoder to see just those inputs and a fitted message must distinguish all K+1 possibilities. This is a worst-case lower bound on the number of available messages, including for rules that need not be cuts. For K=2 the two prices in this construction are an ordinary price and, up to scaling, one of the intermediate earthquake prices. It proves the three-state claim. It does not lower-bound total bits for d positions. There may be better joint compression across gates.

## Computing and estimating the cuts

On empirical data each moving observation with mass m, including the price weight, contributes objective-slope jumps \((-m,2m,-m)\) at \((b,\operatorname{clip}(Y,b,a),a)\). Sort and scan in \(O(n\log n)\) time per pair. For a fixed threshold the three options take linear time. [The native implementation](../experiments/cut_gates.cpp) integrates the observed atom and piecewise-uniform posterior of the historical price experiment separately. It uses training prevalence throughout, even to score the test prices. The scalar estimates below instead report conditional high MAE using the test prevalence.

A gate maps its two inputs to
\[
  (\min(a,\max(b,t)),\ \max(b,\min(a,t))).
\]
These lattice expressions are jointly 1-Lipschitz in all three arguments in the maximum norm. Composing them preserves this property in **all the inputs and learned cuts together**. A uniform error of \(\eta\) in all the cut values costs at most \(\eta\) in any forecast, irrespective of the depth and the number of comparisons. This also bounds any one user's risk change by \(\eta E[p(Y)]\). The earlier two-portion binary choices need no quantization but may produce values other than the two endpoints or T.

For example, fix the bank, intervals, price functions and schedule in advance. Suppose n independent calibration units carry bounded losses, and the per-unit difference from a given supplied forecast is in \([-D,D]\) at each of P named prices, with the per-unit price mass at most W. With m comparisons, each having at most L predetermined cuts, with probability at least \(1-\delta\) every fitted rule satisfies
\[
 \Delta_{\rm pop}\le \Delta_{\rm cal}+D\sqrt{2(m\log L+\log(P/\delta))/n}.
\]
This is one-sided Hoeffding and a union bound. Affine price intervals need only their two endpoints. For continuous learned cuts on a length-R interval use an \(\eta\)-net with \(L\le 1+\lceil R/\eta\rceil\) and add \(2W\eta\) on the right by joint nonexpansion. The statistical term can be vacuous for rare events. The historical bank was also fitted using calibration labels, so these are **not confidence statements for the reported experiments**.
## Empirical check on the original five

We used identical [P24](frontier-certificate.md) supporting mixtures as inputs for all methods. There were 75 fold and deadline fits, 28,956 pairs and 11,647,791 test record and deadline combinations. Of these, 10,771,351 had an initial order violation. Each method removed every violation and preserved each user's costs on all 75 **design laws**, using tolerance \(10^{-8}\). The three-state version chose the internal cut T 10,812 times. These switches need not affect any given new record.

| Rule | Fits with all endpoints protected on test at \(10^{-9}\) | Worst endpoint increase | All MAE | High MAE |
|---|---:|---:|---:|---:|
| P36, two binary choices | 11/75 | 0.01249 | −2.4691% | −30.9136% |
| P68, one three-state choice | 11/75 | 0.01249 | −2.4688% | −30.9100% |
| P68, optimal parallel depth | 11/75 | 0.03164 | −2.4672% | −30.9082% |
| P68, half-unit grid | 4/75 | 0.01249 | −2.4661% | −30.9124% |

The last two columns use the same single product-selected action and historical free-mixture reference, with equal averaging of the 15 percentages. All four passed the point criterion in all 15 cells, but only 12/15 passed the additional 95–99% absolute-residual CVaR check. The three-state rule changed 2,613,998 individual scalar predictions by more than \(10^{-8}\) compared with P36 binary. The biggest change was about 0.218 magnitude units. For P68 the strict crop replay gave −2.51% and −31.09% with 15/15 passes. Retrained GEOFON gave −4.16% and −17.14% with 3/3 passes. The earlier Chile trigger comparison was available only at one second and passed with −2.28% and −36.39%. None establishes a prospective warning result.

The ternary construction earns its place by the characterization and reduction in required information. Average scalar performance is essentially unchanged. The losses at some individual prices for most held-out fits are a direct warning against interpreting a guarantee on one law as protection whenever a catalogue changes.
## Closest prior ideas

Positive ratios, single crossing and monotone comparative statics have a long history. [Karlin and Rubin](https://statistics.stanford.edu/technical-reports/theory-decision-procedures-distributions-monotone-likelihood-ratio) treat monotone likelihood ratios in decision theory. [Quah and Strulovici](https://doi.org/10.3982/ECTA7583) study interval dominance, including monotone changes in optimizers. The suffix and prefix argument above exploits the same broad structure. Whether the best forecast moves with price is an older question.

The work on [order-restricted location and scale estimation](https://arxiv.org/abs/2301.00690) studies specific families of underlying parameters and estimators. [Flexible model aggregation](https://arxiv.org/abs/2103.00083) provides a closer predictive baseline with quantile sorting and projection. [Online quantile omniprediction](https://arxiv.org/abs/2610.21342) concerns simultaneous online competition for proper losses. [Monotone online conformal prediction](https://arxiv.org/abs/2605.12668) enforces nested uncertainty sets across confidence levels.

The paper-sized claim worth testing is the **form and information cost of an offline repair of arbitrary existing forecasts**, with all ordered price intervals retained individually. It is narrower than the general theory of comparative statics and answers a different question from finding a family of optimal weighted quantiles. I did not locate the clipped-gate construction and sharp one-pair message bound together in the work inspected. This cannot establish publication priority.
