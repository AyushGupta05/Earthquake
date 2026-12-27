# More stations or more independent events?

**Sometimes two stations on one event are worth more than one station on each of two events. Sometimes the reverse is true.** In a controlled model the choice depends on whether a second view cancels a common disturbance or repeats the uncertainty that masks the signal. Collecting the right views can matter even when knowledge of the exact pairing adds nothing.

These are analytical and synthetic results. The construction isolates explanations. It does not identify a physical source or prove that the fitted earthquake models meet an error guarantee.

[Training views and exact risk](wave-theory-proof.md) · [Learning a feature direction](wave-theory-direction.md) · [Hidden labels and matching](wave-theory-labels.md) · [Actual peer features](wave-theory-peers.md)

## 1. The barrier is the joint constraint

P248 and P274 each passed both MAE comparisons against the ordinary tree in [4/15 cases](decision-earth-results.md). Even with the answers, the best one- and two-fraction corrections reached a material gain against all three baselines in only [8 and 9 cases](correction-results.md). An applicability check ruled out using the earlier sufficient theory for the full pair in [10/15 cases](correction-scope.md). That motivates a different question. How much additional evidence would a new representation need?

Consider continuous targets from two separated intervals, a high-label rate of 1% and a reference optimal for an existing noisy measurement. A second measurement has an unknown direction of effect, positive or negative. At test the two measurements come from **one record**. We require at least a 5% reduction in MAE on the high interval and no increase in overall MAE.

| Policy at the focal signal strength | Overall MAE | High MAE | Meets both? |
|---|---:|---:|---|
| Frozen reference | 0.03377979 | 0.79502849 | Reference |
| Correct direction | 0.03372128 | 0.75526194 | Yes |
| Same rule in the wrong direction | 0.03408305 | 0.79143909 | No |
| Symmetric rule reaching the high requirement | 0.03383159 | 0.75526180 | No |

[Population calculation and independent simulation](../results/wave/theory_test.csv). The reported policies move slightly inside the tail limit for the numerical check. Even the best single rule covering both signs misses the overall cap at this signal strength of 0.35. At a weaker separation of 0.20, even an oracle told the sign fails. At 0.85 a common policy can work. See [all strengths and prevalence changes](../results/wave/theory_frontier.csv).

In the middle regime, every successful policy identifies the correct sign. Testing the direction is therefore just as hard as satisfying both constraints. The conclusion handles arbitrary predictors given the specified population laws.

## 2. A sharp tradeoff at matched recording count

The synthetic measurements contain three errors. One is private to a record. A second nuisance is shared across stations but can be removed by taking the difference of two views with opposite responses to the source. The third mimics the source itself and is shared by all views of that event. Suppose we can choose how to collect 16 records **already known to be high**. The exact probabilities of failing the two requirements are

| Independent high events × views | Mostly removable | Equal shared variances | Mostly irreducible |
|---|---:|---:|---:|
| 16 × 1 | 8.08% | 8.08% | 8.08% |
| 8 × 2 | **2.39%** | 8.08% | 12.65% |
| 4 × 4 | 5.88% | 14.84% | 20.14% |
| 2 × 8 | 11.84% | 22.38% | 27.34% |
| 1 × 16 | 19.26% | 29.29% | 33.36% |

[Information and exact errors](../results/wave/theory_information.csv). All repeated views balance two opposite loadings. With private variance 0.20 the two shared variances are 0.65 and 0.15, each 0.40, or 0.15 and 0.65, respectively. Single-view distributions are identical across columns. Even infinitely many views of one high event leave failure floors of 18.31%, 29.00% and 33.21% because of shared source-like error.

When sampling **before** learning which events are high, this calculation changes. At 1% training prevalence in the mostly removable setting, 32 independent singleton events give 46.01% failure versus 46.08% for 16 pairs. At 2,048 records the corresponding errors are 6.05% and 1.88%. The chance of seeing no high event matters. The [finite-budget solution](../results/wave/theory_allocation.csv) reduces every predetermined design at even budget to a search over counts of singleton events and balanced pairs. It also checks a shift in training strength.

**A probability of passing differs from an average error reduction.** Eight opposite pairs in the first column give roughly 97.61% probability of selecting a rule that clears both population comparisons. The actual high-MAE improvement averaged over training for that rule is only 4.89%, since a wrong sign costs more than the small margin above 5% on successful fits. The [proof and numerical example](wave-theory-proof.md) separate these two questions.

## 3. Does the true pairing help?

Keep eight high records from four independent events. In each of two batches there are three positive and one negative loadings. Only one positive recording shares the negative recording's event. Hiding that match leaves all the measurements, individual labels and group compositions available. The matched oracle uses the full noise model. A simpler centered learner subtracts the event mean, discarding information from same-loading pairs.

| Probability of failing the joint objective | Mostly removable | Equal shared variances | Mostly irreducible |
|---|---:|---:|---:|
| Best learner given true links | 13.16% | 19.13% | 21.95% |
| Best learner with matching hidden | 14.25% | 19.32% | 21.96% |
| Pool all oriented observations | 17.80% | 20.14% | 22.04% |
| Center within true event | 16.11% | 24.20% | **28.38%** |
| Center after a matched shuffle | 21.85% | 24.20% | **25.71%** |

The [correspondence table](../results/wave/theory_correspondence.csv) gives exact values except for the best hidden learner in mixed batches. Its excess risk over the oracle is estimated with paired standard errors of 0.0140, 0.0035 and 0.00043 percentage points in the three columns. The most informative experiment can ignore the matching and cannot do worse. **A particular centering procedure can be worse even with correct links.** In the last column it loses to both simpler controls. In a second layout, where every event has balanced loadings, the best learners with and without links tie exactly across the full sweep.

The benefit need not grow monotonically as independent high events become scarcer. In the first column the gap between the shuffled and true centered error rates is 1.26 percentage points with 32 rare events, 5.74 points at four and 4.56 points at two. These are probabilities of choosing a bad policy, a different quantity from the empirical tail-MAE percentages.

## 4. What should a general ML paper try to establish?

* **A necessary direction, even for nonlinear rules.** For a weak extra feature and a Bayes-optimal base predictor the maximum absolute high gain under the cap is locally proportional to the square root of the chi-squared divergence of the two feature laws. In a Gaussian model the gain is first order in the signal if the sign is known and second order if one must cover either sign. In higher dimension, any rule attaining a fraction $\kappa$ of the leading gain on several directions puts those directions in a common spherical cap of cosine at least $\kappa-o(1)$. A projection nearly attains the converse. The [derivation](wave-theory-direction.md) gives a sharp required accuracy on the learned direction and the corresponding effective number of high observations.
* **The value of true links depends on label access.** As rare training prevalence falls, the [hidden-label proof](wave-theory-labels.md) separates three recording budgets. If high flags are known, the required count grows like inverse prevalence. Without flags but with grouped, independent clues to rare membership it can grow like inverse prevalence times its logarithm. With all links hidden, or with a bounded amount of evidence per event, the construction can require inverse prevalence squared. The proof gives an exact limiting error for arbitrary predetermined sampling designs under the stated assumptions. Importantly, a shuffle that preserves label bands can retain the logarithmic benefit, even in the absence of physical correspondence.
* **A way to falsify the peer interpretation.** The [peer calculation](wave-theory-peers.md) checks what the actual signed distances can encode. Their conditional mean reverses the order of remaining station biases under a common pair distribution. Changing the peer pool by station can reverse this conclusion. A simpler peer-mean target would have unit sensitivity under a weaker condition. There is no guarantee that a boosted tree will use the distances correctly.

The [prior-work audit](wave-priority.md) explains why familiar loss formulas, training-only views, paired design effects and the sample-size orders alone are insufficient novelty. The mathematical pieces worth independent challenge are the near-equivalence between protected gain and direction estimation, and the sharp transition when learning from unlabeled groups. The earlier population theorem had a different set of assumptions. No empirical gate is relaxed by these deductions.

## 5. Where this applies to the actual experiment

Once its training data are fixed, route A's four extra columns are functions of the existing expanded features F. A gain over a matched F tree can demonstrate better use of limited training data. The synthetic oracle receives a genuinely additional measurement compared with its base-score-only reference. Neither oracle performance nor a lower bound from the label-free setting transfers directly to the supervised comparison. The true-pairing control preserves less information than a learner with a physical nuisance model. The band-preserving shuffle retains more than a fully unlinked sample. The [observed overlap diagnostic](wave-overlap.md) shows that the eligible high pairs in two quarter-budget catalogues could not be broken at all.

The historical evaluation also illustrates why counting high recordings can overstate precision. Write $s_g$ for sequence $g$'s fraction of high recordings. If the paired error has an independent shared sequence component of variance $v$ and independent private variance $u$, its high-mean variance conditional on the counts is $v\sum s_g^2+u/N_H$. The effective count for the **shared component only** is $1/\sum s_g^2$. With $K$ contributing sequences and largest share $s$, Cauchy–Schwarz gives an upper bound $[s^2+(1-s)^2/(K-1)]^{-1}$. These quantities describe concentration of the evaluation weights. They are unrelated to the number of training events in the preceding simulation.

| Historical evaluation, same rows at each deadline | High records | High sequences | Largest share | Upper bound on shared-component count, rounded up |
|---|---:|---:|---:|---:|
| [Northern Chile](../results/decision/earthquake/chile_support.csv) | 103 | 8 | 27.18% | 6.69 |
| [GEOFON](../results/decision/earthquake/geofon_support.csv) | 562 | 46 | 7.65% | 40.32 |
| [INSTANCE](../results/decision/earthquake/instance_support.csv) | 1,757 | 11 | 28.29% | 7.61 |
| [STEAD](../results/decision/earthquake/stead_support.csv) | 1,676 | 456 | 2.98% | 338.00 |
| [Taiwan](../results/decision/earthquake/cwa_support.csv) | 82,763 | 103 | 7.40% | 72.07 |

These are arithmetic sensitivity calculations under an explicit variance model. Neither independence across sequences nor a particular shared variance is known. Report paired sequence uncertainty and influence, and keep recording-weighted and event-weighted scores separate.

## Reproduce the checks

The local SHA-256 records on 26 December 2026 were captured at 14:26:59 UTC for the initial plan, 14:37:00 for the hidden-label extension and 14:49:09 for the direction checks. These are local audit times. The initial correspondence run stopped while concatenating arrays by dictionary key. Selecting each method's own batches fixed the indexing, then the entire simulation was rerun at the original seeds. The later deterministic checks address deductions made after the first synthetic calculations.

Numerical stress tests beyond the planned sweep exposed three limitations. Widening the root interval for prevalence $10^{-30}$ reproduced all 12 original tables. Switching to log information when correlation is very small prevented overflow. A stable exponential equation for the crossing at prevalence very close to one changed only the last digits of the same crossing value repeated on 16 allocation rows (maximum change $2.45\times 10^{-15}$ or less). Other values were byte-identical. The finite search reports only certified optima and stops with an error if the envelope still leaves open possibilities above two million views.

Run from the research directory with the Mac requirements and one CPU thread. The following commands need no private data.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python -W error -B -m unittest discover -s tests -p 'test_wave_theory*.py'
python -W error -B -m experiments.wave_theory_checks --verify
```

The [manifest](../results/wave/theory_manifest.json) pins versions, seed and output hashes. Byte equality is an environment-specific test. Use the command's `--out` option with a fresh directory and omit `--verify` to regenerate the tables elsewhere. The [initial checks](wave-theory-plan.md) used 200,000 paired trials per variance and layout, nested across training budgets, and one million test records per class. The [label-access](wave-theory-extension.md) and [local direction](wave-theory-local-checks.md) checks came later and are marked separately. The calculations check a theory using known distributions. They do not supply independent validation or a basis for recommending submission of the fitted predictor.
