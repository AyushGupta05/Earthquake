# What would be new about a protected tail correction?

26 December 2026 · [Frozen plan](14-hour-research-plan.md) · [Earlier review](direction-prior.md) · [Measurement problem](direction-measurements.md)

**Do not claim a new prediction family.** The proposed correction is exactly a two-input Choquet integral. A useful empirical result could justify a future evaluation. A methods paper would need a distinct result about learning or the amount of information needed under an explicit safety constraint. This review preceded the new two-fraction scores.

## The exact equivalent

Let $a$ denote the challenger and $b$ the baseline. Put mass $\mu(\{a\})=s_+$ and $\mu(\{b\})=1-s_-$, with $\mu(\emptyset)=0$ and $\mu(\{a,b\})=1$. These are the two free values of a normalized monotone capacity. Applying [Grabisch, Kojadinovic and Meyer, Definitions 2.1–2.2](https://ikojadin.perso.univ-pau.fr/kappalab/pub/GraKojMeyEJOR2007.pdf) gives

$$
C_\mu(a,b)=
\begin{cases}
b+s_+(a-b),&a\ge b,\\
a+(1-s_-)(b-a),&a<b.
\end{cases}
$$

The second line equals $b+s_-(a-b)$. Every admissible fraction pair defines such a capacity and conversely. The additive case is $s_+=s_-$. Saying that the forecasts have different weights depending on which is larger describes exactly this old model. A zero difference leaves the prediction unchanged.

[Beliakov (2009)](https://doi.org/10.1016/j.fss.2008.07.004) already studies fitting aggregation functions with absolute deviations by linear programming. [Rfmtool](https://cran.r-project.org/web/packages/Rfmtool/refman/Rfmtool.html) documents LP-based fitting of capacities. Absolute errors of affine functions of the two fractions have a textbook linear epigraph. Summing just the high errors in the objective and putting a cap on the sum of all errors adds one linear constraint after introducing the epigraphs. Once opposite signs are split, the resource allocation is separable, related to [continuous allocation methods](https://www.sciencedirect.com/science/article/abs/pii/S0377221706012215). Neither this formulation nor a choice of interpolation grid is sufficient evidence of novelty.

For each endpoint the paired loss against the baseline satisfies
$$
L(s,t)-L(0,0)=[L(s,0)-L(0,0)]+[L(0,t)-L(0,0)].
$$
Each row contributes to at most one bracket. Eighteen extra pairs of sums give the complete 100-point grid for both endpoints with a ten-knot axis including zero. Direct grid fitting therefore gets the same information budget. If any software instead recomputes all 100 points as an independent audit, that work belongs to verification. A budget of binary64 values describes transmission only. Computing them still requires labels and paired forecasts somewhere.

## What the closest applied papers establish

| Work | Overlap | What a matched comparison would have to establish |
|---|---|---|
| [Kang, TailMender](https://www.sciencedirect.com/science/article/pii/S1568494626021812) | Fixed teacher, residual correction and a calibration screen with a tolerance on the bulk. The accessible paper description explicitly addresses the trade-off. | Average performance on ordinary examples differs from a zero-increase constraint on the complete original distribution. Compare the author's implementation on the same inputs and splits before claiming superiority. |
| [Kang, TC-DRO](https://openreview.net/forum?id=SFa3GaxCb3) | Region-specific ambiguity sets, with greater protection where target density is low. Theorem 7 bounds regional risk in terms of empirical risk and complexity. | It does not compare a new rule's paired high MAE and overall MAE against a particular strong tree in each environment. Its reported tail statistics use squared error. |
| [DIR](https://proceedings.mlr.press/v139/yang21m.html) and [Balanced MSE](https://arxiv.org/abs/2203.16427) | Distribution smoothing and a loss for balanced visual regression address rare outcomes in training. | A training change can create a new predictor. These papers do not make a fixed postprocessing family competitive with an ordinary tree by construction. |
| [Learn then Test](https://arxiv.org/abs/2110.01052) and [Pareto Testing](https://arxiv.org/abs/2210.07913) | Selecting among settings while controlling multiple risks is established. | Testing a fixed collection on independent calibration data is different from estimating whether any feasible signal exists. Here all studied catalogues are reused. No new population guarantee follows. |

### Direct check of the TC-DRO paper

I inspected the 27-page [paper linked by this public record](https://lacuna.tiptreesystems.com/work/taming-the-tails-why-distributionally-robust-optimization), including the equations and tables. Its title and author match the [author listing](https://nathanielkang.github.io/publications.html) and the [conference entry](https://neurips.cc/virtual/2026/poster/152555). This resolves the earlier reliance on a secondary description for the technical comparison. The file was a mirror copy. I could not verify byte identity with OpenReview. Its SHA-256 is `1a299cbe34e058b7a0dc5d2fa27e7d528bad57371ee4830f0f9ddf19817f4573`.

* Algorithm 1 partitions targets into quantile bins and estimates density. The empirical radius varies with density. Sections 4–5 and Appendix A distinguish the coverage radius from the one chosen in experiments. Equation (12) controls the conditional generalization gap. Comparing two fitted rules under a zero-deterioration budget requires a different argument.
* Sections 6.1–6.2 use seven tabular tasks, stratified 70/15/15 partitions, an MLP and five seeds. Tables 1 and 2 give overall MAE and tail MSE. For TC-DRO-Wass versus ERM the reported mean overall MAE moves from 0.449 to 0.442, and average tail MSE on the rarest 5% moves from 2.266 to 1.819. Yet overall MAE increases on Abalone (0.582 to 0.584) and Accel (0.611 to 0.613). These are rounded reported values, with no claim about statistical significance.
* Appendix F's tail coverage is based on the error falling within a training-scale tolerance. Appendix I and Table 6 compare matched static reweighting. None of these tables answers our joint high-MAE question. No original-paper baseline was retrained in this diagnostic.

## Can a measurement theorem survive?

| Closest work | What transfers | What still needs a proof |
|---|---|---|
| [Finocchiaro, Frongillo and Waggoner, Definition 10 and Corollary 12](https://arxiv.org/pdf/2102.08218) and [Frongillo and Kash](https://arxiv.org/abs/1506.07212) | Fixing a vector of expectations leaves an affine slice of distributions. At a central distribution, a decision must work on the whole compatible slice. The same geometry applies after following an adaptive exact transcript. | The narrow question is the price of requiring positive or specified high improvement when every compatible witness individually has a strong safe action. A null-space dimension count alone adds little. |
| [Krieg, Novak and Ullrich](https://arxiv.org/abs/2406.07108) and [Feldman](https://proceedings.mlr.press/v65/feldman17c) | Adaptive linear information, its limitations and statistical queries with tolerance are established. | Approximation of a linear operator differs from choosing any admissible action. Exact population answers, noisy empirical queries, arbitrary messages and randomized strategies need distinct statements. |
| [Ben-Michael et al., Section 3 and Theorem 1](https://arxiv.org/pdf/2109.11679) | A baseline can be retained when the worst case over compatible models rules out an improvement. | The missing quantity here is the pairing between the correction score and rare outcomes. A generic safety principle is already available. |
| [Kiyani et al., Theorems 3.1 and 4.1](https://arxiv.org/pdf/2510.23471) | A robust downstream decision can be derived by duality under partial calibration constraints. | Need a specific sharp bound on the measurements or bits needed for joint improvement. Simply solving a minimax problem given moments would overlap. |

### A real restriction and its limits

The [CardioAge challenge](https://cardioage-icbhi2026.dei.uc.pt/) keeps test subjects hidden while using age MAE for evaluation. [OpenSAFELY](https://docs.opensafely.org/outputs/requesting-file-release/) describes checks on aggregate releases from protected workspaces. These provide concrete reasons an outside analyst might lack score–outcome pairs. Neither promises an arbitrary exact expectation oracle or permits adaptive probing of test data. [Blum and Hardt](https://proceedings.mlr.press/v37/blum15.html) explain the evaluation risks of feedback on reused data.

A plausible use is an approved **development** evaluation at a partner site. The site holds the pairs and releases limited aggregate information, with a separate future test. First ask why the site cannot simply run the complete calibration routine internally. If it can return the best coefficients under the same governance, measuring the number of aggregate losses is a poor proxy for value. If only an aggregate release is possible, finite communication is a more meaningful stress test. No partner arrangement or regulatory authorization is assumed here.

**Decision before scoring.** Retain the empirical test for usefulness. Drop novelty claims for the aggregator, the LP and the elementary dimension argument. Retain only a possible quantitative result for the constrained decision problem, contingent on proof checks and an honest account of the information model. This targeted review leaves priority open.
