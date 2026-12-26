# A uniform finite-sample bound for hidden links

[Fixed example](wave-match.md) · [Earlier expected-risk proof](wave-mean.md) · [Scope](wave-order-plan.md) · [Rational calculations](../experiments/wave_uniform.py) · [Tests](../tests/test_wave_uniform.py)

**Theorem.** In the specified training and deployment model, take any two high-label counts $m_1,m_2\ge16$. Keep the two unknown matchings independent and uniform within their respective labels. The centered paired estimator meets both expected MAE requirements for either sign. Every learner with both lists, all their labels and the same deployment input, but without the high links, violates at least one expected requirement for at least one sign.

Here the expected requirements are a 5% reduction of high MAE and overall MAE no greater than the amplitude median's. The test law, prior log-odds tilt 0.20 for the paired readout, and noise size $b=1/4$ are unchanged. The statement extends the previous calculation at 16 plus 16 events and its asymptotic counterpart. It does not say that increasing the number of distinct labels or providing deployment calibration data would leave the problem hard.

## From information to the two MAEs

The paired sign error is the average of $\Phi(-b\sqrt{2K})$ over $K\sim{\rm Binomial}(m_1+m_2,1/2)$. It is nonincreasing in total count by coupling with extra trials. At 32 events [both risks pass](../results/wave/mean_check.csv). At zero sign error both also pass. Each risk is affine in the sign error, proving the paired assertion. The reduction on high events actually gets smaller as the sign error goes to zero, from about 7.35% to 7.14%, because making the wrong correction can increase the number of high forecasts.

For the other learner let $D$ be its training observations, with sign $\theta\in\{-1,1\}$ initially equiprobable and $W=E[\theta\mid D]$. Use natural logarithms and write

$$
\psi(x)=\tfrac12[(1+x)\log(1+x)+(1-x)\log(1-x)],
\qquad g(x)=3x^2/(4-x^2).
$$

Then $I(\theta;D)=E\psi(W)$. We will show $I(\theta;D)<0.1248$ and $g\le1.56\psi$. The [checked posterior risk inequality](wave-mean.md) implies that the expected excess of $R+\lambda(T-0.95T_0)$ over $R_0$ for any learner, averaged over the two signs, is at least

$$
10^{-6}(59.8-305E g(W))>0.42016\times10^{-6}.
$$

Here $R,T$ denote overall and high MAE, $R_0,T_0$ the reference risks, and $\lambda=0.01(e^{0.20}-1)$. Any learner meeting both requirements at both signs would have nonpositive excess. The lower bound concerns a weighted sum and can be very small.

For the scalar inequality put $y=x^2$. The positive series $\psi(x)=\sum_{i\ge1}y^i/(2i(2i-1))$ gives

$$
(4-y)\psi(\sqrt y)/y\ge
2-y/6+y^2/20+4y^3/105+67y^4/2520 .
$$

All later coefficients are positive. Extend at zero by continuity. The polynomial is convex on $[0,1]$ and its tangent at $7/10$ exceeds $1.926$ over this interval. This is greater than $3/1.56$.

Let $P_\theta$ be the law of the high training observations and $\bar P=(P_++P_-)/2$. Let $Q$ make the four lists independent with their original individual marginals. Those marginals are independent of the sign. Low groups have the same law for both signs and are independent of the high lists. The key subtraction is

$$
I(\theta;D)=\tfrac12\sum_\theta D_{\rm KL}(P_\theta\Vert Q)-D_{\rm KL}(\bar P\Vert Q).
$$

We bound the first term above by 0.1348 and the second below by 0.0100. Some observable dependence survives averaging the sign. Counting all dependence as sign information would give an insufficient bound.

## 1. Fixed-sign dependence between two lists

At fixed sign the divergence to $Q$ adds the mutual information between left and right lists within each label block. In a block of size $m$, each residual $u=a-A$ is a binary-input Gaussian measurement of $V=\theta Z_{\rm other}$. Conditioning on $|u|$ gives a binary symmetric channel of reliability $s=|\tanh(bu)|$. The absolute value is independent of the latent inputs and all other observations.

For any chain $B'\to V\to Y$ using this binary symmetric channel, $I(B';Y)\le s^2 I(B';V)$. Indeed $s^2\psi(x)-\psi(sx)$ is convex by its power series. Apply Jensen to the conditional input mean given $B'$, since information is the expected $\psi$ of the conditional mean minus $\psi$ of the unconditional mean. An erasure channel revealing the input with probability $e\ge E s^2$ can therefore only increase the mutual information between lists. Replace one observation by conditioning on the other measurements and contexts on its own side, taking the opposite list as $B'$. The independent channel noise gives the required conditional Markov chain. Repeat on both sides. See the [earlier channel precedents](wave-mean.md).

We can take $e=0.0591$. The fair-bit posterior identity gives $E s^2=E\tanh(b^2+b\epsilon)$ for a standard normal $\epsilon$. For $x\ge0$,

$$
\tanh x\le x-x^3/3+2x^5/15.
$$

First use $\tanh x\le x$ in the derivative to obtain $\tanh x\ge x-x^3/3$. The derivative of the upper polynomial minus $\tanh x$ is $\tanh^2 x-x^2+2x^4/3$. For $x^2\le3/2$ squaring the lower bound proves nonnegativity, and for larger $x$ it is immediate. Both functions are odd and the positive side of $N(z,z)$ has greater density at equal distance from zero for $z=1/16$. The odd normal moments give

$$
E s^2\le z-(z^3+3z^2)/3+2(z^5+10z^4+15z^3)/15<e.
$$

Write $X,Y$ for the context lists and $A',B'$ for the observations after erasure including their masks. At fixed known sign we can undo the sign on revealed bits. The context lists are independent fair bits. Each revealed entry gives a bit drawn from the opposite list without replacement. The chain rule gives

$$
I(X,A';Y,B')=2\Delta_m+I(A';B'\mid X,Y),
\qquad\Delta_m=H_m-EH_{\mathrm{Bin}(m,1-e)},
$$

where $H_j$ is the entropy of a fair binomial count of size $j$. Indeed $I(A';Y\mid X)$ depends only on the count of pluses in $Y$, since the hidden matching is uniform. Given the observed entries and mask the remaining count has the fair binomial law on the unobserved entries. The same reasoning applies on the other side.

### Bound on the entropy increment

Put $a_j=j(H_j-H_{j-1})$ for $j\ge1$ and $a_0=0$. If $S_j$ sums $j$ fair signs, then $a_j=jE\psi(S_j/j)$. This follows by conditioning one bit on the total count. Differentiating the finite binomial polynomial for $EH_{\mathrm{Bin}(m,1-u)}$ gives

$$
\Delta_m=\int_0^e\frac{E a_{\mathrm{Bin}(m,1-u)}}{1-u}\,du.
$$

A nonincreasing envelope on $a_j$ is 0.694 through $j=10$, 0.527 for $11,12$, 0.522 for $13,14$, and 0.519 thereafter. For $1\le j\le19$ the [rational checks](../experiments/wave_uniform.py) upper-bound logarithms by the positive series for $2\operatorname{atanh}((x-1)/(x+1))$, scaling operands to $[1,2]$ and bounding the remainder geometrically. For $j\ge20$, bound the terms of $\psi$ from degree six onward by their coefficient sum times $|x|^6$. The fourth and sixth moments are at most $3j^2$ and $15j^3$, giving

$$
a_j\le\tfrac12+1/(4j)+15(\log 2-7/12)/j^2<0.519.
$$

For $m\ge16$ and $u\le e$, the thinned count stochastically dominates $\mathrm{Bin}(16,1-e)$. The average of the envelope under the latter law is below 0.5198271. Multiplying by $-\log(1-e)$ gives $\Delta_m<0.0317$.

## 2. Dependence left by the unknown matching

Condition on both context lists. Suppose $X$ has $x$ pluses and $Y$ has $y$ pluses. Before masking, the opposite contexts assigned to the left are a uniform $y$-subset $U$ of the $m$ positions. Those assigned to the right are a uniform $x$-subset $V$. Their dependence is through $T$, the number of true plus-plus pairs. Conditional on $T$, the assignments are independent. In fact every combination of assignments with that count is consistent with exactly the product of the four cell factorials in the matching table. These cell sizes are determined by $T$ and the margins.

**Observation on a slice.** Consider real functions on a uniform $y$-subset with the expectation inner product. For a fixed mask $R$ revealing some positions, let $P_R$ be the orthogonal projection onto the functions of $U\cap R$ given by conditional expectation. Let $K=E_R P_R$, each position independently revealed with probability $e$.

Write $V_j$ for the span of indicators $1_{\{J\subseteq U\}}$ for $|J|\le j$. For $1\le j\le\min(y,m-y)$ the operator $K$ acts by a nonnegative scalar $\lambda_j$ on $V_j\ominus V_{j-1}$ and

$$
\lambda_j\le\frac{\binom mj e^j}{\binom mj-\binom m{j-1}}
=\frac{m-j+1}{m-2j+1}e^j.
$$

Here are details of the dimension and projection argument. Related harmonic decompositions are classical, see [Filmus and Mossel on the Boolean slice](https://arxiv.org/abs/1507.02713).

1. The indicators at size exactly $j$ span $V_j$ by summing over supersets. They are independent. Given a zero linear combination, compare two $y$-subsets differing by exchange of a fixed pair of positions. By induction at degree $j-1$ on the other $m-2$ positions, coefficients of any neighboring $j$-sets are equal. The base is the constant. Connectivity under exchanges makes all coefficients equal and hence zero. Thus $\dim V_j=\binom mj$.
2. Each $P_R$ preserves degree at most $j$. For a size-$j$ indicator, multiply the observed membership indicators by the probability that the missing positions are all selected. If $h$ positions are missing this is the falling-factorial ratio $(y-|U\cap R|)_h/(m-|R|)_h$. The result is a polynomial of degree at most $j$ in the revealed indicators. Self-adjointness preserves the orthogonal layers too.
3. The averaged operator commutes with permutations. Its action on a size-$j$ indicator is a function of $|J\cap U|$. Expand in the basis of binomial coefficients of that count, through degree $j$. Modulo $V_{j-1}$ only the original indicator times a coefficient independent of $J$ remains. This proves the scalar assertion.
4. On the new layer the rank of $P_R$ is at most $\binom{|R|}j$, by the degree bound on observed variables after quotienting out lower degrees. Its trace on that layer equals its rank. Average and divide by the layer dimension to obtain the bound.

**Connecting the slices.** The hypergeometric count $T$ has $d+1$ possible values, $d=\min(x,m-x,y,m-y)$. Let $p_0,\ldots,p_d$ be orthonormal polynomials in $T$ in order of degree with $p_0=1$. The degree-$j$ polynomial lies in the degree-$j$ layer of each slice. Indeed $T$ is linear in each slice's indicators. Given $T$, the conditional mean of any lower-degree monomial is a product of two hypergeometric factorial ratios and hence a polynomial of lower degree in $T$.

Conditional independence given $T$ now gives this likelihood ratio to the product of the erased marginals at fixed contexts,

$$
\frac{P(A',B'\mid X,Y)}{P(A'\mid X,Y)P(B'\mid X,Y)}
=\sum_{j=0}^d E[p_j(T)\mid A',X,Y]\,E[p_j(T)\mid B',X,Y].
$$

This follows by expanding the two posterior density ratios on $T$ in the orthonormal basis and taking their inner product. The conditional means on either side are orthogonal across $j$, with squared norms $\lambda_{j,L}$ or $\lambda_{j,R}$ by the projection calculation. Thus KL is bounded by the Pearson divergence

$$
\chi^2=\sum_{j=1}^d\lambda_{j,L}\lambda_{j,R}
\le (16e/15)^2+(15e^2/13)^2+\sum_{j\ge3}(j+1)^2 e^{2j}<0.004.
$$

Use $m\ge16$ in degrees one and two and $m\ge2j$ for the rest. The squared-coefficient generating function is $(1+z)/(1-z)^3$ for $z=e^2$. Degenerate slices have $d=0$. This uniform bound survives averaging over contexts. For both blocks together the fixed-sign divergence is less than $2(2\cdot0.0317+0.004)=0.1348$.

## 3. Sign-independent dependence to subtract

Return to the original Gaussian observations. Collect the four context sums divided by the square root of their respective block sizes into $v$. Pair each with the sum of residuals $a-A$ on the opposite side divided by $\sqrt{m(1+b^2)}$, giving a vector $z$. Permuting a list leaves its sum unchanged. At fixed sign

$$
z=\theta\sqrt\mu\,v+\sqrt{1-\mu}\,G,\qquad \mu=b^2/(1+b^2)=1/17,
$$

with $G$ an independent standard Gaussian vector. Under $Q$, $z$ is independent of $v$ and has independent coordinates with moment generating functions bounded by those of standard normals. This follows from $\cosh(t)\le e^{t^2/2}$ for each fair bit and independence within each marginal list.

Put $S=\|v\|^2$ and $H=(S-1)_+$. Conditional on $v$ for $S>1$, the squared projection $(v^\top z)^2/S$ has expectation $1+\mu H$ under $\bar P$. Under $Q$ the exponential moment of that square at $t\in[0,1/2)$ is at most $(1-2t)^{-1/2}$ by writing the exponential of a square as the Gaussian average of exponentials of a linear form. Apply the KL variational lower bound conditionally, with $t=\mu H/[2(1+\mu H)]$ and use zero for $S\le1$. This bound follows by comparing to the probability measure tilted by the exponential. Since $v$ has identical marginals in both laws, data processing and the chain rule yield

$$
D_{\rm KL}(\bar P\Vert Q)
\ge\tfrac12 E[\mu H-\log(1+\mu H)]
\ge\frac{\mu^2}{4}\frac{(EH^2)^2}{EH^2+(2\mu/3)EH^3}.
$$

The second inequality uses $x-\log(1+x)=x^2\int_0^1 u/(1+ux)\,du$, Jensen with density $2u$ on $[0,1]$, then Cauchy-Schwarz.

For a normalized sum of $m$ fair signs the fourth and sixth moments are $3-2/m$ and $15-30/m+16/m^2$. Write $u=\sum_{i=1}^4 1/n_i$ and $v_2=\sum_{i=1}^4 1/n_i^2$ for $n=(m_1,m_1,m_2,m_2)$. Independence of the four context sums gives

$$
E(S-1)^2=17-2u,\qquad E(S-1)^3=131-42u+16v_2.
$$

The negative part of $S-1$ is at most one. As all $n_i\ge16$, $EH^2\ge15.5$ and $EH^3\le132$. Substituting gives a lower bound above 0.01005. This proves $I(\theta;D)<0.1348-0.0100=0.1248$ and hence $E g(W)<0.194688$, as required.

## Checks and scope

~~~sh
python -B -W error -m experiments.wave_uniform
python -B -W error -m unittest discover -s tests -p 'test_wave_uniform.py'
python -B -W error -m experiments.wave_mean --verify
~~~

The [tests](../tests/test_wave_uniform.py) enumerate each reveal mask and every hidden matching on small slices. They verify the scalar action on harmonic contrasts through seven positions and the complete two-sided Pearson identity through four positions. They also check the entropy increments against direct binomial entropy and the contraction estimate against a Gaussian integral. The [constant check](../experiments/wave_uniform.py) uses rational inequalities, with rounded decimal output for display only. The risk conversion uses the independent integer enclosures from [the earlier proof](wave-mean.md).

This result closes the sample-size gap under a specific two-label construction. The hidden-observation law, fresh independent errors, fixed number of repeated-label groups, one-station test law and no deployment calibration sample matter. Information-theoretic channel comparisons and slice decompositions have prior art. The narrow claim to scrutinize is the uniform expected-MAE separation for this permutation experiment. It does not imply a lower bound for the actual constrained shuffling used in the [waveform study](wave-controls.md).
