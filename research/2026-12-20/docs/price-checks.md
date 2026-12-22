# Attempts to break the two price results

[Derivation of the coordinates](price-coordinates.md) · [Optimizing price weights](price-design.md) · [Plan](protocol-226.md) · [Code](../experiments/price_design.py) · [Independent checks](../experiments/design_checks.py) · [Tests](../tests/test_price_design.py)

### Do all the class-specific probabilities agree?

The [1,024 simulations](../results/price_checks/coordinates.csv) had two to five classes, up to eleven discrete prices and up to fourteen cutoffs. Four sets of 256 cases used positive likelihood ratios, tied ratios, overlapping supports with zeros and disjoint supports. Three policies were mixed, including a deterministic policy without any ordering restriction. For each the check compares the error probability in each direction on **every** pair of a physical cutoff and a truth class.

A separate linear program treats the original probabilities over physical actions at each price as free variables. It holds fixed the class-weighted fraction of reports below each corresponding cutoff. It minimizes the sum of the off-diagonal directional errors, dropping the common constant. This gives the proposed procedure every opportunity to lose to some other allocation. We also compare the decoded mixture to averaging the decoded forecasts' error probabilities.

| Diagnostic | Maximum adverse difference |
|---|---:|
| Probability in the matching class | $8.89\times10^{-16}$ |
| Error probability in another class after ordering | $2.23\times10^{-16}$ |
| Convexity of directional cost | $4.45\times10^{-16}$ |
| Difference from independent linear program | $6.04\times10^{-14}$ |
| Action-order violation after separate cutoff fitting | 0 |
| Absolute error beyond the decomposed upper bound | $1.39\times10^{-16}$ |

An exact failure with reversed likelihood ratios uses two users. Give the low class weights $(1/3,2/3)$ and the high class $(2/3,1/3)$. Issue one then zero. Preserving all low-class errors at a cutoff inside that class forces probability 2/3 of a low report. An ordered replacement needs the entire first user and half the second. It assigns high-class probability 5/6 to a low report. Originally the probability was 1/3. Even splitting ties cannot avoid this increase.

### Does the price distribution really protect the worst price?

The [256 menus](../results/price_checks/menus.csv) include 18 equally spaced sets of 2 through 19 prices and 238 irregular menus. The independent optimization enumerates ordered binary-action policies, two-point physical label laws with prior at every price and at the boundaries, plus the limiting same-class label laws. It forms the raw expected absolute losses and subtracts the best possible action cost at each price. Each of the resulting 103,038 rows, including duplicates, supplies one condition using the largest squared regret. No hinge constraints from the proposed solver are used to build that comparison.

* The largest discrepancy between optimal constants was below $4.18\times10^{-13}$. The feasible primal masses and lower bounds from dual weights differed by less than $4.79\times10^{-13}$. The equal-spacing formula agreed to within $3.8\times10^{-13}$. Separate exact rational inequalities were checked for 1 through 14 intervals.
* There were 32,768 additional physical trials. Each used four possible signals, nine labels per signal, a random physical cutoff and random ordered continuous actions. Direct evaluation used every possible label as a candidate weighted median. None violated the bound.
* The optimized constant improved on equal weighting for 255/256 menus. The median ratio of uniform to optimized constants was 2.70. For 18 equally spaced users, equal training weights cost 18 and the optimum costs 3.77163. On a single pair of endpoint users the two methods coincide. This concerns a distribution-free **bound**. A model trained using those weights may have greater approximation error.

### A change in normalization breaks the result

On $[1/2,1]$ put equal probability on physical labels zero and one. Issue zero up to and including $1/2+h$ and one thereafter, where $0<h<1/2$. Regret on $(1/2,1/2+h]$ equals $t-1/2$. Its maximum is h. Under the optimal P226 measure the average is $.4h^2$. The inequality with factor 2.5 is tight.

Replacing the joint class errors by conditional MAEs doubles every regret, so the squared maximum becomes $4h^2$ while 2.5 times the new average is only $2h^2$. [P227](protocol-227.md) tackles this different and more useful version of the question.

~~~sh
python -m unittest discover -s tests -p test_price_design.py
python -m experiments.design_checks
~~~
