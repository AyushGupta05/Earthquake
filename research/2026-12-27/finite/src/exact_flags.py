"""Exact six-row decision problem with known or hidden link types.

The first three diagonal pairs are certain. Each remaining diagonal is
included independently with probability 1/2. There are no other links.
The single-link correlation is +/-1/4. With hidden types we may relabel
these positions by any permutations on each side. No sampling of designs.
"""
from fractions import Fraction
from itertools import combinations, permutations, product
from math import comb, factorial

import numpy as np


def enumerate_risks():
    """Minimize unflagged Bayes error over every matching at each quota."""
    m = 6
    values = np.array(list(product((-1, 1), repeat=m)), dtype=np.int64)
    left, right = np.repeat(values, len(values), axis=0), np.tile(values, (len(values), 1))
    diag = left*right
    signal = diag*np.array([2, 2, 2, 1, 1, 1])
    pos = np.prod(8+signal, axis=1)
    neg = np.prod(8-signal, axis=1)
    mass = 2**(2*m)*8**m
    assert int(pos.sum()) == int(neg.sum()) == mass
    assert np.array_equal(np.sign(pos-neg), np.sign(signal.sum(axis=1)))
    assert np.all(pos != neg)
    best = Fraction(int(np.minimum(pos, neg).sum()), 2*mass)
    clean = Fraction(int(pos[diag[:, :3].sum(axis=1) < 0].sum()), mass)
    # The 36 first-order cross coefficients expose all permitted relabelings.
    cross = (left*np.sign(pos-neg)[:, None]).T @ right
    assert np.array_equal(cross, np.diag(np.diag(cross)))
    influence = tuple(Fraction(int(v), len(left)) for v in np.diag(cross))
    assert influence[0] > influence[-1] > 0
    assert influence == (influence[0],)*3+(influence[-1],)*3

    # Per orbit, sum the signed mass once. Equal priors imply Bayes error
    # (2*mass - sum(abs(positive - negative)))/(4*mass). Each array set
    # is encoded by its two total plus counts and the 2x2 prefix table.
    x, y = (left > 0).astype(np.int64), (right > 0).astype(np.int64)
    base = (x.sum(axis=1)*7+y.sum(axis=1))*7**3
    diff = pos-neg
    risks, choices = [], []
    for n in range(m+1):
        largest = total = 0
        hist = np.zeros(7**5, dtype=np.int64)
        for u in combinations(range(m), n):
            px = x[:, u]
            fixed = base+49*px.sum(axis=1)
            for v in permutations(range(m), n):
                py = y[:, v]
                code = fixed+7*py.sum(axis=1)+(px*py).sum(axis=1)
                hist.fill(0)
                np.add.at(hist, code, diff)
                largest = max(largest, int(np.abs(hist).sum()))
                total += 1
        assert total == comb(m, n)**2*factorial(n)
        choices.append(total)
        risks.append(Fraction(2*mass-largest, 4*mass))
    assert best < min(risks) <= clean
    return best, clean, tuple(risks), tuple(choices), influence


def risk_polynomial(*, optimal=False):
    """Unknown base permutation and types. Return coefficients in x=2^(-t).

    The union of the draws is a matching for these laws. By default give
    unanimous edges weight two, other seen edges one and unseen edges zero.
    With optimal=True compute the Bayes decision on the entire flagged file.
    """
    z = np.array(list(product((-1, 1), repeat=6)), dtype=np.int64)
    pos = np.prod(8+z*np.array([2, 2, 2, 1, 1, 1]), axis=1)
    assert pos.sum() == 16**6
    if optimal:
        left = np.repeat(z, len(z), axis=0)
        right = np.tile(z, (len(z), 1))
        data = np.array([2, 2, 2, 1, 1, 1])*left*right
        diff = np.prod(8+data, axis=1)-np.prod(8-data, axis=1)
        mass = 2**12*8**6
    else:
        mass = 16**6
    coef = [0]*4
    for tags in product((0, 1, 2), repeat=3):
        groups = np.array([2, 2, 2, *tags])
        if optimal:
            # An orbit keeps a pair histogram within each seen class,
            # and only the two marginal counts among absent pairs.
            code = np.zeros(len(diff), dtype=np.int64)
            for group in (0, 1, 2):
                x = left[:, groups == group] > 0
                y = right[:, groups == group] > 0
                code = code*49+7*x.sum(axis=1)+y.sum(axis=1)
                if group:
                    code = code*7+(x & y).sum(axis=1)
            _, ids = np.unique(code, return_inverse=True)
            hist = np.zeros(int(ids.max())+1, dtype=np.int64)
            np.add.at(hist, ids, diff)
            twice = 2*mass-int(np.abs(hist).sum())
        else:
            score = z @ groups
            twice = int(2*pos[score < 0].sum()+pos[score == 0].sum())
        mixed = tags.count(1)
        # x^(3-mixed) * (1-2*x)^mixed
        for i in range(mixed+1):
            coef[3-mixed+i] += twice*comb(mixed, i)*(-2)**i
    return tuple(Fraction(n, (4 if optimal else 2)*mass) for n in coef)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    tagged, clean, risks, choices, influence = enumerate_risks()
    print("Known matching law, one shuffled file")
    print("Reference", clean, "flagged and unrestricted", tagged)
    print("Cross coefficients", influence[0], influence[-1])
    print("quota matchings best_unflagged_error")
    for n, risk in enumerate(risks):
        print(n, choices[n], risk, float(risk))
    print("Matchings", sum(choices), "gap", min(risks)-tagged)
    for name, optimal in (("2-to-1 vote", False), ("best flagged", True)):
        coeff = risk_polynomial(optimal=optimal)
        assert coeff[0] == tagged
        print(name, "risk coefficients in powers of 2^(-t)", coeff)
        # Strictly increasing on the real line since the derivative is
        # a positive quadratic with negative discriminant.
        assert coeff[3] > 0 and coeff[2]**2 < 3*coeff[3]*coeff[1]
        for t in range(1, 4):
            v = sum(x*Fraction(1, 2)**(i*t) for i, x in enumerate(coeff))
            print(t, "draws", v, "beats known unflagged", v < min(risks))
