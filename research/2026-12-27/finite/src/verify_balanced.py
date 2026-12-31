"""Small exact checks for the balanced accuracy comparison.

All prevalence calculations use the true population in the model.
The decision rules themselves never receive that population parameter.
"""
from fractions import Fraction as Q
from itertools import product
from math import prod

from verify_few import risk
from verify_sharp import parameters


def intervals():
    binary = parameters(1, False)
    direct = parameters(2, False)
    plain = Q(".52")**2/Q(".6")
    info = [(plain, plain), binary[-2:], direct[-2:]]
    for delta, printed in [(Q(".5"), [2510, 2478, 2460]), (Q(".1"), [3436, 3413, 3401])]:
        T = 4*delta*(1-delta)
        errors = []
        for (lo, hi), target in zip(info, printed):
            a, b = risk(T*hi)[0], risk(T*lo)[1]
            assert int(a*10000+Q(1, 2)) == int(b*10000+Q(1, 2)) == target
            errors.append(float((a+b)*50))
        print("Minimum class share", delta, "limiting errors in percent", errors)
    for i, basis in enumerate([292, 167]):
        lo = 1-info[i][1]/info[i+1][0]
        hi = 1-info[i][0]/info[i+1][1]
        assert int(lo*10000+Q(1, 2)) == int(hi*10000+Q(1, 2)) == basis
        print("Limiting relative row saving", float((lo+hi)/2))
    for case, basis in [(binary, 3572), (direct, 3878)]:
        v, w, x0, x1 = case[:4]
        def missed(x):
            return (1-2*x+(v+w)*x-v*w)/2
        assert int(missed(x1)*10000+Q(1, 2)) == int(missed(x0)*10000+Q(1, 2)) == basis
        print("True partners missed by both draws", float(missed(x0)))


def identities():
    """One-edge, two-edge and partial-routing identities without square roots."""
    signs = (-1, 1)
    edge = block = counts = 0
    for b, eta, theta in product([Q(0), Q(1, 2), Q(4, 5), Q(-2, 3)],
                                 [Q(1, 10), Q(1, 4)], signs):
        t = 1-b*b
        for a in [Q(0), Q(1, 3), Q(-1, 4)]:
            mass = {(x, y): (1+a*x+b*y+(a*b+theta*eta*t)*x*y)/4
                    for x, y in product(signs, repeat=2)}
            assert min(mass.values()) >= 0 and sum(mass.values()) == 1
            plus = mass[1, 1]/(1+b)+mass[-1, -1]/(1-b)
            minus = mass[-1, 1]/(1+b)+mass[1, -1]/(1-b)
            assert plus-minus == theta*eta
            for x in signs:
                mean = 2*(mass[x, 1]-mass[x, -1])/(1+a*x)
                assert mean == b+theta*eta*t*(x-a)/(1-a*a)
            edge += 1
        for x, y, u, v in product(signs, repeat=4):
            q, r = Q(1, 4), Q(2, 5)
            left, right = u-b, v-b
            d0 = (1+theta*eta*x*left)*(1+theta*eta*y*right)
            d1 = (1+theta*eta*x*right)*(1+theta*eta*y*left)
            term = q*(x*left+y*right)+r*(x*right+y*left)
            assert (1-q-r+q*d0+r*d1 ==
                    1+theta*eta*term+eta**2*(q+r)*x*y*left*right)
            block += 1
        # A third moment that does not generally vanish on the label side.
        assert sum((1+b*j)*(j-b)**3/2 for j in signs) == -2*b*t
        counts += 1
    print("Balanced accuracy reductions, pair likelihoods, skew checks:", edge, block, counts)


def cycles():
    m = 3
    b, eta = Q(4, 5), Q(1, 10)
    lam2 = eta**2*(1-b*b)
    matchings = [row for row in product(range(-1, m), repeat=m)
                 if len({x for x in row if x != -1}) == m-row.count(-1)]
    probs, likelihoods = [], []
    for state in product((-1, 1), repeat=2*m):
        x, y = state[:m], state[m:]
        probs.append(prod(1+b*j for j in y)/4**m)
        likelihoods.append([prod(1+eta*x[i]*(y[j]-b) for i, j in enumerate(row) if j >= 0)
                            for row in matchings])
    assert sum(probs) == 1
    for i, a in enumerate(matchings):
        assert sum(p*r[i] for p, r in zip(probs, likelihoods)) == 1
        for j, other in enumerate(matchings):
            # Each cycle in the partial map other^{-1} a contributes one factor.
            back = {v: k for k, v in enumerate(other) if v >= 0}
            target = Q(1)
            for start in range(m):
                k = start
                for length in range(1, m+1):
                    k = back.get(a[k], -1)
                    if k < start:
                        break
                    if k == start:
                        target *= 1+lam2**length
                        break
            actual = sum(p*r[i]*r[j] for p, r in zip(probs, likelihoods))
            assert actual == target
    print("Biased-label cycle identities:", len(matchings)**2)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    identities()
    cycles()
    intervals()
