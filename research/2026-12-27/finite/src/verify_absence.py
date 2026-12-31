"""Finite checks for the total-absence theorem. No task data are used."""
from fractions import Fraction as Q
from itertools import permutations, product
from math import comb, prod, sqrt


def partial(m):
    return [frozenset((i, j) for i, j in enumerate(row) if j >= 0)
            for row in product(range(-1, m), repeat=m)
            if len({j for j in row if j >= 0}) == m-row.count(-1)]


def comparisons(m):
    """All partial triples with a fixed diagonal candidate set by symmetry."""
    k = (m+1)//2
    anchors = frozenset((i, i) for i in range(k))
    items = partial(m)
    fixed = {p: anchors | {(i, j) for i, j in p if min(i, j) >= k} for p in items}
    # Rounded examples. Test every subset of alternative rows as well.
    unit = 10**6
    rules = [(unit, 0, 0, ()), (unit, 174378, 0, ()),
             (unit, 131712, 131712, range(m))]
    for mask in product((0, 1), repeat=m):
        rows = {i for i in range(m) if mask[i]}
        rules.append((unit*(m+len(rows)), 174378*m, 174378*m, rows))
    n = 0
    for a, b in product(items, repeat=2):
        for one, first, alt, rows in rules:
            def weights(x, y):
                return {e: one if e in x & y else first if e in x
                        else alt if e[0] in rows else 0 for e in x | y}
            w, ref = weights(a, b), weights(fixed[a], fixed[b])
            q = sum(v*v for v in w.values())
            qstar = sum(v*v for v in ref.values())
            both = len(anchors-a-b)
            assert q-qstar <= both*one**2
            assert qstar >= k*one**2
            for side in [0, 1]:
                mass = [sum(w[e] for e in w if e[side] == i) for i in range(m)]
                assert max(mass) <= one
                assert sum(h*h for h in mass) <= one**2*len(a & b)+m*(35*one//100)**2
            for truth in items:
                missed = len(anchors-(a & b & truth))
                total = sum(len(anchors-z) for z in [a, b, truth])
                h = sum(w.get(e, 0) for e in truth)
                hstar = sum(ref.get(e, 0) for e in fixed[truth])
                assert hstar-h <= missed*one and missed+both <= total
                norm = q if 4*len(a & b) >= m else qstar
                assert hstar/sqrt(qstar*m)-h/sqrt(norm*m) <= sqrt(2)*total/m+1e-12
                n += 1
    return n


def uniform(m):
    """Compare the polynomial density with permutation averaging by totals."""
    eta = Q(1, 4)

    def coeff(j, k):
        return sum((-1)**i*comb(m-k, i)*comb(k, j-i) for i in range(j+1))

    distance = Q(0)
    for k, l in product(range(m+1), repeat=2):
        x, y = [(1,)*h+(-1,)*(m-h) for h in (k, l)]
        values = []
        for sign in (-1, 1):
            s = sign*eta
            terms = [prod(1+s*x[i]*y[p[i]] for i in range(m))
                     for p in permutations(range(m))]
            expanded = sum(s**j*coeff(j, k)*coeff(j, l)/comb(m, j) for j in range(m+1))
            assert sum(terms)/len(terms) == expanded
            values.append(expanded)
        distance += abs(values[1]-values[0])*comb(m, k)*comb(m, l)/4**m
    assert distance**2*(1-eta**4) <= 4*eta**2
    return Q(1, 2)-distance/4


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    cases = sum(comparisons(m) for m in [2, 3])
    assert cases == 434745
    print("Partial triples and rules checked:", cases)
    for m in range(2, 6):
        print("Rows", m, "uniform error at eta=1/4:", uniform(m))
