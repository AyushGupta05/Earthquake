"""Exact finite-population tests for the two-draw comparison. No input files."""
from collections import defaultdict
from fractions import Fraction as Q
from itertools import permutations, product
from math import comb, factorial


def types(n, low=1):
    if not n:
        yield ()
    for k in range(low, n+1):
        for rest in types(n-k, k):
            yield (k,)+rest


def relative(parts):
    p = []
    for k in parts:
        i = len(p)
        p.extend(i+(z+1) % k for z in range(k))
    return p


def psi(n, k):
    h = min(k, n-k)
    v = sum((Q(n-h, n-i)**2 for i in range(1, h+1)), Q(0))
    assert v <= Q(h*(n-h+1), n) <= Q(k*(n-k), n)+Q(1, 2)
    return v


def placement():
    cases = seen = 0
    for m in range(2, 8):
        for kind in types(m):
            p = relative(kind)
            scale = Q(kind.count(1)-1, m-1)
            for a in range(1, m):
                d = [(i+1) % 3-1 for i in range(m)]
                pos = Q(sum(d[:a]), a)
                neg = Q(sum(d[a:]), m-a)
                C = Q(sum(d[:a])-sum(d[a:]), m)
                M = Q(sum(d)*(2*a-m), m*m)
                h = defaultdict(int)
                s = defaultdict(int)
                for order in permutations(range(m)):
                    g = sum(x < a <= order[p[i]] for i, x in enumerate(order))
                    score = sum(d[x]*(1 if order[p[i]] < a else -1)
                                for i, x in enumerate(order))
                    h[g] += 1
                    s[g] += score
                    seen += 1
                assert Q(sum(s.values()), m*factorial(m)) == M+scale*(C-M)
                for g in h:
                    assert Q(s[g], m*h[g]) == C-Q(2*g, m)*(pos-neg)
                    bound = 4*psi(m, a)+psi(a, g)+psi(m-a, g)
                    assert bound <= Q(5*a*(m-a), m)+3
                cases += 1
    assert (cases, seen) == (196, 496960)
    print(cases, "cycle and prevalence cases,", seen, "distinct placements within cases")


def expectation():
    # Nonuniform mixture, including agreements below chance.
    laws = [((0, 1, 2, 3), 3), ((1, 2, 3, 0), 1), ((1, 3, 2, 0), 2)]
    rho = Q(0)
    total = Q(0)
    def match(a, b):
        return Q(sum(i == j for i, j in zip(a, b))-1, 3)
    C, M = Q(3, 4), Q(1, 2)
    for (f, u), (a, v), (b, w) in product(laws, repeat=3):
        mass = Q(u*v*w, 6**3)
        r = match(a, b)
        rho += mass*r
        total += mass*(M+match(f, a)*(C-M)-(1-r)*M)
    assert total == rho*C and rho > 0
    # Factorial moments give the fixed-point generating function.
    for m in range(2, 9):
        counts = [sum(j == x for j, x in enumerate(z)) for z in permutations(range(m))]
        for k in range(m+1):
            assert sum(comb(v, k) for v in counts) == factorial(m)//factorial(k)


def reversals():
    M, D = -Q(6, 25), Q(13, 50)
    assert M+D == Q(1, 50)
    assert M+Q(9, 16)*D == -Q(3, 32)
    assert M+Q(65, 72)*D == -Q(19, 3600)
    assert Q(9, 16)*(M+D) == Q(9, 800)
    assert M+D/8 == -Q(83, 400)
    # Perfect classification vs always negative, 1/4 positives.
    assert -Q(1, 8)+Q(3, 8)/8 == -Q(5, 64)
    # Homogeneous groups, same limiting agreement, wrong calibration.
    assert -Q(1, 10)+Q(7, 8)*Q(3, 10) == Q(13, 80)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    placement()
    expectation()
    reversals()
