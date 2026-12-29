"""Exact checks of vote monotonicity, file weights and audit guarantees.

All numbers here are mathematical probabilities. No historical data, fitted
models or simulation estimates are used. The finite order check inverts
the derivative of the subset moments and tests every increasing event.
"""
from fractions import Fraction as Q
from itertools import product
from math import comb, isqrt

import numpy as np

from vote_audit import binomial_tail


def uppers(n):
    """Every upward-closed set of sign vectors, numbered by positive bits."""
    if not n:
        return ((0,), (1,))
    small = uppers(n-1)
    return tuple(x+y for x in small for y in small if all(i <= j for i, j in zip(x, y)))


def orders():
    total, histories = 0, 0
    for n, size in enumerate([3, 6, 20, 168], start=1):
        inc = np.array(uppers(n), dtype=np.int64)
        assert len(inc) == size
        bits = list(range(1 << n))
        walsh = np.array([[(-1)**(S & ~x).bit_count() for S in bits] for x in bits],
                         dtype=np.int64)
        scale = inc @ walsh
        powers = [S.bit_count() for S in bits]
        pairs = [(1, 3), (1, 5), (1, 2)]
        if n <= 2:
            pairs.append((7, 10))
        for row in product(range(-1, n), repeat=n):
            if len(set(row)-{-1}) != n-row.count(-1):
                continue
            # The value at j is the selected left index paired with right j.
            internal = [sum(bool(S & (1 << j)) and i >= 0 and bool(S & (1 << i))
                            for j, i in enumerate(row)) for S in bits]
            histories += 1
            for a, d in pairs:
                # eta=a/d, q=t/D. Scale derivatives by D^(n-1).
                D = 4*d*d
                assert a*a*n <= d*d
                ts = range(-(d-a)**2, (d+a)**2+1)
                assert 2**(2*n)*n*D**(n-1) < 2**63
                dp = np.array([[0 if h == k else
                    (h-k)*(4*d*a)**k*t**(h-k-1)*D**(n-h) for t in ts]
                    for h, k in zip(powers, internal)], dtype=np.int64)
                derivatives = scale @ dp
                assert np.min(derivatives) >= 0
                total += derivatives.size
    assert histories == 252
    print("Partial matchings", histories, "event derivatives", total)


def special_chain():
    # At both endpoints and inside, check the auxiliary law including the
    # exceptional L=3, m=4 case where the last step may be deterministic.
    cases = 0
    for m in range(2, 9):
        eta = Q(isqrt(10**10//m), 10**5)
        u = (1-eta)/2
        v = (1+eta)/2
        for q in (-u*u, -u*u/2, Q(0), Q(1, 100), eta**2/2, eta**2, eta, v*v):
            if q <= 0:
                b = u
                assert abs(q/b+b) <= 1+eta and abs(q/b-b) <= 1-eta
            else:
                assert 4*q <= (1+eta)**2
            n = m-1
            laws = [((), Q(1), eta)]
            for i in range(n):
                more = []
                for x, mass, z in laws:
                    assert -1 <= z <= 1
                    for s in (-1, 1):
                        f = 1+s*z
                        if f:
                            more.append((x+(s,), mass*f/2, (q+eta*s*z)/f))
                laws = more
            moments = [Q(0)] * (1 << n)
            for x, mass, _ in laws:
                neg = sum((s < 0) << j for j, s in enumerate(x))
                for S in range(1 << n):
                    moments[S] += mass*(-1)**(S & neg).bit_count()
            for S, actual in enumerate(moments):
                k = (S & (S << 1)).bit_count()+(S & 1)
                assert actual == eta**k*q**(S.bit_count()-k)
                cases += 1
    print("Auxiliary path moments", cases)


def cycle():
    accepted = []
    for x in product((-1, 1), repeat=8):
        at = [i for i, v in enumerate(x) if v < 0]
        if len(at) <= 1 or len(at) == 2 and 3 <= at[1]-at[0] <= 5:
            accepted.append(x)
    coefficients = []
    for k in range(1, 8):
        coefficients.append(sum((-1)**x[:k].count(-1) for x in accepted))
    assert coefficients == [13, 5, -3, -7, -7, -3, 1]
    value = sum(v*Q(99, 100)**i for i, v in enumerate(coefficients))/32
    assert value < 0
    print("Eight-cycle derivative at 0.99", value)


def audit():
    f = binomial_tail
    p = Q(1, 4)
    assert f(400, 85, p) <= Q(1, 20) < f(400, 86, p)
    assert Q(".979")*f(400, 85, Q(".177")) > Q(".9503")
    assert f(400, 85, Q(".364")) < Q(4, 10**11)
    rate = (p-Q(".1587"))/(1-Q(".1587"))
    assert rate == Q(913, 8413)
    assert f(96, 5, rate) < Q(".044") < Q(".05") < f(96, 6, rate)
    assert Q(".979")*f(96, 5, Q(".021")) > Q(".9633")
    z = Q(83997, 4*(10**6-1))
    assert z < Q(".021") and 1-(1-z)*(1-Q(".1587")) < Q(".177")
    print("Both audit comparisons certified")


def first_draw():
    # Count all edge histories. Check the weight inequalities by cross
    # multiplication at rational arguments. Check the four-row lower bound.
    n = 0
    for t in range(2, 131):
        r = Q(1, t*2**t)
        p = Q(t-1, 2*t)
        assert (1-2*p)*p**t >= r/4 and (1-p)/3 <= p
        if t < 4:
            continue
        w = 32*r
        assert 0 < w <= 1
        for a in range(33):
            x = Q(a, 32)
            lhs = x**t*max(Q(1, 2)-x, 0)
            rhs = w*x*x*(1-x**(t-1))/4
            assert lhs <= rhs
            if t <= 10:
                total = sum(comb(t-1, j)*x**(j+2)*(1-x)**(t-1-j)
                            for j in range(t-1))
                assert total == x*x*(1-x**(t-1))
            n += 1
    print("Literal first-file weight comparisons", n)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    orders()
    special_chain()
    cycle()
    audit()
    first_draw()
