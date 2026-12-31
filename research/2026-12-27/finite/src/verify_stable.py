"""Certificates for imperfect certainty and the identical-edge example.

Run with assertions enabled. Decimal strings are exact rationals.
"""
from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import comb, factorial

from verify_few import risk, root


def equal_edges():
    # Allow fixed points inside the chosen subset.
    m, step = 10**6, 14_000
    z = Q(sum(j*step-1 for j in range(1, 4)), 4*m)
    assert 1-z == Q(".97900075")
    rate = z*m/(m-1)
    assert 1-rate+rate/m == 1-z and rate/m == z/(m-1)
    one = 1-(1-rate)**2*(1-risk(Q(1))[1]-Q("1.1")/m)
    assert one < Q(".193621")
    print("One-draw selection error below 0.193621")
    for n in range(3, 7):
        for k in range(n+1):
            v = [[0]*n for _ in range(n)]
            for subset in combinations(range(n), k):
                for perm in permutations(subset):
                    links = dict(zip(subset, perm))
                    for i in range(n):
                        v[i][links.get(i, i)] += 1
            moved = Q(max(0, k-1), n)
            count = factorial(n)//factorial(n-k)
            for i, j in product(range(n), repeat=2):
                assert Q(v[i][j], count) == (moved/(n-1) if i != j else 1-moved)
    print("Small permutation edge identities verified")


def bounds():
    for s, a, b, J, H, R, E, C, limit in (
            (1, Q(3, 8), Q(3, 8), "1.65", "1.57", ".165",
             (".004795", ".009931", ".015536"), (".011080", ".006905", ".024888"),
             ".27196525"),
            (2, Q(0), Q(9, 32), "1.25", "1.66", ".30",
             (".010563", ".022692", ".036747"), (".019287", ".012019", ".043324"),
             ".29447175")):
        J, H, R, eta = Q(J), Q(H), Q(R), Q(".001")
        E, C = list(map(Q, E)), list(map(Q, C))
        gap = s*Q(".142")
        m = 10**6
        for theta in (-1, 1):
            u = s*theta*eta-(b if s == 2 else 0)
            B = a*b
            assert abs(u-B) < gap
            assert (u-B)**2 < R*R*(1-a*a)*(1-b*b)
            for w in (u, B):
                info = Q(0)
                for x, y in product((-1, 1), repeat=2):
                    cell = 1+x*a+y*b+x*y*w
                    assert cell > 0 and (1+x*a)*(1+y*b)/cell < H
                    info += 1/(4*cell)
                assert info < J
        for j in range(3):
            x = Q("0.014")*(j+1)
            A1 = R*(2*H*x/(1-x)+root(2*H/(m*(1-x)))[1])
            AK = R*(2*H*x/(1-x)+root(2*H*x/(1-x))[1])
            y = Q("2.72")*J*gap*gap*x*(1-x)
            assert AK < 1 and y < 1
            cost = A1/(2*(1-AK)**2)+y/(2*root(1-y)[0])
            assert cost < E[j]
            diff = s*(1-7*(Q(9, 64)+(2*j+1)*eta))
            assert J*diff**2 < C[j]**2
        tv = (1+sum(C)+2*sum(E)-E[2])/4
        assert tv == Q(limit)
        loss = (1-tv)*Q(m-1, 2*m)
        assert loss > (Q(".364017") if s == 1 else Q(".352763"))
        print("Test", s, "pool TV upper", tv, "full support loss lower", loss)


def one_sided():
    # Majority increments with randomized ties and the low-p binomial tail.
    majority, projected = 0, 0
    for eta in [Q(1, 7), Q(1, 2), Q(1, 11), Q(1, 100)]:
        p, err = (1+eta)/2, []
        for n in range(30):
            mass = [comb(n, i)*p**i*(1-p)**(n-i) for i in range(n+1)]
            err.append(sum(x*((2*i < n)+Q(2*i == n, 2)) for i, x in enumerate(mass)))
        for n in range(29):
            atom = comb(n, n//2)*(p*(1-p))**(n//2) if n % 2 == 0 else 0
            assert err[n]-err[n+1] == eta*atom/2
            majority += 1
    # For three possible edges, check the counting step of the exponential
    # argument for all histories under independent half-inclusion.
    for t in range(1, 5):
        for rows in product(range(8), repeat=t):
            present = [sum((A & T) == A for T in rows) for A in range(8)]
            q = [Q(1)-Q(1, 2**bin(A).count("1")) for A in range(8)]
            w = [t*x/2-t+n for x, n in zip(q, present)]
            if max(w) > 0:
                assert all(2*n > t for z, n in zip(w, present) if z == max(w))
            assert w[0] == 0
            projected += 1
    print("Majority increments", majority, "projected histories", projected)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    equal_edges()
    bounds()
    one_sided()
