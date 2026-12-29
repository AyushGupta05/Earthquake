"""Independent finite checks for Appendix L, without study data or seeds.

These are exact tests of constructions and inequalities used in the proofs.
They do not establish the asymptotic rates.
"""
from fractions import Fraction as Q
from itertools import product
from math import comb, isqrt

import mismatch


def tv(p, q):
    assert min(p+q) >= 0 and sum(p) == sum(q) == 1
    return sum(abs(x-y) for x, y in zip(p, q))/2


def absences():
    # Three mutually exclusive outcomes, ordered as neither shifts,
    # just the certain side shifts, just the other side shifts.
    cases = 0
    for num in range(1, 51):
        s = Q(num, 1000)
        truth = [Q(1, 2)-s, Q(0), Q(1, 2)+s]
        sampler = [truth[0], Q(1, 4), Q(1, 4)+s]
        shared = [truth[0], Q(1, 4)+s/2, Q(1, 4)+s/2]
        alt = [sampler[0], sampler[2], sampler[1]]
        assert tv(truth, sampler) == Q(1, 4)
        assert tv(truth, shared) == Q(1, 4)+s/2
        assert sum(p*p/q for p, q in zip(sampler, alt)) <= 1+8*s*s
        for t in (1, 2, 4, 8, 12):
            total = second = rare = Q(0)
            for a in range(t+1):
                for b in range(t-a+1):
                    k = t-a-b
                    scalar = comb(t, a)*comb(t-a, b)*sampler[0]**k
                    p = scalar*sampler[1]**a*sampler[2]**b
                    q = scalar*sampler[1]**b*sampler[2]**a
                    total += p
                    posterior = max(p, q)/(p+q)
                    if posterior > 1/(1+2*s):
                        rare += (p+q)/2
                    score = 1-posterior*(Q(1, 2)+s)
                    assert max(0, Q(1, 2)-score) <= s
                    second += p*p/q
                    cases += 1
            assert total == 1 and second <= (1+8*s*s)**t
            assert rare <= 2*s*(1+second)
    print("Joint-law histograms:", cases)


def fixed_and_boundary():
    for num in range(1, 101):
        d = Q(num, 1000)
        z = d/(1-d)
        # Treat the identity, W0 and W1 as latent component labels.
        left = [(1-d)*(1-z), (1-d)*z, d]
        right = [left[0], left[2], left[1]]
        assert tv(left, right) == 0
        assert left == [1-2*d, d, d]
    for a, b in product(range(3), repeat=2):
        if (a, b) != (2, 2):
            assert Q(a+b-a*b, 2) >= Q(a+b, 6)
    cases = 0
    for t in range(4, 65):
        for i in range(41):
            q = Q(i, 40)
            if q == 1:
                continue
            mean = Q(0)
            for j in range(t+1):
                h = Q(j, t)
                w = comb(t, j)*q**j*(1-q)**(t-j)
                extra = (h-q)**2/(1-q)
                assert 1-q <= 2*(1-h)+extra
                mean += w*extra
                cases += 1
            assert mean == q/t
    print("Fixed-quota deficit cells:", cases)


def levels():
    cells = large = 0
    for t in (*range(4, 257), *(10**i for i in range(12, 51))):
        a, r, h, count = mismatch._boundary(t, Q(1, 4))
        assert r == isqrt(t) and a == Q(3, 4)
        assert 2**(count-1) <= r*h < 2**count
        for level in range(count):
            for n in range(35):
                k = mismatch._encode(n, level, count)
                assert k == max([0]+[x for x in range(1, n+1) if x % count == level])
                assert 0 <= n-k < count
                cells += 1
        if t >= 10**12:
            for z in (j*Q(1, 5*r) for j in range(5, int(5*r*h)+1)):
                # Average over the global ticket and the fair split.
                expected = sum(Q(1, 2**(j+2))*mismatch._decrease(r, j)
                               for j in range(count) if z*r >= 2**j)
                assert expected >= 64*z
                large += 1
    print("Flag count checks:", cells, "large-t shrink checks:", large)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    absences()
    fixed_and_boundary()
    levels()
