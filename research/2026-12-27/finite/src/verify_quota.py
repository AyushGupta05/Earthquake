"""Deterministic checks of the lower-size constraint and the two-class score.

Run with assertions enabled. Uses integer and rational calculations.
The positive-constant and uniform asymptotic conclusions use the proof.
"""
from fractions import Fraction as Q
from itertools import combinations, combinations_with_replacement, product
from math import comb, prod

from quota import _adjust, count_index, tail


def levels():
    checked = 0
    for t in range(3, 81):
        cells = [(i, 64) for i in range(65)]+[(1, 128*t), (1, 16*t)]
        for a, b in cells:
            raw = [0]+[comb(t-1, i-1)*a**i*(b-a)**(t-i) for i in range(1, t+1)]
            pooled = wsum = 0
            for r in range(t-1, 1, -1):
                pooled += raw[r]
                wsum += (t-r)*comb(t-1, r-1)
                assert wsum == (t-1)*tail(t-2, r-1)
                assert 2*wsum >= (t-1)*tail(t-1, r)
                assert wsum*max(0, b-2*a)*raw[t] <= a*pooled
                assert b*pooled <= t*a*(pooled+raw[r-1])
                assert b*raw[r] <= t*a*(raw[r]+raw[r-1])
                checked += 1
    print("Pooled binomial inequalities:", checked)


def encode():
    checked = 0
    for t in [3, 6, 10, 16, 19]:
        for free in range(4*t+1):
            for need in range(max(0, free-t)+1):
                for i in range(t):
                    for raw in range(free+1 if i else 1):
                        n = _adjust(free, need, raw, t, i)
                        assert need <= n <= free
                        assert not n or n % t == i
                        assert -t < n-raw < need+t
                        checked += 1
    print("Count adjustments:", checked)


def posterior():
    # Integrate all latent designs once, then examine every feasible vector of
    # pilot mark counts. Each count stands for a fixed ordered pattern of marks.
    m, k, t = 4, 2, 2
    atoms = {Q(0): Q(1, 2), Q(1, 4): Q(1, 4), Q(1, 2): Q(1, 4)}
    designs = []
    for fixed in combinations(range(m), k):
        for rest in product(atoms, repeat=m-k):
            it = iter(rest)
            params = tuple(Q(1) if i in fixed else next(it) for i in range(m))
            designs.append((params, prod(atoms[p] for p in rest)/comb(m, k)))
    assert sum(weight for _, weight in designs) == 1
    mu = []
    for j in range(t+1):
        cell = {p: w*p**j*(1-p)**(t-j) for p, w in atoms.items()}
        mu.append(sum(p*w for p, w in cell.items())/sum(cell.values()))
    assert mu == [Q(17, 180), Q(11, 28), Q(9, 20)]
    checked = 0
    for counts in product(range(t+1), repeat=m):
        z = counts.count(t)-k
        if z < 0:
            continue
        post = [(a, w*prod(p**j*(1-p)**(t-j) for p, j in zip(a, counts)))
                for a, w in designs]
        normalizer = sum(w for _, w in post)
        means = [(k+z*mu[t])/(k+z) if j == t else mu[j] for j in counts]
        for i in range(m):
            assert sum(a[i]*w for a, w in post) == means[i]*normalizer
            for j in range(i):
                joint = sum(a[i]*a[j]*w for a, w in post)/normalizer
                cov = -(1-mu[t])**2*k*z/((k+z)**2*(k+z-1))
                assert joint-means[i]*means[j] == (cov if counts[i] == counts[j] == t else 0)
        checked += 1
    print("Permanent-set posterior patterns:", checked)


def partitions():
    # Each selected slot is a permanent candidate, a lower probability
    # diagonal or a zero. Allow arbitrary omissions including off-diagonals.
    checked = 0
    m, k = 6, 3
    for z in range(m-k+1):
        for rest in combinations_with_replacement([Q(0), Q(1, 10), Q(1, 2)], m-k-z):
            mean_t = Q(3, 8)
            pi = (k+z*mean_t)/(k+z)
            for split in range(len(rest)+1):
                h, u = sum(rest[split:]), sum(p*p for p in rest[:split])
                for labels in product(range(3), repeat=m):
                    d = m-labels.count(0)-k
                    if d <= 0:
                        continue
                    # Maximize each score by using every nonnegative
                    # diagonal probability available in that class.
                    vals = (pi,)*(k+z)+rest
                    score = sum(sum(p for i, p in zip(labels, vals) if i == a)**2 /
                                labels.count(a) for a in (1, 2) if a in labels)
                    # Completing the squares permits a universal coefficient 12.
                    assert score <= k-(1-2*mean_t)*z+2*u+12*Q((z+h)**2, d)
                    checked += 1
    print("Two-class partitions:", checked)


def exponents():
    for r in range(3, 129):
        e = {r: -1, r-1: 2}
        for j in range(r-2, 0, -1):
            e[j] = 2*e[j+1]+r-j
        for j in range(1, r):
            a = e[j]-e[j+1]
            assert a >= 3
            assert e[j]+j*a <= 4*(1 << r)
            assert e[j]-2*e[j+1] >= r-j
            assert all(e[j]+(j-i)*a <= e[i] for i in range(1, r+1))
    # Exact t0 arithmetic at g/q=2^b. The unknown bounded offset is excluded.
    for r in [2, 8, 32, 128]:
        for b in range(0, 512, 7):
            ratio = 1 << b
            t = count_index(r, ratio)
            assert (t*tail(t, r))**2 >= ratio
            assert t == r or ((t-1)*tail(t-1, r))**2 < ratio
            for u in [1, 3]:
                assert tail(t+u+2, r+u) >= 4*tail(t, r)
    print("Moment envelopes and count shifts verified")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    levels()
    encode()
    posterior()
    partitions()
    exponents()
