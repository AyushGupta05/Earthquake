"""Posterior-variance bound by counting hidden-link erasure observations.

Two equal high-label blocks of sixteen events, one common latent sign.
The small-count functions also support exact enumeration tests. No real data.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction as Q
from math import comb

REVEAL = 16  # denominator of the reveal probability
CAP = 6
BLOCK = 16
SCALE = 10**24


def counts(n: int, cap: int):
    """Positive-sign weights before common factors, by exact revealed table.

    For fixed margins, a common key records the four counts revealed from
    the left then the four from the right. The index order is (--,-+,+-,++).
    Splitting by margins keeps memory small. Truncation is by total reveals.
    """
    if type(n) is not int or type(cap) is not int or not 1 <= n <= BLOCK or not 0 <= cap <= min(2*n, CAP):
        raise ValueError("Outside enumeration range")
    # Possible one-side thinnings are reused for both sides.
    def thinnings(t):
        a, b, c, d = t
        options = [[] for _ in range(cap+1)]
        for i in range(min(cap, a)+1):
            for j in range(min(cap-i, b)+1):
                for k in range(min(cap-i-j, c)+1):
                    for h in range(min(cap-i-j-k, d)+1):
                        m = comb(a, i)*comb(b, j)*comb(c, k)*comb(d, h)
                        options[i+j+k+h].append(((i, j, k, h), m))
        return options

    for row in range(n+1):
        for col in range(n+1):
            weights = Counter()
            for a in range(max(0, row+col-n), min(row, col)+1):
                t = a, row-a, col-a, n-row-col+a
                m = comb(n, row)*comb(row, a)*comb(n-row, col-a)
                options = thinnings(t)
                for k, lefts in enumerate(options):
                    for left, lc in lefts:
                        for j in range(cap-k+1):
                            for right, rc in options[j]:
                                weights[left+right] += m*lc*rc
            yield (row, col), weights


def opposite(key):
    """At the other latent sign flip the left columns and right rows."""
    a, b, c, d, e, f, g, h = key
    return b, a, d, c, g, h, e, f


def moments(n=BLOCK, cap=CAP):
    """Enclose M0 and M1 by flooring individual exact summands."""
    den = 4**n * REVEAL**(2*n)
    powers = [(REVEAL-1)**(2*n-k) for k in range(cap+1)]
    frequency = [0]*(cap+1)
    m0 = m1 = states = common = 0
    for _, weights in counts(n, cap):
        states += len(weights)
        for key, v in weights.items():
            k = sum(key)
            frequency[k] += v
            w = weights[opposite(key)]
            if not w:
                continue  # support of only one sign has zero posterior variance
            common += 1
            num = 2*v*w*powers[k]*SCALE
            base = (v+w)*den
            m0 += num//base
            m1 += (num*(v-w)**2)//(base*(v+w)**2)
    if frequency != [4**n*comb(2*n, k) for k in range(cap+1)]:
        raise ArithmeticError("Wrong mass at some reveal count")
    retained = Q(sum(x*y for x, y in zip(frequency, powers)), den)
    return dict(states=states, common=common, retained=retained,
                m0_lo=Q(m0, SCALE), m0_hi=Q(m0+common, SCALE),
                m1_lo=Q(m1, SCALE), m1_hi=Q(m1+common, SCALE))


def variance_floor(stats):
    """Lower bound on the normalized variance with proof-prior mean 1/2."""
    u, v, w = (stats[k] for k in ("m0_lo", "m1_lo", "m1_hi"))
    return u*u + (u*v-w*w)/2
