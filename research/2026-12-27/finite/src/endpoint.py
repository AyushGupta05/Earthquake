"""Endpoint construction for the joint-TV theorem, Appendix L.

This is a proof implementation. The conservative constants make the
second vote impractical. Tests exercise the large-N formulas directly
on integer counts without constructing a fictitious draw history.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from math import isqrt

import numpy as np

from flagged import _input, _parameters
from learning import _below, _fraction
from mismatch import (_joint_targets, _majorities, _parts, _transmit,
                      joint_vote)


@dataclass(frozen=True)
class Settings:
    q: Q
    beta: Q
    xi: Q
    gain: Q
    sigma: Q
    top: int

    @property
    def cutoff(self):
        return 1-self.q+self.xi/3


def _calibrate(c, size, beta, xi):
    """Return rational estimates of q_* and L_* with error O_c(1/size).

    In the Gaussian ratio, integrate exp(-c^2 x^2/2) directly. The
    constant in the normal density cancels. The Taylor and endpoint
    errors before division are O(2^-bits). Use w^2=1/2 exactly.
    """
    bits = (size+1).bit_length()+xi.denominator.bit_length()+12
    scale = 1 << bits
    w = Q(isqrt((scale*scale)//2), scale)
    a, b = Q(1, 2), Q(1)
    # Polynomial antiderivative evaluated on [lo,hi].
    def integral(lo, hi, hi_squared):
        x = y = Q(0)
        for j in range(bits, -1, -1):
            x = Q(1, 2*j+1)-x*c*c*lo*lo/(2*j+2)
            y = Q(1, 2*j+1)-y*c*c*hi_squared/(2*j+2)
        return hi*y-lo*x

    area = integral(a, b, 1)
    ratio = integral(a, w, a)/area
    at_half = Q(1)
    for j in range(bits, 0, -1):
        at_half = 1-c*c*at_half/(8*j)
    q = (1+ratio)/2
    gain = 8*area/(beta*(1-ratio)*at_half)
    return Q(round(scale*q), scale), Q(round(scale*gain), scale)


def settings(t, c):
    """Public calibration for fixed c. It never uses lists or draws."""
    _, t, _ = _parameters(2, t, None)
    if t < 4 or isinstance(c, (bool, np.bool_)):
        raise ValueError("need at least four draws and 0 < c <= 1")
    c = _fraction(c)
    if not 0 < c <= 1:
        raise ValueError("need 0 < c <= 1")
    size = t//2
    sigma = Q(1, isqrt(size))
    beta, xi = c**3/10**14, c**6/10**26
    q, gain = _calibrate(c, size, beta, xi)
    top = 0
    while sigma*2**top < 2*xi:
        top += 1
    return Settings(q, beta, xi, gain, sigma, top)


def _level(p, j):
    """Return interval start, width, level probability and decrease."""
    if not 0 <= j <= p.top:
        raise ValueError("impossible endpoint level")
    width = p.sigma*(1 << max(j-1, 0))
    prob = (Q(1, 1 << j)+Q(1, 1 << (p.top-j)))/4
    return (width if j else Q(0)), width, prob, p.gain*width/prob


def _coin(prob, rng):
    return _below(rng, prob.denominator) < prob.numerator


def _choose(p, rng):
    # One outcome is left unused for each side of the symmetric grid.
    draw = _below(rng, 1 << (p.top+2))
    for j in range(p.top+1):
        draw -= (1 << j)+(1 << (p.top-j))
        if draw < 0:
            return j
    return None


def _keep(count, distance):
    l, s = divmod(distance, 2)
    base, step = (2+4*s) << l, 8 << l
    return max(0, count-(count-base) % step)


def _read(count):
    """Decode J-j from a positive even count."""
    if count <= 0 or count % 2:
        raise ValueError("positive even flag count required")
    shift = (count & -count).bit_length()-1
    return 2*(shift-1)+((count >> (shift+1)) & 1)


def _tilt(p, j, hits, size, rng):
    start, width, _, _ = _level(p, j)
    flags = []
    for i, h in hits:
        fraction = min(Q(1), max(Q(0), (p.q-Q(h, size)-start)/width))
        if _coin(fraction, rng):
            flags.append(i)
    return flags[:_keep(len(flags), p.top-j)]


def endpoint_file(left, right, draws, rng, *, c=1):
    """Binary file for joint-TV error at and above the sharp radius.

    Share the draw count t and signal constant c with the decoder.
    Only the first group is used when the theoretical grid is inactive.
    """
    samples, _ = _input(left, right, draws, rng, None)
    t, m = samples.shape
    p = settings(t, c)
    size = t//2
    first, second = samples[:-size], samples[-size:]
    edges = [e for e in _majorities(first)
             if len(first)-e[2] <= p.cutoff*len(first)]
    marks = _joint_targets(edges, first, p.cutoff)
    if (4*(len(edges)-(m+1)//2) > m and p.top and _coin(p.beta, rng)):
        j = _choose(p, rng)
        if j is None:
            flags = []
        else:
            hits = ((i, int(np.count_nonzero(second[:, i] == col)))
                    for i, col, _ in edges if i in marks)
            flags = _tilt(p, j, hits, size, rng)
    else:
        flags = sorted(marks)
        if flags and len(flags) % 2 == 0:
            flags.pop()
    return _transmit(left, right, edges, flags, rng)


def endpoint_vote(file, t, rng, *, c=1):
    """Recover the graph or calibrated vote solely from the public file."""
    p = settings(t, c)
    x, y, flags, n, count = _parts(file, rng, True, split=False)
    if not count or count % 2:
        return joint_vote(file, rng)
    m = len(x)
    excess = n-(m+1)//2
    if 4*excess <= m or count > 2*excess or not p.top:
        raise ValueError("impossible endpoint count")
    j = p.top-_read(count)
    decrease = _level(p, j)[-1]
    h, amount = decrease.denominator, decrease.numerator
    score = sum((h-amount if flags[i] else h)*int(x[i])*int(y[i])
                for i in range(n))
    width = h-amount if 2*count > n else h
    return 1 if _below(rng, 2*width) < width+score else -1
