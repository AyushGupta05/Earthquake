"""Outward integer enclosures for the particular synthetic sign experiment.

The grid is fixed for checking one numerical inequality. These primitives
are deliberately restricted to the finite ranges used in the proof.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
from math import isqrt

S = 10**90


def ceil_div(a, b):
    return -(-a//b)


@dataclass(frozen=True)
class Bounds:
    """Inclusive endpoints in units of 1/S."""
    lo: int
    hi: int

    def __post_init__(self):
        if not (type(self.lo) is int and type(self.hi) is int and self.lo <= self.hi):
            raise ArithmeticError("Invalid integer interval")

    def __neg__(self):
        return Bounds(-self.hi, -self.lo)

    def __add__(self, other):
        other = enclose(other)
        return Bounds(self.lo+other.lo, self.hi+other.hi)

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-enclose(other))

    def __rsub__(self, other):
        return enclose(other) + (-self)

    def __mul__(self, other):
        other = enclose(other)
        xy = (self.lo*other.lo, self.lo*other.hi, self.hi*other.lo, self.hi*other.hi)
        return Bounds(min(xy)//S, ceil_div(max(xy), S))

    __rmul__ = __mul__

    def reciprocal(self):
        if self.lo <= 0:
            raise ArithmeticError("Positive denominator required")
        return Bounds(S*S//self.hi, ceil_div(S*S, self.lo))

    def __truediv__(self, other):
        return self*enclose(other).reciprocal()

    def left(self):
        return Q(self.lo, S)

    def right(self):
        return Q(self.hi, S)


def enclose(x):
    if isinstance(x, Bounds):
        return x
    if not isinstance(x, (Q, int)):
        raise TypeError("Expected rational input")
    r = Q(x)*S
    return Bounds(r.numerator//r.denominator, ceil_div(r.numerator, r.denominator))


def root(x):
    x = Q(x)
    k = isqrt(int(x*S*S))
    return Bounds(k, k+1)


@lru_cache(maxsize=8192)
def exp_at(x):
    """Enclose e^x by a positive series at |x|/128 and seven squares."""
    if not isinstance(x, (Q, int)) or abs(x) > 110:
        raise ValueError("Outside exponential verification range")
    z = enclose(abs(Q(x))/128)
    lo = hi = total_lo = total_hi = S
    for i in range(1, 59):
        lo = lo*z.lo//(S*i)
        hi = ceil_div(hi*z.hi, S*i)
        total_lo += lo
        total_hi += hi
    # The remaining series is bounded by twice the next term.
    tail = 2*ceil_div(hi*z.hi, S*59)
    v = Bounds(total_lo, total_hi+tail)
    for _ in range(7):
        v *= v
    return v.reciprocal() if x < 0 else v


def normalizer():
    # Machin's identity, alternating series between partial sums 80 and 81.
    def arctan(d):
        a = sum(Q((-1)**j, (2*j+1)*d**(2*j+1)) for j in range(80))
        return Bounds(enclose(a).lo, enclose(a+Q(1, 161*d**161)).hi)
    pi = 16*arctan(5)-4*arctan(239)
    inv = (2*pi).reciprocal()
    return Bounds(root(inv.left()).lo, root(inv.right()).hi)


C = normalizer()


def pdf(x):
    x = Q(x)
    return C*exp_at(-x*x/2)


def cdf(x):
    """Integrate the alternating exponential series from zero to x."""
    x = Q(x)
    if abs(x) > 5:
        raise ValueError("Outside CDF verification range")
    if x < 0:
        return 1-cdf(-x)
    z = enclose(-x*x/2)
    term = enclose(x)
    total = term
    for j in range(1, 80):
        term = (term*z)/j
        total += term/(2*j+1)
    # Terms decrease from j = 13 onward since x^2/2 <= 12.5.
    upper = total + term*z/(80*161)
    return Q(1, 2) + C*Bounds(total.lo, upper.hi)


def normal_grid(mu, start, stop, n):
    """Normal densities at exact midpoint locations, via two recurrences."""
    step = Q(stop-start, n)
    delta = start+step/2-mu
    val = pdf(delta)
    ratio = exp_at(-step*delta-step*step/2)
    decay = exp_at(-step*step)
    for _ in range(n):
        yield val.lo, val.hi
        val = Bounds(val.lo*ratio.lo//S, ceil_div(val.hi*ratio.hi, S))
        ratio = Bounds(ratio.lo*decay.lo//S, ceil_div(ratio.hi*decay.hi, S))
