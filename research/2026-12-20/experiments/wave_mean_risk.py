"""Fixed-parameter posterior MAE inequality with outward bounds.

All decision checks below compare integers or rationals. This standalone
check does not use floating-point quadrature or earlier synthetic outputs.
"""
from __future__ import annotations

from fractions import Fraction as Q
from math import comb

from experiments.wave_mean_math import (
    Bounds, S, cdf, ceil_div, enclose, exp_at, normal_grid, pdf, root,
)

A, B = Q(5, 2), Q(1, 4)
TILT = exp_at(Q(1, 5))
LAMBDA = (TILT-1)/100
STEPS = 8192
CUTS = 48


def mixture(fn, x, s):
    return ((1+s)*fn(x-B)+(1-s)*fn(x+B))/2


def cutoff(s, rho):
    """Enclose the unique jump point for the shifted posterior median."""
    if type(s) not in (Q, int) or abs(s) > 1:
        raise ValueError("Invalid latent mean")

    def increasing_crossing(x):
        return rho*mixture(pdf, x-A, s) - mixture(pdf, x, s)

    left, right = Q(2), Q(4)
    if increasing_crossing(left).hi >= 0 or increasing_crossing(right).lo <= 0:
        raise ArithmeticError("Unbracketed crossing")
    for _ in range(CUTS):
        m = (left+right)/2
        v = increasing_crossing(m)
        if v.hi < 0:
            left = m
        elif v.lo > 0:
            right = m
        else:
            raise ArithmeticError("Inconclusive jump location")
    return left, right


def integral(s, rho, left, right):
    """Integral of h f_s(x-a) up to the jump enclosed by left, right."""
    low = -11
    r = (1+Q(s))/2
    p, q = r.numerator, r.denominator
    grids = [normal_grid(mu, low, left, STEPS) for mu in (B, -B, A+B, A-B)]
    lower = upper = size = 0
    for f, g, u, v in zip(*grids, strict=True):
        size += 1
        fl, fh = (p*f[i]+(q-p)*g[i] for i in range(2))
        hl, hh = (p*u[i]+(q-p)*v[i] for i in range(2))
        if fl <= 0 or hl < 0:
            raise ArithmeticError("Missing positive Gaussian density")
        lower += (hl*hl)//(q*fh)
        upper += ceil_div(hh*hh, q*fl)
    if size != STEPS or pdf(11).right()/11 > Q(1, 10**25):
        raise ArithmeticError("Integration range")
    middle = rho * Bounds(lower, upper) * ((left-low)/STEPS)
    error = Q(6*15**3, 24*STEPS**2)
    slack = Q(1, 10**25) + (right-left)
    return Bounds((middle-error).lo, (middle+error+slack).hi)


def overall(body, tail):
    return (99*body+tail)/100


def conditional(s, reference=False):
    """Overall and rare risks of the conditional optimizing action."""
    rho = (enclose(1) if reference else TILT)/99
    left, right = cutoff(s, rho)

    def mass(x):
        return Bounds(mixture(cdf, left-x, s).lo, mixture(cdf, right-x, s).hi)
    g = integral(s, rho, left, right)
    body = Q(21, 20) - Q(41, 40)*mass(0) + rho*g/40
    high = Q(1, 20) + Q(21, 20)*mass(A) - g/20
    return overall(body, high), high


def envelope():
    """Grid plus interpolation loss for one million times the dual excess."""
    base, tail = conditional(0, reference=True)
    data = {}
    for i in range(-40, 41):
        s = Q(i, 40)
        r, t = conditional(s)
        data[i] = r - base + LAMBDA*(t-Q(19, 20)*tail)
    lower = []
    for i in range(41):
        w = Q(i, 40)
        g = 3*w*w/(4-w*w)
        bound = 500000*(data[i]+data[-i]) + 305*g
        lower.append(bound.left())
    loss = 305*Q(56, 9)/(8*40**2)
    return min(lower), loss


def signed_risk(wrong):
    """Two actual class risks for the fixed action using +/- theta."""
    if type(wrong) is not bool:
        raise ValueError("Expected a binary sign outcome")
    # For the corrected scalar t the assumed odds are rho*exp(a(t-a/2)).
    # Its true law is Gaussian with a random displacement of size 0 or 2b.
    rho = TILT/99
    shift = 2*B if wrong else Q(0)
    left, right = Q(2), Q(4)
    for _ in range(CUTS):
        mid = (left+right)/2
        odds = rho*exp_at(A*(mid-A/2))
        if odds.hi < S:
            left = mid
        elif odds.lo > S:
            right = mid
        else:
            raise ArithmeticError("Ambiguous signed-action cutoff")
    if not ((rho*exp_at(A*(left-A/2))).hi < S < (rho*exp_at(A*(right-A/2))).lo):
        raise ArithmeticError("Lost signed-action cutoff")

    def truncated(mean, power):
        """Integral of odds(t)^power up to cutoff for N(mean,1)."""
        slope = power*A
        prefactor = exp_at(slope*(mean-A/2)+slope*slope/2)
        for _ in range(power):
            prefactor *= rho
        return prefactor*Bounds(cdf(left-mean-slope).lo, cdf(right-mean-slope).hi)

    def average(mean, power):
        return (truncated(mean+shift, power)+truncated(mean-shift, power))/2
    body = Q(21, 20) - Q(41, 40)*average(0, 0) + average(0, 2)/40
    high = Q(1, 20) + Q(21, 20)*average(A, 0) - average(A, 1)/20
    return overall(body, high), high


def paired_error():
    """Finite sum for centered least squares over 32 high events."""
    e = enclose(0)
    for k in range(33):
        z = -B*root(2*k)
        chance = Bounds(cdf(z.left()).lo, cdf(z.right()).hi)
        e += comb(32, k)*chance
    return e/2**32


def paired():
    e = paired_error()
    x, y = signed_risk(False)
    u, v = signed_risk(True)
    return e, (1-e)*x + e*u, (1-e)*y + e*v


def limiting_floor():
    """Lower sum at r = 1/4 for the four-channel Gaussian limit."""
    def survival(x):
        return (2+x)*exp_at(-x)

    total = enclose(0)
    for k in range(1, 161):
        x = Q(k, 8)
        mass = survival(x-Q(1, 8))-survival(x)
        ch = (exp_at(x*B)+exp_at(-x*B))/2
        total += mass*4*ch/(3*ch*ch+1)
    return ((1-B*B)**2*total/2).left()
