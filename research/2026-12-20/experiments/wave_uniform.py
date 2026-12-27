"""Rational bounds for the two-label proof at every block size m >= 16.

This module checks constants in docs/wave-uniform.md. It neither estimates
the information from waveforms nor bounds any empirical predictor's loss.
"""
from __future__ import annotations

from fractions import Fraction as Q
from functools import lru_cache
from math import comb

ERASURE_REVEAL = Q(591, 10000)
MU = Q(1, 17)
SERIES = 18


@lru_cache(maxsize=256)
def positive_log(x):
    """Both bounds for log(x), x in [1,2], via the positive atanh series."""
    if not 1 <= x <= 2:
        raise ValueError("Expected value between one and two")
    z = (Q(x)-1)/(Q(x)+1)
    lower = sum(2*z**(2*k+1)/(2*k+1) for k in range(SERIES))
    residual = 2*z**(2*SERIES+1)/((2*SERIES+1)*(1-z*z))
    return lower, lower+residual


def xlog_upper(x):
    x = Q(x)
    if x == 0:
        return Q(0)
    if not 0 < x <= 2:
        raise ValueError("Outside entropy range")
    y, n = x, 0
    while y < 1:
        n += 1
        y *= 2
    return x*(positive_log(y)[1]-n*positive_log(2)[0])


def entropy_step(j):
    """Upper bound on j times the fair-binomial entropy increment."""
    if type(j) is not int or not 1 <= j <= 19:
        raise ValueError("Small steps only")
    return Q(j, 2**j)*sum(comb(j, k)*xlog_upper(Q(2*k, j)) for k in range(j+1))


def cap(j):
    return Q(694 if j <= 10 else 527 if j <= 12 else 522 if j <= 14 else 519, 1000)


def tail_cap(j):
    return Q(1, 2)+Q(1, 4*j)+15*(positive_log(2)[1]-Q(7, 12))/j**2


def layer(m, j):
    """Upper bound on one eigenvalue of the observation operator."""
    if not (isinstance(m, int) and isinstance(j, int) and 1 <= j <= m//2):
        raise ValueError("Invalid slice layer")
    return Q(m-j+1, m-2*j+1)*ERASURE_REVEAL**j


def constants():
    b2 = Q(1, 16)
    q_upper = b2-(b2**3+3*b2**2)/3 + 2*(b2**5+10*b2**4+15*b2**3)/15
    e = ERASURE_REVEAL
    if not q_upper < e:
        raise ArithmeticError("Channel contraction")
    for j in range(1, 20):
        if entropy_step(j) >= cap(j):
            raise ArithmeticError("Small entropy step")
    if tail_cap(20) >= cap(20):
        raise ArithmeticError("Large entropy step")
    avg = sum(comb(16, j)*(1-e)**j*e**(16-j)*cap(j) for j in range(17))
    delta = avg * positive_log(1/(1-e))[1]
    z = e**2
    residual = (1+z)/(1-z)**3-1-4*z-9*z**2
    dependence = layer(16, 1)**2+layer(16, 2)**2+residual
    if not (delta < Q(317, 10000) and dependence < Q(4, 1000)):
        raise ArithmeticError("Fixed-sign KL")
    kl_upper = 2*(2*delta+dependence)
    # Conditional projection under the sign mixture.
    h2, h3 = Q(31, 2), 132
    kl_lower = MU**2/4 * h2**2/(h2+2*MU*h3/3)
    if not kl_lower > Q(1, 100):
        raise ArithmeticError("Mixture KL")
    t = Q(7, 10)
    f = 2-t/6+t*t/20+4*t**3/105+67*t**4/2520
    slope = -Q(1, 6)+t/10+12*t**2/105+4*67*t**3/2520
    tangent_lower = min(f-slope*t, f+slope*(1-t))
    if tangent_lower < 3/Q(156, 100):
        raise ArithmeticError("Posterior transform")
    bound = Q(156, 100)*(kl_upper-kl_lower)
    if not (0 < bound < Q(194688, 10**6)):
        raise ArithmeticError("No separation")
    return dict(channel_upper=q_upper, entropy_cap=avg, entropy_increment_upper=delta,
                residual_dependence_upper=dependence, fixed_kl_upper=kl_upper,
                mixture_kl_lower=kl_lower, tangent_lower=tangent_lower,
                transform_upper=bound, dual_gap_lower=(Q(598, 10)-305*bound)/10**6)


if __name__ == "__main__":
    for key, val in constants().items():
        print(key, f"{float(val):.13g}")
