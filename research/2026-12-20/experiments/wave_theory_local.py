"""Additional proof checks for the local MAE frontier. No fitted estimators."""
from __future__ import annotations

from math import cosh, exp, expm1, pi, sinh, sqrt

import mpmath as mp
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import chi, nct

from experiments import wave_theory as p


def slope():
    """Magnitude of the derivative of baseline high risk in log prior odds."""
    z = p.log_odds(p.REFERENCE_P)
    a = p.BASE
    v = -z-a*a/2.
    jump = exp(-.5*(v/a)**2)/(a*sqrt(2.*pi))
    left = exp(2.*v+2.*a*a)*ndtr(-v/a-2.*a)
    right = exp(-v+a*a/2.)*ndtr(v/a-a)
    exact = jump + p.WIDTH/2.*(left+right)
    delta = .00001
    finite = (p.known(z-delta, 0.).high-p.known(z+delta, 0.).high)/(2.*delta)
    if abs(exact-finite) > 1.e-9:
        raise ArithmeticError("Baseline derivative discrepancy")
    return exact


def kl_check():
    """Focal lower bound from just the baseline and the cue's second moment."""
    p0, mu = p.REFERENCE_P, .35
    base = p.frontier(0., p0, .05, False)
    gap = base["dual_change_lower"]
    lipschitz = (1.+.75*p.WIDTH)/(p.BASE*sqrt(2.*pi))
    upper = (1.-p0)*exp(base["witness_z"])*lipschitz*(cosh(mu**2)-1.)
    if gap <= upper:
        raise ArithmeticError("Insufficient margin in the sign-blind bound")
    return dict(base_dual_gap=gap, slope_bound=lipschitz, information_upper=upper,
                deficit_lower=gap-upper)


def precision_change(mu, z, mixed, nodes, weights):
    """Integrate changes with multiprecision Gauss-Hermite quadrature."""
    prior, a, scale = (mp.mpf(str(x)) for x in (p.REFERENCE_P, p.BASE, p.WIDTH))
    mu, z = mp.mpf(str(mu)), mp.mpf(str(z))
    base = mp.log(prior/(1.-prior))

    def cdf(x):
        return mp.erfc(-x/mp.sqrt(2))/2

    def gaussian(m, d):
        left = mp.exp(2*m+2*d*d)*cdf(-m/d-2*d)
        right = mp.exp(-m+d*d/2)*cdf(m/d-d)
        return scale/4*(cdf(-m/d)+left) + (1+scale)*cdf(m/d) - scale/2*right

    def loss(high):
        s = -1 if high else 1
        if not mixed:
            d2 = a*a+mu*mu
            return gaussian(s*z-d2/2, mp.sqrt(d2))
        total = mp.mpf(0)
        for t, w in zip(nodes, weights, strict=True):
            x = mp.sqrt(2)*t+high*mu
            delta = mp.log(mp.cosh(mu*x))-mu**2/2
            total += w*gaussian(s*(z+delta)-a*a/2, a)
        return total/mp.sqrt(mp.pi)

    common = loss(0)-gaussian(base-a*a/2, a)
    rare = loss(1)-gaussian(-base-a*a/2, a)
    return float((1-prior)*common+prior*rare), -float(rare)


def local_rows():
    prior = p.REFERENCE_P
    z0 = p.log_odds(prior)
    cap = p.REFERENCE.overall(prior)
    coefficient = slope()
    rows = []
    with mp.workdps(45):
        nodes, weights = mp.gauss_quadrature(32, "hermite")
        for mu in (.10, .05, .025):
            for mixed in (False, True):
                risk = p.symmetric if mixed else p.known
                z = brentq(lambda t: risk(t, mu).overall(prior)-cap, z0, z0+1.,
                           xtol=1.e-13)
                gain = p.REFERENCE.high-risk(z, mu).high
                lo, lower = precision_change(mu, z-1.e-8, mixed, nodes, weights)
                hi, upper = precision_change(mu, z+1.e-8, mixed, nodes, weights)
                if not (lo < 0. < hi and lower < gain < upper):
                    raise ArithmeticError("Independent frontier check failed")
                sd = sqrt(2.)*sinh(mu**2/2.) if mixed else sqrt(expm1(mu**2))
                leading = coefficient*(mu**2/sqrt(2.) if mixed else mu)
                rows.append(dict(mu=mu, mixed=int(mixed), log_odds=z, gain=gain,
                                 gain_lo=lower, gain_hi=upper, mae_delta_lo=lo,
                                 mae_delta_hi=hi, slope=coefficient, sd_likelihood=sd,
                                 gain_over_slope_sd=gain/(coefficient*sd),
                                 leading=leading, gain_over_leading=gain/leading))
    return rows


def cap_rows():
    c = .5
    for d in (2, 8, 64):
        threshold = c*sqrt((d-1.)/(1.-c*c))
        for ratio in (1./6., 1./3., 2./3.):
            shift = sqrt(ratio*d)
            survival = nct.sf(threshold, d-1, shift)

            def integrand(x):
                return ndtr(shift-c*x/sqrt(1.-c*c))*chi.pdf(x, d-1)

            direct = quad(integrand, 0., 24., epsabs=1.e-12, epsrel=1.e-12)[0]
            if abs(survival-direct) > 1.e-10:
                raise ArithmeticError("Noncentral t check failed")
            yield dict(dimension=d, cosine=c, ratio=ratio, direct=direct,
                       noncentral_t=survival, difference=survival-direct)
