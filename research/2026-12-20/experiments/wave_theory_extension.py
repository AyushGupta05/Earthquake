"""Post-protocol numerical checks of the hidden-label limit laws. No training."""
from __future__ import annotations

from math import ceil, exp, expm1, isfinite, log, pi, sinh, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.special import log_ndtr, ndtr, roots_hermitenorm
from scipy.stats import poisson

from experiments.wave_theory import BASE, log_cosh
from experiments.wave_theory_design import sign_error
from experiments.wave_theory_sim import MU

LOGS = 10, 50, 200, 800


def visibility(law, n, rho):
    """Squared separations of the high flag and the signed mark."""
    a2 = BASE**2*n/(1.+(n-1)*rho)
    b2 = MU**2*law.weight(n, n//2)
    return a2, b2


def affinity_deficit(law, n, rho, log_inv, *, quadratic=False, posterior=False):
    """(1−Bhattacharyya coefficient) divided by prevalence or its square.

    Condition on a high base score and integrate over Gaussian noise. The
    second formula also changes the law of the mark. Log coordinates permit
    log(1/prevalence) = 800 without rounding the probability to zero.
    """
    a2, b2 = visibility(law, n, rho)
    a, b = sqrt(a2), sqrt(b2)
    nodes, weights = roots_hermitenorm(128 if posterior else 96)
    weights = weights/sqrt(2.*pi)
    offset = log_inv + float(np.log1p(-exp(-log_inv))) - a2/2.
    scale = log_inv if quadratic else 0.
    if posterior:
        r = b*(b+nodes)
        mark = log_cosh(r) - b2/2.
        tilt2 = np.tanh(r)**2

        def part(s):
            log_q = -np.logaddexp(0., s-mark)
            inner = np.sqrt(np.maximum(0., 1.-np.exp(2.*log_q)*tilt2))
            return np.exp(log_q+scale)*tilt2/(1.+inner)
    else:
        r = np.abs(b*nodes)
        hi, lo = r-b2/2., -r-b2/2.
        # There is no exact zero node because the quadrature has even order.
        numerator = 2.*(hi+np.log(-np.expm1(-2.*r))) - log(2.)

        def part(s):
            x = np.logaddexp(s, hi)/2.
            y = np.logaddexp(s, lo)/2.
            denom = 2.*np.logaddexp(x, y)
            return np.exp(numerator-denom+scale)

    def integrand(g):
        return float(np.sum(part(offset-a*g)*weights))*exp(-g*g/2.)/sqrt(2.*pi)

    points = [-8., -4., 0., 4., 8.]
    if abs(offset/a) < 36.:
        points += [offset/a+dx for dx in (-1., 0., 1.)]
    return quad(integrand, -40., 40., points=sorted(set(points)), epsabs=1.e-110,
                epsrel=1.e-10, limit=250)[0]


def deficit_rows(name, law):
    for log_inv in LOGS:
        for c, rho in ((1, 0.), (2, 0.), (3, 0.), (0, 0.), (0, 1.)):
            n = 2*ceil(c*log_inv/(2.*BASE**2)) if c else 2
            a2, b2 = visibility(law, n, rho)
            args = law, n, rho, log_inv
            first = affinity_deficit(*args, quadratic=c == 0)
            second = affinity_deficit(*args, quadratic=c == 0, posterior=True)
            relative = abs(first-second)/max(first, second)
            if not (first > 0. and second > 0. and relative < 1.e-6):
                raise ArithmeticError("Mismatch between Gaussian affinity calculations")
            if c:
                limit = (c-1)/2.*(1.-exp(-MU**2/(2.*law.tau2)))
            else:
                limit = exp(a2)*sinh(b2)/2.
            yield dict(law=name, log_inv=log_inv, coefficient=c, base_corr=rho,
                       views=n, power=1 if c else 2, first=first, second=second,
                       relative_gap=relative, limit=limit)


def bounded_optimum(law, rho):
    """Maximize the local information per record using an explicit tail bound."""
    if not (0. < rho <= 1. and law.tau2 > 0.):
        raise ValueError("Positive shared variances are required here")
    def log_sinh(x):
        return x+log(-expm1(-2.*x))-log(2.)

    a_max, b_max = BASE**2/rho, MU**2/law.tau2
    envelope = a_max+log_sinh(b_max)
    if not isfinite(envelope):
        raise ValueError("The log envelope exceeds binary64")
    best, top, n = -float("inf"), 0, 0
    while envelope-log(n+1) > best:
        # This finite enumeration is a diagnostic. Never present a capped
        # search as a certificate for larger sensor budgets.
        if n >= 2_000_000:
            raise ArithmeticError("Upper bound still open after two million views")
        n += 1
        a2, b2 = visibility(law, n, rho)
        candidate = a2+log_sinh(b2)-log(n)
        if candidate > best:
            best, top = candidate, n
    bound = envelope-log(n+1)
    out = dict(base_corr=rho, views=top, information_per_record=None, checked_through=n,
               remaining_upper=None)
    if envelope < 700.:
        a2, b2 = visibility(law, top, rho)
        out["information_per_record"] = exp(a2)*sinh(b2)/top
        out["remaining_upper"] = exp(a_max)*sinh(b_max)/(n+1)
    else:
        # Keep a finite log answer even when information itself overflows.
        out.update(log_information_per_record=best, log_remaining_upper=bound)
        for field, score in (("information_per_record", best), ("remaining_upper", bound)):
            if score <= log(np.finfo(float).max):
                out[field] = exp(score)
    return out


def poisson_risk(mean, weight):
    # In the displayed calculations the mean is at most 3.125.
    k = np.arange(80)
    if not (0. <= mean <= BASE**2/2. and poisson.sf(k[-1], mean) < 1.e-60):
        raise ArithmeticError("Poisson tail outside check range")
    return float(np.sum(poisson.pmf(k, mean)*sign_error(MU, k*weight)))


def gate_rows(name, law):
    """Check a constructive indicator rule at a logarithmic recording depth."""
    for log_inv in LOGS:
        n = 2*ceil((2.*log_inv+log_inv**.75)/(2.*BASE**2))
        mean = log_inv/n
        a = BASE*sqrt(n)
        miss = mean*ndtr(log_inv/a-a/2.)
        # Upper bound using m <= mean / prevalence without forming m.
        false = mean*exp(log_inv+log_ndtr(-log_inv/a-a/2.))
        w = law.weight(n, n//2)
        yield dict(law=name, log_inv=log_inv, views=n, rare_mean_upper=mean,
                   miss_upper=miss, false_upper=false,
                   poisson_proxy=poisson_risk(mean, w),
                   log_poisson_error_bound=log(1.+2.*mean)-log_inv,
                   limiting_error=poisson_risk(BASE**2/2., 1./law.tau2))
