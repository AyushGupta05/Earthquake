"""Exact Gaussian sign risks for fixed designs of independent training events."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import exp, expm1, isfinite, log, sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.special import log_ndtr, logsumexp, ndtr, roots_legendre
from scipy.stats import binom


@dataclass(frozen=True)
class Variance:
    tau2: float
    nu2: float
    sigma2: float

    def __post_init__(self):
        if not (self.tau2 >= 0. and self.nu2 >= 0. and self.sigma2 > 0.
                and abs(self.tau2+self.nu2+self.sigma2-1.) <= 1.e-14):
            raise ValueError("Use unit marginal variance and positive private noise")

    def weight(self, n, positives):
        """Fisher information for the mean, conditional on a high event."""
        if not (isinstance(n, int) and n > 0 and isinstance(positives, int)
                and 0 <= positives <= n):
            raise ValueError("Incompatible orientation counts")
        common = (2*positives-n)**2/n
        q = (n-common)/self.sigma2 + common/(self.sigma2+n*self.nu2)
        return q/(1.+self.tau2*q)

    def covariance(self, d):
        d = np.asarray(d)
        return self.sigma2*np.eye(len(d)) + self.tau2*np.outer(d, d) + self.nu2

    @property
    def pair(self):
        return 2./(self.sigma2+2.*self.tau2)


LAWS = {"removable": Variance(.15, .65, .20),
        "irreducible": Variance(.65, .15, .20),
        "equal": Variance(.40, .40, .20)}


def sign_error(signal, weight):
    return ndtr(-signal*np.sqrt(weight))


def log_mixture(p, shift):
    """log(1-p + p*exp(shift)) for nonpositive log shifts."""
    if not 0. < p < 1.:
        raise ValueError("Use a strictly interior training prevalence")
    if p <= .5:
        return np.log1p(p*np.expm1(shift))
    # Preserve both the tiny complementary mass and small shifts.
    return np.where(shift > -.5, np.log1p(p*np.expm1(shift)),
                    np.logaddexp(np.log1p(-p), log(p)+shift))


def exponents(signal, p, pair):
    c = signal**2/2.

    def rate(value):
        return -float(log_mixture(p, -c*value))

    return rate(1.), rate(pair)/2.


def crossing(p, pair):
    """Training strength where the asymptotic optimal design switches to singles."""
    if not (0. < p < 1. and isfinite(pair) and pair > 0.):
        raise ValueError("Use a strictly interior prevalence and a finite positive pair weight")
    if pair <= 2.:
        return 0.

    def residual(x):
        # Substitute t=exp(-x) and divide both sides by exp(x)-1.
        # 1-exp(-(pair-2)x) = (1-p)*(exp(x)-1)^2 at the crossing.
        if x == 0.:
            return pair-2.
        return -expm1(-(pair-2.)*x)/expm1(x) - (1.-p)*expm1(x)

    # (1-p) >= 2**-53 for binary64 p<1, so the right side exceeds 1 at 50.
    return sqrt(2.*brentq(residual, 0., 50., xtol=5.e-324))


@lru_cache(maxsize=4)
def quadrature(order):
    u, weights = roots_legendre(order)
    # (1/pi) integral from 0 to pi/2. Craig's representation includes the
    # factor 1/2 when the accumulated signal is exactly zero.
    return 0.5/np.sin((u+1.)*(np.pi/4.))**2, weights/4.


def craig(signal, p, event_weights, order=192):
    """Average over independent high flags for an arbitrary fixed design."""
    x, weights = quadrature(order)
    s = -signal**2*np.asarray(event_weights)[:, None]*x
    return float(weights @ np.exp(log_mixture(p, s).sum(axis=0)))


def search(signal, p, budget, pair, order=192, *, logarithmic=False):
    """Errors for k=0..B/2 balanced pairs and B−2k singleton events."""
    x, weights = quadrature(order)
    s = -signal**2*x
    one = log_mixture(p, s)
    two = log_mixture(p, s*pair)
    k = np.arange(budget//2+1)[:, None]
    values = (budget-2*k)*one + k*two
    if logarithmic:
        return logsumexp(values+np.log(weights), axis=1)
    return (np.exp(values)*weights).sum(axis=1)


def summation(signal, p, singles, pairs, pair, *, logarithmic=False):
    """Independent binomial calculation for the same two-size designs."""
    i = np.arange(singles+1)
    j = np.arange(pairs+1)
    if logarithmic:
        weights = binom.logpmf(i, singles, p)[:, None] + binom.logpmf(j, pairs, p)
        return float(logsumexp(weights+log_ndtr(-signal*np.sqrt(i[:, None]+pair*j))))
    a = binom.pmf(i, singles, p)
    b = binom.pmf(j, pairs, p)
    return float(np.sum(a[:, None]*b*sign_error(signal, i[:, None]+pair*j)))


def designs(budget, smallest=(1, 0)):
    """Enumerate partitions into (event size, number positive), ignoring order."""
    if budget == 0:
        yield ()
        return
    for n in range(smallest[0], budget+1):
        for positive in range(n+1):
            current = n, positive
            if current >= smallest:
                for rest in designs(budget-n, current):
                    yield (current, *rest)


def allocation(law, signal, p, budget):
    """Compare singletons, balanced pairs and the finite optimizer."""
    errors = search(signal, p, budget, law.pair)
    small = np.min(errors) < 1.e-100
    logs = search(signal, p, budget, law.pair, logarithmic=True) if small else None
    k = int(np.argmin(logs if small else errors))
    high_precision = search(signal, p, budget, law.pair, order=384)
    extra = {}
    if small:
        check = search(signal, p, budget, law.pair, order=384, logarithmic=True)
        mismatch = float(np.max(np.abs(logs-check)))
        for j in {0, k, budget//2}:
            other = summation(signal, p, budget-2*j, j, law.pair, logarithmic=True)
            mismatch = max(mismatch, abs(logs[j]-other))
        if not np.isfinite(mismatch) or mismatch > 1.e-7:
            raise ArithmeticError("Log-risk verification failed")
        extra = dict(log_optimum_error=logs[k], log_single_error=logs[0], log_pair_error=logs[-1],
                     max_log_discrepancy=mismatch)
    discrepancy = float(np.max(np.abs(errors-high_precision)))
    for j in {0, k, budget//2}:
        val = summation(signal, p, budget-2*j, j, law.pair)
        discrepancy = max(discrepancy, abs(val-errors[j]))
    count = 0
    if budget <= 8:
        best = np.inf
        for design in designs(budget):
            values = [law.weight(*event) for event in design]
            best = min(best, craig(signal, p, values))
            count += 1
        discrepancy = max(discrepancy, abs(errors[k]-best))
    if discrepancy > 2.e-11 or (np.diff(errors, 2) < -2.e-12).any():
        raise ArithmeticError("Acquisition calculation or convexity check failed")
    one, two = exponents(signal, p, law.pair)
    return dict(training_mu=signal, p=p, budget=budget, single_error=errors[0],
                pair_error=errors[-1], optimum_error=errors[k], pairs=k,
                singles=budget-2*k, no_high_lower=.5*exp((budget-k)*log(1.-p)),
                single_rate=one, pair_rate=two, switch_mu=crossing(p, law.pair),
                enumerated=count, max_discrepancy=discrepancy, **extra)


def grouping_rates(law, signal, batches, balanced):
    """Known pairing optimum and specified lower-information score risks."""
    w = law.pair
    names = ("oracle", "pooled", "centered", "shuffled_centered")
    if balanced:
        return dict.fromkeys(names, sign_error(signal, 2*w*batches))
    # The shuffled partner matches with probability 1/3 per batch. When
    # unmatched, its transformed noise is independent of the negative row.
    k = np.arange(batches+1)
    r = law.tau2 - law.nu2
    shuffled = np.sum(binom.pmf(k, batches, 1./3.) *
                      sign_error(signal, 2.*batches**2/(batches+r*k)))
    return dict(oracle=sign_error(signal, (w+law.weight(2, 2))*batches),
                pooled=sign_error(signal, 4.*batches/(1.+law.tau2)),
                centered=sign_error(signal, w*batches), shuffled_centered=shuffled)
