"""One-view population frontiers for the synthetic training-views study.

The high flag is observed in training. A deployed predictor receives only a
base score and the new oriented measurement. No catalogue data are used.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, hypot, log, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import log_ndtr, ndtr

WIDTH = 0.1
BASE = 2.5
REFERENCE_P = 0.01
BOUND = 12.
FINE = 2**18
PAD = 2.e-11


@dataclass(frozen=True)
class Risk:
    common: float
    high: float

    def overall(self, p: float) -> float:
        return (1.-p)*self.common + p*self.high


def log_odds(p):
    if not 0. < p < 1.:
        raise ValueError("A prevalence must be strictly between zero and one")
    return log(p/(1.-p))


def median(z):
    """MAE-optimal point when the log posterior odds of a high record are z."""
    z = np.asarray(z)
    distance = -0.5*WIDTH*np.expm1(-np.abs(z))
    return np.where(z < 0., -distance, 1.+distance)


def log_cosh(x):
    return np.logaddexp(x, -x) - log(2.)


def common_loss(m, d):
    """Expected absolute loss on the lower interval with log odds N(m, d^2)."""
    def truncated(mean, k):
        # E[exp(kX) 1{X < 0}] for a normal X. The result stays in [0,1].
        return np.exp(k*mean + 0.5*(k*d)**2 + log_ndtr(-mean/d - k*d))

    return (WIDTH/4.*(ndtr(-m/d) + truncated(m, 2.))
            + (1.+WIDTH)*ndtr(m/d) - WIDTH/2.*truncated(-m, 1.))


def known(z, mu, *, reversed_sign=False):
    """Train for one orientation, then evaluate on that sign or its opposite."""
    d = hypot(BASE, mu)
    return Risk(float(common_loss(z-d*d/2., d)),
                float(common_loss(-z-d*d/2. + 2.*mu**2*reversed_sign, d)))


def symmetric_loss(z, mu, high, t):
    shift = log_cosh(mu*t) - mu**2/2.
    offset = -(z+shift) if high else z+shift
    return common_loss(offset-BASE**2/2., BASE)


def symmetric(z, mu):
    """Integrate over the absolute value of the oriented observation."""
    def part(high):
        def integrand(t):
            u = mu*high
            density = (exp(-.5*(t-u)**2) + exp(-.5*(t+u)**2))/sqrt(2.*np.pi)
            return float(symmetric_loss(z, mu, high, t))*density

        return quad(integrand, 0., np.inf, epsabs=1.e-13, epsrel=1.e-12)[0]

    return Risk(part(False), part(True))


def symmetric_bounds(z, mu, subdivisions=FINE):
    """Riemann bounds in exact arithmetic using monotonicity, evaluated in binary64."""
    if not 0. <= mu <= 2.25 or subdivisions < 1:
        raise ValueError("Use the prespecified range and a positive step count")
    t = np.linspace(0., BOUND, subdivisions+1)
    lower, upper = [], []
    for high in (False, True):
        shift = mu*high
        tail = ndtr(shift-t) + ndtr(-shift-t)
        weights = -np.diff(tail)
        loss = symmetric_loss(z, mu, high, t)
        lower.append(float(np.sum(weights*np.minimum(loss[:-1], loss[1:]))))
        upper.append(float(np.sum(weights*np.maximum(loss[:-1], loss[1:])))
                     + (1.+WIDTH)*tail[-1])
    return Risk(*lower), Risk(*upper)


REFERENCE = known(log_odds(REFERENCE_P), 0.)


def frontier(mu, p, goal, mixed):
    """Compute the primal and a dual witness at fixed inputs, without fitting."""
    if not (0. <= mu <= 2.25 and 0. < goal < 1.):
        raise ValueError("Use a supported signal and a positive fractional gain")
    cap = REFERENCE.overall(p)
    target = (1.-goal)*REFERENCE.high
    if target <= WIDTH/4.:
        raise ValueError("This diagnostic assumes a target above the high-class floor")
    risks = symmetric if mixed else known
    start = log_odds(p)
    if risks(start, mu).high <= target:
        optimum = start
    else:
        # Preserve the original bracket wherever valid. For tiny prevalences
        # the log prior can be far more negative than the optimal log odds.
        upper = start+60.
        if risks(upper, mu).high > target:
            upper = max(upper+60., 60.)
        if risks(upper, mu).high > target:
            raise ArithmeticError("Target indistinguishable from the risk floor")
        optimum = brentq(lambda z: risks(z, mu).high-target, start, upper, xtol=1.e-12)
    theoretical = risks(optimum, mu)
    # Move slightly into the feasible half space for a numerical witness.
    used = optimum + 1.e-4
    lagrange = (1.-p)*exp(used) - p
    witness = risks(used, mu)
    lo, hi = symmetric_bounds(used, mu) if mixed else (witness, witness)
    for a, b, c in ((lo.common, witness.common, hi.common), (lo.high, witness.high, hi.high)):
        if not (0. <= a <= b+PAD and b-PAD <= c <= 1.+WIDTH+PAD):
            raise ArithmeticError("Gaussian integration disagrees with its monotonicity bounds")
    dual = lo.overall(p) + lagrange*(lo.high-target) - cap
    primal = hi.overall(p) - cap
    slack = target - hi.high
    decision = "undecided"
    if primal < -PAD and slack > PAD:
        decision = "feasible"
    if dual > (1.+lagrange)*PAD:
        decision = "impossible"
    return dict(mu=mu, p=p, goal=goal, information="symmetric" if mixed else "known",
                reference_mae=cap, reference_high=REFERENCE.high, high_cap=target,
                optimum_z=optimum, minimum_mae=theoretical.overall(p),
                optimum_high=theoretical.high, witness_z=used, multiplier=lagrange,
                witness_mae=witness.overall(p), witness_high=witness.high,
                upper_change=primal, high_slack_lower=slack, dual_change_lower=dual,
                decision=decision)
