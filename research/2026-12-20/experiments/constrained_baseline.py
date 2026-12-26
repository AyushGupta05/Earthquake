"""Numerical checks of the observable-baseline theorem on bounded finite laws."""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import constrained_examples as ex, constrained_regret as cr
from experiments.constrained_certificate import price
from experiments.constrained_checks import BUDGETS, DEST, PREVALENCE, TOL


def promoted(q, b, a):
    # Compute the ratios and kinks in the same precision used to round up.
    law = cr.Law(*(np.asarray(t, dtype=float) for t in (q.x, q.y, q.p)))
    start, stop = np.asarray(b, float), np.asarray(a, float)
    if (start.shape != q.x.shape or stop.shape != q.x.shape
            or not np.isfinite([start, stop]).all() or np.max(np.abs([start, stop])) > 1.):
        raise ValueError("Reports must be bounded vectors on the same design")
    return law, start, stop


def jump_terms(q, b, a):
    q, b, a = promoted(q, b, a)
    d = np.abs(b) - np.abs(a)
    high = q.y >= 0.
    r = np.where(d >= 0., q.p[:, high].sum(1), q.p[:, ~high].sum(1))
    return q.x*r, np.abs(d), np.sum(q.p*abs(q.y), axis=1)


def jump_bound(q, b, a, z):
    """Minimize the one-sided bound by locating the crossing of the two slopes."""
    if not np.isfinite(z) or z <= 0.:
        raise ValueError("Require a positive score tolerance")
    weight, change, m = jump_terms(q, b, a)
    eta = 11.*np.sqrt(float(z))
    # Coordinates with m = 0 never change the slope. A price greater than
    # the value at zero divided by eta cannot improve the objective.
    price = 0.
    valid = (m > 0.) & (weight > 0.) & (change > 0.)
    if np.any(valid):
        upper = (weight@change)/eta
        ratio = np.full(len(m), upper)
        with np.errstate(over="ignore"):
            ratio[valid] = np.minimum(upper, change[valid]/m[valid])
        ids = np.flatnonzero(valid)
        order = ids[np.argsort(-ratio[ids])]
        paid = np.cumsum((weight*m)[order])
        k = np.searchsorted(paid, eta)
        if k < len(paid):
            # Evaluate just above the kink. A downward-rounded ratio can
            # leave a spurious positive hinge larger than the entire budget.
            price = np.nextafter(ratio[order[k]], np.inf)
    return float(eta*price + weight @ np.maximum(0., change-price*m))


def primal(q, b, a, z):
    """Solve the one-budget fractional knapsack LP in rational arithmetic.

    The budget is the actual floating-point 11 sqrt(z). Working with exact
    fractions from then on avoids solver truncation of small coefficients.
    Exchanging any lower-value mass for higher return per unit cost proves
    optimality of filling in descending ratio order.
    """
    if not np.isfinite(z) or z <= 0.:
        raise ValueError("Require a positive score tolerance")
    q, b, a = promoted(q, b, a)
    left = Fraction(float(11.*np.sqrt(float(z))))
    total = Fraction(0)
    items = []
    for x, row, start, stop in zip(q.x, q.p, b, a, strict=True):
        d = Fraction(abs(float(start)))-Fraction(abs(float(stop)))
        r = sum(Fraction(float(v)) for v, y in zip(row, q.y, strict=True)
                if (y >= 0.) == (d >= 0))
        cost = sum(Fraction(float(v))*Fraction(abs(float(y)))
                   for v, y in zip(row, q.y, strict=True))
        capacity = Fraction(float(x))*r
        if cost == 0:
            total += capacity*abs(d)
        elif capacity and d:
            items.append((abs(d)/cost, capacity*cost))
    for reward, capacity in sorted(items, reverse=True):
        part = min(left, capacity)
        total += reward*part
        left -= part
        if not left:
            break
    return float(total)


def numerator(q, b, a, z):
    """Lower bound for the unnormalized high gain of a specified report."""
    q, b, a = promoted(q, b, a)
    z = float(z)
    gain = np.sum(q.costs(b)[1]-q.costs(a)[1])
    length = q.x @ abs(np.maximum(a, 0.)-np.maximum(b, 0.))
    penalty = jump_bound(q, b, a, z)
    return float(gain - 2.*np.sqrt(z*length) - penalty), penalty


def certify(q, b, upper, z):
    """Population procedure in the proof. Only an upper prevalence bound is used."""
    if (np.shape(b) != q.x.shape or not 0. < upper <= .125 or
            not np.isfinite(z) or z <= 0.):
        raise ValueError("Outside the theorem")
    q, b, _ = promoted(q, b, b)
    z = float(z)
    a, fallback = cr.tightened(q, b, z, "distance")
    if not fallback:
        low, _ = numerator(q, b, a, z)
        # Do not convert solver tolerances or roundoff into gains.
        actual = (q.costs(a)[0]-q.costs(b)[0]).sum()
        if low > 0. and actual <= -2.*np.sqrt(2.*z):
            return a, low/upper
    return b.copy(), 0.


def envelope(p, z, beta):
    if not 0. <= beta <= 1.:
        raise ValueError("Invalid envelope exponent")
    d = min(.5, np.sqrt(z)/(6.*p))
    def probs(sign):
        v, u = 2*p*(1.+sign), 2*p*(1.-sign)
        return [[v, u, 1.-4*p, 0.], [u, v, 1.-4*p, 0.], [0., 0., 0., 1.]]
    return ex.example([.25, .25, .5], [0., -d*d, -d, -1.], probs,
                      [-(d/2.)**beta, 0., 0.], [0., 0.], 0.)


def interval(p, z, kappa):
    if not 0. <= kappa <= 1. or (1.+kappa)*p > .125:
        raise ValueError("Invalid prevalence interval")
    eta = min(.5, z/2.)
    def probs(s):
        return [[1., 0., 0., 0.], [0., s, 1.-s, 0.], [0., 0., 0., 1.]]
    return ex.example([p, kappa*p, 1.-(1.+kappa)*p], [1., 0., -eta, -1.],
                      probs, [0., 0., 0.], [0., 0.], 0., points=(0., 1., 0.))


def cases(p, z):
    for beta in (0., .25, .5, .75, 1.):
        w = envelope(p, z, beta)
        yield "envelope", w, beta, 0., -w.b[0]
    for kappa in (.125, .5, 1.):
        if p*(1.+kappa) <= .125:
            yield "interval", interval(p, z, kappa), 1., kappa, kappa/(1.+kappa)
    w = price(p, z, 1./64)
    yield "room", w, 1., 0., w.regret
    w = ex.rare(p, z, "distance")
    yield "rare", w, 1., 0., 2.*w.regret


def verify(p, z, name, w, beta, kappa, difference):
    q, b = w.forecast, w.b
    upper = p*(1.+kappa)
    if np.any(abs(b) > np.sum(q.p*abs(q.y), axis=1)**beta+1.e-14):
        raise ArithmeticError("Baseline violates the envelope")
    a, bound = certify(q, b, upper, z)
    opt, targets, regret = cr.minimax(w.truth, b)
    np.testing.assert_allclose(targets, w.target, rtol=0., atol=TOL)
    np.testing.assert_allclose(regret, w.regret, rtol=0., atol=TOL)
    raw, jump = numerator(q, b, opt, z)
    lp = primal(q, b, opt, z)
    if abs(jump-lp) > TOL:
        raise ArithmeticError("Disagreement between primal and dual")
    gains, gaps, divergences = [], [], []
    for world, value in zip(w.truth, targets, strict=True):
        pi = world.prevalence()
        div = cr.divergence(world, q)["distance"]
        if (pi < p-1.e-14 or pi > upper+1.e-14 or div > z*(1.+1.e-9)+1.e-18
                or world.slack(b) < 1./64-TOL):
            raise ArithmeticError("Invalid example")
        ordinary, high = world.risk(b)
        if world.risk(a)[0] > ordinary+TOL or world.risk(a)[1]+bound > high+TOL:
            raise ArithmeticError("Invalid population bound")
        gaps.append(pi*(high-world.risk(opt)[1])-raw)
        gains.append(high-value)
        divergences.append(div)
    error = abs(abs(gains[0]-gains[1])-difference)
    if min(gaps) < -TOL or error > TOL:
        raise ArithmeticError("Gain mismatch")
    return dict(example=name, p=p, z=z, beta=beta, kappa=kappa, low=min(gains),
                high=max(gains), predicted_gap=difference, gap_error=error,
                common_regret=regret, max_divergence=max(divergences), certified=bound,
                minimum_slack=min(gaps), dual_error=abs(jump-lp))


def run():
    records = [verify(p, z, *case) for p in PREVALENCE for z in BUDGETS
               for case in cases(p, z)]
    frame = pd.DataFrame(records)
    DEST.mkdir(exist_ok=True, parents=True)
    frame.to_csv(DEST/"baseline.csv", index=False, float_format="%.17g")
    print(frame.groupby("example").agg(cases=("z", "size"), gap_error=("gap_error", "max"),
          dual_error=("dual_error", "max"), min_slack=("minimum_slack", "min"),
          positive=("certified", lambda x: int((x > 0.).sum()))))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
