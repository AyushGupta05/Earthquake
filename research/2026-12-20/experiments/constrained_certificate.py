"""Population gain certificate for finite laws and independent checks of its obstructions."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import constrained_examples as ex, constrained_regret as cr
from experiments.constrained_checks import BUDGETS, MARGINS, PREVALENCE, TOL


def scales(z, margin):
    c, alpha = margin
    if not 0. < alpha <= 1. or c < 4.**alpha:
        raise ValueError("Outside the stated class")
    r = c**(1./(2*alpha+1))*z**(alpha/(2*alpha+1))
    s = c**((alpha+2)/(3*alpha+2))*z**(2*alpha/(3*alpha+2))
    return r, s


def uniform(mode, pi, z, margin=None):
    if (not 0. < pi <= .125 or not np.isfinite(z) or z < 0. or mode not in cr.SCORES):
        raise ValueError("Invalid score information")
    if z == 0.:
        return 0.
    if z >= 1.:
        return np.inf
    e = np.sqrt(2.*z)
    if mode == "kl":
        return e/np.sqrt(pi)
    if mode == "brier":
        return (e+np.sqrt(z))/pi
    if margin is None:
        return np.inf
    r, s = scales(z, margin)
    return (e+(2*r if mode == "crps" else min(2*r, 70*s)))/pi


def certify(q, b, pi, mode, z, margin=None):
    """No estimated score budget is inferred from observations here."""
    u = uniform(mode, pi, z, margin)
    if not np.isfinite(u) or (mode == "kl" and q.prevalence() == 0.):
        return b.copy(), 0.
    fit = cr.linear([q], b, [-2.*np.sqrt(2.*z)], [0.])
    if fit is not None:
        a = fit[0]
        normalizer = q.prevalence() if mode == "kl" else pi
        gain = np.sum(q.costs(b)[1]-q.costs(a)[1])/normalizer
        # Numerical LP recovery is used only to cross-check the population proof.
        if gain > 2*u:
            return a, float(gain-2*u)
    return b.copy(), 0.


def price(pi, z, g):
    h = min(g/2., np.sqrt(z/6.))
    def probs(delta):
        return [[.5+t, .5-t-pi, pi] for t in (2*g, 2*g+delta)]
    gain = h/(8.*(2.*g+h))
    return ex.example([.5, .5], [-1., -.25, 1.], probs, [-.5, -.5],
                      [1.5, 1.5-gain], gain, points=(0., h, 0.))


def interior(pi, z, margin):
    c, alpha = margin
    r, s = scales(z/4., margin)
    a = min(pi, r, s)
    rho = (a/c)**(1./alpha)
    d = np.sqrt(rho)
    lam = min(1., np.sqrt(c*a))
    t = a/lam
    def probs(sign):
        l, v = t*(.5+.5*sign), t*(.5-.5*sign)
        return [[0., l, v, 1.-t, 0.], [0., v, l, 1.-t, 0.],
                [4*pi-a/2., 0., 0., 0., 1.-4*pi+a/2.], [0., 0., 0., 0., 1.]]
    return ex.example([lam/8., lam/8., .25, .75-lam/4.], [1., rho, -rho, -d, -1.],
                      probs, [-1., rho, 1., 0.], [0., 0.], 0.)


def cases(pi, z, mode, margin):
    if mode in ("distance", "crps") and margin is None:
        w = ex.improvement(pi, z/100.)
        amount = 1.
    elif mode == "distance":
        w = interior(pi, z, margin)
        amount = min(pi, *scales(z/4., margin))*(1.+w.b[1])/(8*pi)
    else:
        w = ex.rare(pi, z, mode) if margin is None else ex.interior(pi, z, mode, margin)
        amount = 2.*w.regret
    yield "prevalence", w, amount
    g = 1./64
    h = min(g/2., np.sqrt(z/6.))
    yield "slack", price(pi, z, g), h/(8.*(2.*g+h))


def validate(pi, z, mode, margin, case, w, amount):
    gains = []
    report, bound = certify(w.forecast, w.b, pi, mode, z, margin)
    maximum = 0.
    for i, p in enumerate(w.truth):
        div = cr.divergence(p, w.forecast)[mode]
        if div > z*(1.+1.e-9)+1.e-18 or p.slack(w.b) < 1./64-TOL:
            raise ArithmeticError("Invalid tolerance or ordinary room")
        maximum = max(maximum, div)
        if margin is not None and p.margin(margin[1]) > margin[0]+TOL:
            raise ArithmeticError("Margin violated")
        np.testing.assert_allclose([p.prevalence(), w.forecast.prevalence()], pi, atol=1.e-14, rtol=0.)
        opt = cr.oracle(p, w.b)[1]
        np.testing.assert_allclose(opt, w.target[i], atol=TOL, rtol=0.)
        baseline, high = p.risk(w.b)
        gains.append(high-opt)
        a, h = p.risk(report)
        if a > baseline+TOL or h > high-bound+TOL:
            raise ArithmeticError("Invalid certificate in a paired law")
    mismatch = max(abs(min(gains)), abs(max(gains)-amount))
    if mismatch > TOL or bound > TOL:
        raise ArithmeticError(f"Unexpected gain separation {gains} vs {amount}")
    return dict(case=case, pi=pi, z=z, score=mode, C=margin[0] if margin else np.nan,
                alpha=margin[1] if margin else np.nan, deployment=maximum,
                low=min(gains), high=max(gains), expected=amount, error=mismatch, certified=bound)


def positive(pi, z, mode):
    """A separate feasible example. Every high outcome comes from the first input."""
    x = np.array([pi, 1.-pi])
    q = cr.Law(x, np.array([-1., 1.]), np.array([[0., 1.], [1., 0.]]))
    b = np.zeros(len(x))
    a, bound = certify(q, b, pi, mode, z, (4., 1.))
    gain = q.risk(b)[1]-q.risk(a)[1]
    if q.risk(a)[0] > q.risk(b)[0]+TOL or gain < bound-TOL:
        raise ArithmeticError("Failed positive example")
    return dict(pi=pi, score=mode, z=z, available=1., achieved=gain, certified=bound)


def run():
    rows, gains = [], []
    for pi in PREVALENCE:
        for z in BUDGETS:
            for score in cr.SCORES:
                gains.append(positive(pi, z, score))
                for margin in MARGINS:
                    for item in cases(pi, z, score, margin):
                        rows.append(validate(pi, z, score, margin, *item))
    destination = Path("results/constrained")
    destination.mkdir(parents=True, exist_ok=True)
    for name, records in (("gain", rows), ("positive", gains)):
        a = pd.DataFrame(records)
        a.to_csv(destination/(name+".csv"), index=False, float_format="%.17g")
        print(name, len(a), "positive", int((a.certified > 0.).sum()),
              "max mismatch", a.error.max() if name == "gain" else None)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
