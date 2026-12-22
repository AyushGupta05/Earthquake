"""Two-world lower bounds for constrained conditional MAE. Outcome laws only."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from experiments.constrained_regret import Law, SCORES


@dataclass(frozen=True)
class Example:
    truth: tuple
    forecast: Law
    b: np.ndarray
    target: np.ndarray
    regret: float


def example(x, y, generate, b, target, regret, points=(1., -1., 0.)):
    x, y = np.asarray(x, float), np.asarray(y, float)
    order = np.argsort(y)
    if np.any(np.diff(y[order]) <= 0.):
        raise ValueError("Duplicate support")
    def make(v):
        return Law(x, y[order], np.asarray(generate(v), float)[:, order])
    a, c, q = map(make, points)
    return Example((a, c), q, np.array(b, float), np.array(target, float), float(regret))


def rate(pi, z, score, margin=None):
    if score == "brier":
        return np.sqrt(z)/pi
    if score == "kl":
        return np.sqrt(z/pi)
    if score not in ("crps", "distance"):
        raise ValueError("Invalid score")
    unrestricted = z**.25/pi if score == "distance" else np.inf
    if margin is None:
        return min(1., unrestricted)
    c, alpha = margin
    if score == "crps":
        return c**(1./(2*alpha+1))*z**(alpha/(2*alpha+1))/pi
    return min(unrestricted, c**(3./(alpha+4))*z**((alpha+1)/(alpha+4))/pi)


def rare(pi, z, score):
    if not 0. < pi <= .125 or not z > 0. or score not in SCORES:
        raise ValueError("Invalid prevalence, score or budget")
    t = min(pi, (z/170.)**.25) if score == "distance" else pi
    u = t/2.
    if score == "brier":
        u = min(u, np.sqrt(z/2.))
    if score == "kl":
        u = min(u, np.sqrt(z*pi/2.))
    eta = min(t*t, z/u**2) if score == "crps" else t*t
    def probs(sign):
        return [[t, t+sign*u, 1.-2*t-sign*u, 0.], [0., t-sign*u, 1.-t+sign*u, 0.],
                [0., 4*pi-3*t, 1.-4*pi+3*t, 0.], [0., 0., 0., 1.]]
    return example([.25]*4, [1., 0., -eta, -1.], probs, [0.]*4,
                   np.array([t, t-u])/(4*pi), u/(8*pi))


def interior(pi, z, score, margin):
    c, alpha = margin
    if (not 0. < pi <= .125 or not z > 0. or score not in SCORES
            or not 0. < alpha <= 1. or c < 4.**alpha):
        raise ValueError("Invalid margin, prevalence, score or budget")
    t, d, lam, rho = pi, 1., 1., .25
    if score == "crps":
        t = min(pi, c**(1./(2*alpha+1))*z**(alpha/(2*alpha+1)))
        rho = (t/c)**(1./alpha)
    if score == "distance":
        # Solve min(t, C t^(alpha+1)) <= pi and the analogous fourth-power constraint.
        prevalence_limit = max(pi, (pi/c)**(1./(1.+alpha)))
        divergence_limit = max((z/20.)**.25, (z/(20.*c))**(1./(4.+alpha)))
        t = min(.125, prevalence_limit, divergence_limit)
        d, lam, rho = t, min(1., c*t**alpha), t*t
    u = t/2.
    if score == "brier":
        u = min(u, np.sqrt(z/2.))
    if score == "kl":
        u = min(u, np.sqrt(z*pi/2.))
    inside = 4.*pi-1.5*lam*t
    x = [lam/8., lam/8., .25, .75-lam/4.]
    def probs(sign):
        # Rest mass of A and B goes to -d. C and D use -1.
        out = np.array([[t, t+sign*u, t-sign*u, 1.-3*t, 0.],
                        [0., t-sign*u, t+sign*u, 1.-2*t, 0.],
                        [inside, 0., 0., 0., 1.-inside], [0., 0., 0., 0., 1.]])
        if d == 1.:
            out[:, 3] += out[:, 4]
            out = out[:, :4]
        return out
    y = [1., rho, -rho, -d] + ([-1.] if d != 1. else [])
    return example(x, y, probs, [rho, rho, 1., 0.],
                   lam*(1.-rho)*np.array([t, t-u])/(8*pi), lam*u*(1.-rho)/(16*pi))


def nearly_optimal(pi, z, g, margin=False):
    if not 0. < g <= 1./16 or not 0. < pi <= .125 or not z > 0.:
        raise ValueError("Invalid improvement budget")
    h = min(g/2., np.sqrt(z/22.))
    at = 1. if margin else 0.
    def probs(v):
        return [[.5+2*g, 0., .5-2*g-2*pi, 2*pi], [.5-2*v, .5+2*v, 0., 0.]]
    return example([.5, .5], [-1., -.5, -.25, at], probs, [-1., -1.],
                   1.+at-np.array([g, g+h])/(2*g), h/(2*g), points=(g, g+h, g))


def zero(pi, u, margin=False):
    if not 0. < pi <= .125 or not 0. < u <= .125:
        raise ValueError("Invalid prevalence or perturbation")
    def probs(v):
        a = .5-v
        b = pi*(.5+v)/(1.-pi)
        return [[1.-a, a], [1.-b, b]]
    distance = 2. if margin else 1.
    return example([pi, 1.-pi], [-1., distance-1.], probs, [-1., -1.],
                   distance*np.array([.5, 1.]), distance/2., points=(0., u, u))


def improvement(pi, eta):
    if not 0. < pi <= .125 or not 0. < eta < .25:
        raise ValueError("Invalid gain comparison")
    def probs(sign):
        return [[1.-pi*(1.+sign), pi*(1.+sign)], [1.-pi*(1.-sign), pi*(1.-sign)]]
    return example([.5, .5], [-eta, 0.], probs, [-1., 0.], [0., 0.], 0.)
