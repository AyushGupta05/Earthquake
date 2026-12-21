"""P110. Exact worst deterioration on high labels when a priority order transfers."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import isotonic_regression

from experiments.rank_curve import Curve, validate_levels


def vectors(mass, target):
    w, h = np.asarray(mass, float), np.asarray(target, float)
    if (w.ndim != 1 or not w.size or w.shape != h.shape or
            not np.isfinite([w, h]).all() or w.min() <= 0. or h.min() < 0. or
            not np.isfinite([w.sum(), h.sum()]).all()):
        raise ValueError("Positive design weights and nonnegative target weights required")
    q = h/w
    if not np.isfinite(q).all():
        raise ValueError("Target weights too large relative to the design")
    return w, h, q


@dataclass(frozen=True)
class Envelope:
    worst: np.ndarray
    rates: np.ndarray
    witness: np.ndarray
    area: float
    quantiles: np.ndarray
    norm: np.ndarray
    energy: float


def check_loss(y, x, alpha, mass):
    """Weighted asymmetric absolute loss, y can be broadcast across budgets."""
    return np.sum(mass*(alpha*np.maximum(y-x, 0.)+(1.-alpha)*np.maximum(x-y, 0.)), axis=-1)


def chain_quantiles(w, q, levels):
    """Recover a minimizing opposite-direction fit from projected cost CDFs."""
    n = len(w)
    x, _, proj, area = Curve(np.arange(n), w, q).projection()
    # Lower projected cost quantiles decrease along the chain.
    z = np.empty((len(levels), n))
    for i in range(n):
        idx = np.searchsorted(np.clip(proj[:, i], 0., 1.), levels)
        z[:, i] = x[np.minimum(idx, len(x)-1)]
    return z, area


def envelope(mass, target, levels):
    """Group order is highest priority first. target is high movement, not a probability."""
    w, h, q = vectors(mass, target)
    a = validate_levels(levels)
    curve = Curve(np.arange(len(w)), w, q)
    worst = curve.solve(a)
    loss = a*h.sum()-worst.loss
    residual = a[:, None]-worst.fraction
    direct = np.sum(residual*h, axis=1)
    z, area = chain_quantiles(w, q, a)
    dual = check_loss(q, z, a[:, None], w)
    fit = isotonic_regression(q, weights=w, increasing=False).x
    norm = np.sqrt(np.sum(w*(q-fit)**2)*w.sum()*a*(1.-a))
    tol = 1.e-8*max(1., h.sum(), w.sum()*q.max())
    if (np.any(np.diff(z, axis=1) > 0.) or np.any(np.diff(z, axis=0) < 0.)
            or np.max(abs(loss-direct)) > tol or np.max(abs(dual-loss)) > tol or
            np.max(loss-norm) > tol or np.min(loss) < -tol):
        raise ArithmeticError("A transfer identity failed")
    return Envelope(np.maximum(0., loss), q, worst.fraction, area, z, norm,
                    float(np.sum(w*(q-fit)**2)))


def cluster_band(n, bound, delta, methods=1, deadlines=1):
    """Simultaneous one-sided radii over each *entire* prespecified nested path."""
    if (any(not isinstance(k, (int, np.integer)) or isinstance(k, bool)
            or k < 1 for k in (n, methods, deadlines)) or
            not 0. < delta < 1. or not np.isfinite(bound) or bound < 0.):
        raise ValueError("Require independent clusters, finite range, and valid confidence")
    radius = bound*np.sqrt((1.+np.log(3.)+np.log(float(methods))+
                            np.log(float(deadlines))-np.log(delta))/(2.*n))
    return dict(high=radius, all_records=2.*radius)


def paired_cdfs(t, a, h):
    """Monotone pieces of normalized excess MAE, for increasing t and a."""
    return np.maximum(t-h, 0.)+np.minimum(a, h), np.maximum(a-h, 0.)+np.minimum(t, h)
