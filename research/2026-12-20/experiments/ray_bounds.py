"""P113. Thresholds for transferring a common correction to the unseen half.

The population is fixed. The public entry point thresholds() assumes one fair
independent inclusion coin per group, conditional on the entire fixed array.
Returns one-sided bounds in units of total, unaveraged per-step gain.
"""
from dataclasses import dataclass
from math import fsum, log, pi, sqrt

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ndtr


@dataclass(frozen=True)
class Limits:
    total: float
    effective: float
    active: int
    necessary: float
    deterministic: float
    subgaussian: float
    cosh: float
    cubic: float

    @property
    def threshold(self):
        return min(self.deterministic, self.subgaussian, self.cosh, self.cubic)


def normal_cubic(z):
    """Upper estimate of E[(Z-z)_+^3] for standard normal Z.

    Above five, bound the tail integral by dropping exp(-u^2/2) after
    shifting u = Z-z. Values at extremely small tails may underflow.
    """
    z = np.asarray(z, dtype=float)
    x = np.clip(z, -1.e50, 5.)
    density = np.exp(-.5*x*x)/sqrt(2.*pi)
    y = np.maximum(z, 5.)
    tail = 6.*np.exp(-.5*np.minimum(y, 40.)**2)/sqrt(2.*pi)*(1./y)**4
    ordinary = (x*x+2.)*density-(x*x*x+3.*x)*ndtr(-x)
    return np.where(z > 5., tail, (1.+1.e-8)*np.maximum(0., ordinary))


def cubic_bound(d, prob, head):
    """Optimize positive-part moment domination in L2 units."""
    atoms = np.zeros(1)
    for x in d[:head]:
        atoms = np.concatenate([atoms-x, atoms+x])
    var = float((d[head:]**2).sum())

    def estimate(z):
        if var < 1.e-14:
            # Protect against division by very small Gaussian scale.
            u = atoms + float(d[head:].sum())
            moment = np.maximum(u-z, 0.)**3
        else:
            moment = var**1.5*normal_cubic((z-atoms)/sqrt(var))
        return z+np.cbrt(float(np.mean(moment))/prob)

    # Any fixed z is valid. Searching over deterministic bounds costs no level.
    b = sqrt(-2.*log(prob))
    opt = minimize_scalar(estimate, bounds=(-2., b), method="bounded")
    return min(estimate(-2.), estimate(b), estimate(0.), float(opt.fun))


def cosh_bound(d, prob):
    """Evaluate the exact product MGF at a fixed grid of positive arguments."""
    z = -log(prob)
    t = sqrt(2.*z)
    limit = t
    for mult in (1., 1.125, 1.25, 1.5, 1.875, 2.5, 4., 8., 16., 32.):
        lam = mult*t
        # log cosh(x) = log1p(2 sinh(x/2)^2), stable for small x.
        terms = np.log1p(2.*np.sinh(.5*lam*d)**2)
        limit = min(limit, (z+float(terms.sum()))/lam)
    return limit


def necessary(d, prob):
    """Converse from k positive clusters and m-k negative ones. d sorted descending."""
    value = 0.
    for k in range(1, min(len(d), int(-log(prob, 2))+2)):
        if 2.**(-k)*(1.-2.**(k-len(d))) > prob:
            value = fsum(d[:k])
    return value


def thresholds(exposure, prob, head=9):
    """Compute conservative cutoffs from the unlabelled movement in each group.

    Strictly exceed a cutoff to approve. The floating guard here and in the
    selector is for reproducibility. These are not interval arithmetic proofs.
    """
    d = np.asarray(exposure, dtype=float)
    if d.ndim != 1 or not np.isfinite(d).all() or (d < 0.).any():
        raise ValueError("Expected finite nonnegative group exposures")
    if not (1.e-12 <= prob < .5) or not isinstance(head, int) or not (0 <= head <= 16):
        raise ValueError("Unsupported error probability or head size")
    d = np.sort(d[d > 0.])[::-1]
    if not len(d):
        return Limits(0., 0., 0, 0., 0., 0., 0., 0.)
    total = fsum(d)
    norm = d[0]*sqrt(float(np.sum((d/d[0])**2)))
    b = d/norm
    pad = 1.e-10*total
    return Limits(total, (total/norm)**2, len(d), necessary(d, prob),
                  min(total, fsum(d[:-1])+pad) if len(d) > 1 else 0.,
                  sqrt(-2.*log(prob))*norm+pad, cosh_bound(b, prob)*norm+pad,
                  cubic_bound(b, prob, head)*norm+pad)


def anchor(curves, exposure, cutoff):
    """Construct a single witness for an arbitrary finite nonincreasing path.

    Also works for jumps and zero exposures. Used to check the proof on
    enumerated examples. The witness can depend on all the fixed labels,
    so this is never part of decision making.
    """
    x = np.asarray(curves, dtype=float)
    d = np.asarray(exposure, dtype=float)
    if (x.ndim != 2 or len(x) == 0 or x.shape[1:] != d.shape
            or not np.isfinite(x).all() or not np.isfinite(d).all()
            or not 0. <= cutoff <= d.sum() or (np.abs(x) > d).any()
            or (np.diff(x, axis=0) > 0.).any()):
        raise ValueError("Infeasible gain path or threshold")
    k = int(np.count_nonzero(x.sum(axis=1) >= cutoff))
    upper, lower = (x[k-1] if k else d), (x[k] if k < len(x) else -d)
    # Fill the gap in order. Integer inputs and thresholds stay integral.
    room = upper-lower
    gap = cutoff-float(lower.sum())
    used = np.minimum(gap, np.cumsum(room))
    return lower+np.diff(used, prepend=0.)
