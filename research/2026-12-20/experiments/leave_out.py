"""P175-177. Estimate sums using all OTHER independent calibration groups.

Rows of y and h already include their weight. The formulas here estimate the
sum, equivalent to multiplying the average and the bounds in the theory by n.
"""
import math

import numpy as np
from scipy.special import logsumexp

from experiments.predictable import norms

RIDGE = 17./8.
ALPHAS = {"product": .25, "eighth": .125, "three": .375}
RULES = ("main", "small", "big", "unregularized", "two", "unadjusted", "current",
         "middle", "menu", "group", "guard", "hybrid", *ALPHAS, "initial")


def omit(a):
    """Exclusive sums, avoiding cancellation when one term dominates the rest."""
    a = np.asarray(a, dtype=float)
    if a.ndim not in (1, 2) or not len(a):
        raise ValueError("Expected one row or number per group")
    out = np.zeros_like(a)
    np.cumsum(a[:-1], axis=0, out=out[1:])
    out[-2::-1] += np.cumsum(a[:0:-1], axis=0)
    return out


def price(alpha):
    if not 0. < alpha < .5:
        raise ValueError("The power must lie strictly between zero and one half")
    return math.exp(-2.*alpha)/(1.-2.*alpha)


def log_products(factors):
    """Log of each leave-one-out product, including actual zeros."""
    f = np.asarray(factors, float)
    if f.ndim != 2 or not min(f.shape) or not np.isfinite(f).all() or (f < 0.).any():
        raise ValueError("Test factors must be nonnegative and finite")
    logs = np.zeros_like(f)
    np.log(f, out=logs, where=f > 0.)
    ans = omit(logs)
    if np.any(f == 0.):
        ans[omit(f == 0.) > 0.] = -np.inf
    return ans


def evidence(logs, alpha=.25, eta=.25):
    """Uniform mixture over factors. Take the root mean square after powering."""
    x = np.asarray(logs, float)
    if (x.ndim != 2 or not min(x.shape) or np.isnan(x).any() or np.isposinf(x).any()
            or not 0. < eta <= 1.):
        raise ValueError("Missing log products or invalid budget")
    z = logsumexp(2.*alpha*x, axis=1)-math.log(x.shape[1])
    return np.exp(np.minimum(0., .5*(z+math.log(eta)-math.log(price(alpha)))))


def ratio(num, den):
    """Clipped nonnegative ratio, with zero over zero equal to zero."""
    return np.minimum(1., np.divide(num, den, out=(num > 0.).astype(float), where=den > 0.))


def radius(s, eta):
    """P176 uncapped upper root, obtained by Newton steps on the increasing part."""
    s = np.asarray(s, float)
    if not 0. < eta <= 1. or not np.isfinite(s).all() or (s < 0.).any():
        raise ValueError("Invalid cumulative moment or covariance budget")
    h0 = math.log(2048.)-math.log(eta)
    u = 4.*(s+h0+12.)
    for _ in range(12):
        g = h0+2.*np.log1p(u)
        scale = np.sqrt(2.*u*g)
        error = u-s-scale
        if (np.abs(error) <= 2.e-13*u).all():
            break
        u = u-error/(1.-(g+2.*u/(1.+u))/scale)
    else:
        raise ArithmeticError("Upper scale did not converge")
    h = h0+np.log1p(u)
    return u, np.sqrt(2.*u*h)+2.*h/3.


def guarded(z, s, model_energy, eta):
    u, r = radius(s, eta)
    return np.maximum((z-r-2.)/np.sqrt(u), (model_energy-u-2.)/u).clip(0., 1.)


def coefficients(y, h, envelope, estimates, log_e):
    """Compute all measured shares, one per group, given fixed summaries."""
    y, h, a, v = (np.asarray(x, float) for x in (y, h, envelope, estimates))
    if (y.ndim != 2 or not min(y.shape) or h.shape != y.shape or a.shape != (len(y),)
            or v.shape != (2,) or (v < 0.).any() or (a < 0.).any()
            or np.shape(log_e)[:1] != (len(y),)
            or any(not np.isfinite(x).all() for x in (y, h, a, v))):
        raise ValueError("Misaligned group design or invalid variance input")
    if np.any(np.maximum(norms(y), norms(h)) > a+2.e-10*(1.+a)):
        raise ValueError("The group envelope was exceeded")
    gap = y-h
    b = a+norms(h)
    z = norms(omit(gap))
    r = omit(np.einsum("ij,ij->i", gap, gap))

    def smooth(eta=.25, ridge=RIDGE, bound=b.max(), divisor=2.):
        return ratio(math.sqrt(eta/divisor)*z, np.sqrt(r+ridge*bound**2))

    s = omit(np.einsum("ij,ij->i", y, y))
    amax = a.max() or 1.
    energy = np.einsum("ij,ij->", h, h)/amax**2

    def guard(eta):
        return guarded(z/amax, s/amax**2, energy, eta)

    shared = math.sqrt(.125)*norms(gap.sum(0))
    denominator = math.sqrt(np.einsum("ij,ij->", gap, gap)+RIDGE*b.max()**2)
    current = min(1., shared/denominator) if denominator else float(shared > 0.)
    shares = dict(main=smooth(), small=smooth(.0625), big=smooth(1.),
                  unregularized=smooth(ridge=0.), two=smooth(ridge=2.),
                  unadjusted=smooth(divisor=1.), current=np.full(len(y), current),
                  middle=smooth(bound=np.median(b)), menu=ratio(z*math.sqrt(.125), np.sqrt(v[0])),
                  group=ratio(z*math.sqrt(.125), np.sqrt(v[1])), guard=guard(1.),
                  hybrid=np.maximum(guard(.125), smooth(.125)),
                  initial=np.full(len(y), math.sqrt(.25/price(.25))))
    shares.update({key:evidence(log_e, power) for key, power in ALPHAS.items()})
    matrix = np.stack([shares[k] for k in RULES])
    if matrix.shape != (len(RULES), len(y)) or not np.all((matrix >= 0.) & (matrix <= 1.)):
        raise ArithmeticError("Out-of-range measured shares")
    return shares


def estimate(y, h, envelope, variance, log_e):
    weights = coefficients(y, h, envelope, variance, log_e)
    y, h = np.asarray(y, float), np.asarray(h, float)
    gap = y-h
    stats, result = {}, {}
    model = h.sum(0)
    for name, share in weights.items():
        result[name] = model+np.einsum("i,ij->j", share, gap)
        stats[name+"_share"] = share.mean()
        stats[name+"_full"] = (share == 1.).mean()
    b = np.max(envelope+norms(h))
    residual = np.einsum("ij,ij->", gap, gap)
    s = residual+RIDGE*b*b
    k = math.sqrt(.125)
    limit = math.sqrt(s)/(4.*k)+(k*residual/math.sqrt(s)+b*residual/s if s else 0.)
    movement = norms(result["main"]-y.sum(0))
    if movement > limit+1.e-10*(1.+limit) or not np.isfinite(list(result.values())).all():
        raise ArithmeticError("Movement bound or stability check failed")
    return result, dict(residual=residual, b=b, limit=limit, movement=movement,
                        discrepancy=norms(gap.sum(0)), **stats)
