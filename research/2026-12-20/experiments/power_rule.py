"""P182. Simultaneous shrinkage of vector means using independent groups.

Rows are measured contributions and fixed predictions of their means. Use one
row per independent group. The residual bound must cover all possible values
conditional on the fixed inputs. Estimating it from the realized maximum can
invalidate the theory.
"""
import math

import numpy as np

from experiments.leave_out import omit


def parameters(a, eta):
    if not (.5 <= a and math.isfinite(a) and 0. < eta <= 1.):
        raise ValueError("Expected a finite power >= 1/2 and a budget in (0, 1]")
    beta = 2.*a-1.
    c = 13.*a/4.+.5+beta/a
    h0 = math.log(2048.)-math.log(eta)+4.*max(0., beta-1.)
    if not (math.isfinite(c) and math.isfinite(h0)):
        raise ValueError("Power too large")
    return beta, c, h0


def upper(s, a, eta):
    """Uncapped upper root at residual energy s, and the associated radius."""
    beta, _, h0 = parameters(a, eta)
    s = np.asarray(s, dtype=float)
    if not (np.isfinite(s).all() and (s >= 0.).all()):
        raise ValueError("Expected finite nonnegative energy")
    # log(1+u) <= log(4k) + u/(4k) when k >= 1.
    k = beta+1.
    u = 4.*(s+h0+k*math.log(4.*k))
    if not np.isfinite(u).all():
        raise ValueError("Initial root bound overflowed")
    for _ in range(20):
        g = h0+k*np.log1p(u)
        width = np.sqrt(u)*np.sqrt(2.*g)
        difference = u-s-width
        if np.all(np.abs(difference) <= 1.e-13*u):
            break
        u = u-difference/(1.-(g+k*(u/(1.+u)))/width)
    else:
        raise ArithmeticError("Root iteration did not converge")
    if (u < 2.*g*(1.-1.e-12)).any():
        raise ArithmeticError("Wrong branch of the scale equation")
    h = h0+beta*np.log1p(u)
    return u, np.sqrt(u)*np.sqrt(2.*h)+2.*h/3.


def weights(norm, energy, a, eta):
    """Compute the two single-weight versions and their budget-matched union."""
    norm, s = np.broadcast_arrays(np.asarray(norm, float), np.asarray(energy, float))
    if not (np.isfinite(norm).all() and (norm >= 0.).all()):
        raise ValueError("Expected a finite nonnegative norm")
    _, c, _ = parameters(a, eta)
    half = eta/2.
    if not half:
        raise ValueError("Too small to split this budget")
    u, r = upper(s, a, eta)
    single = ((norm-r-2.)/np.sqrt(u)).clip(0., 1.)
    u, r = upper(s, a, half)
    hard = ((norm-r-2.)/np.sqrt(u)).clip(0., 1.)
    soft = math.sqrt(half)*norm*np.exp(-a*np.log(c+s))
    smooth = np.minimum(1., soft)
    shared = np.minimum(1., soft/math.sqrt(2.))
    return dict(smooth=smooth, guard=single, combined=np.maximum(shared, hard),
                smooth_part=shared, guard_part=hard)


def limit(s, a, eta):
    """Pointwise bound on movement of the estimated sum, in residual units."""
    s = np.asarray(s, float)
    _, c, _ = parameters(a, eta)
    u, r = upper(s, a, eta/2.)
    t = c+s
    return (r+2.+np.sqrt(u)+5.*s/np.sqrt(u-3.)
            +math.sqrt(eta/4.)*s*np.exp(-a*np.log(t))+max(1., a)*s/t)


def estimate(measured, supplied, bound, a=1., eta=.25):
    """Return the estimated mean, one measured share per group, and movement limit."""
    y, h = np.asarray(measured, float), np.asarray(supplied, float)
    parameters(a, eta)
    if (y.ndim != 2 or not min(y.shape) or h.shape != y.shape
            or not np.isfinite(y).all() or not np.isfinite(h).all()
            or not math.isfinite(bound) or bound < 0.):
        raise ValueError("Expected matching matrices and a finite residual envelope")
    n = len(y)
    if bound == 0.:
        if not np.array_equal(y, h):
            raise ValueError("Residual exceeds bound")
        return h.mean(0), np.zeros(n), 0.
    x = (y-h)/bound
    q = np.einsum("ij,ij->i", x, x)
    if not (q <= 1.+1.e-12).all():
        raise ValueError("Residual exceeds bound")
    w = weights(np.linalg.norm(omit(x), axis=1), omit(q), a, eta)["combined"]
    answer = h.mean(0) + (bound/n)*np.einsum("i,ij->j", w, x)
    return answer, w, float((bound/n)*limit(q.sum(), a, eta))
