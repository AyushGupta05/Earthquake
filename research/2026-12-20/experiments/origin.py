"""P162–163. Adjust an unmarked path subject to exact sum and per-position limits."""
from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class Projection:
    values: np.ndarray
    center: np.ndarray
    weights: np.ndarray
    objective: float
    lower: float
    iterations: int

    @property
    def gap(self):
        return self.objective-self.lower


def _norm(x):
    return np.sqrt(np.einsum("ij,ij->i", x, x))


def _alpha(d, r):
    # Avoid 0/0, including points fixed by a zero radius.
    return np.divide(r, d, out=(r > 0.).astype(float), where=(d > r))


def _line(x, r, c, step):
    """Exact directional search when the reweighted mean advances very slowly."""
    length = np.linalg.norm(step)
    if length == 0.:
        return c
    direction = step/length
    dot = np.einsum("ij,j->i", x-c, direction)
    lo, hi = 0., dot.max()
    for _ in range(44):
        t = .5*(lo+hi)
        d = _norm(x-(c+t*direction))
        if np.sum(_alpha(d, r)*(dot-t)) > 0.:
            lo = t
        else:
            hi = t
    return c+(.5*(lo+hi))*direction


def adjust(path, radius, *, tolerance=2.e-12, maximum=512):
    """Minimize trace of covariance with a movement limit at every position.

    The unmarked path has shape (length, features). Radii can be scalars or
    vectors of length 'length'. The gap is in squared input units. Use the
    row at the random origin as the estimate, not the center.
    """
    y = np.asarray(path, float)
    if (y.ndim != 2 or not y.size or not np.isfinite(y).all()
            or not np.isfinite(tolerance) or tolerance <= 0.
            or not isinstance(maximum, Integral) or maximum < 1):
        raise ValueError("Expected a finite, nonempty path and positive tolerances")
    r = np.broadcast_to(np.asarray(radius, float), (len(y),))
    if np.isnan(r).any() or np.any(r < 0.):
        raise ValueError("Movement limits must be nonnegative")
    # Translate before scaling. Constant columns in a path should stay constant.
    offset = y-y[0]
    mean = offset.mean(0)
    x = offset-mean
    scale = np.max(np.abs(x))
    if scale == 0.:
        return Projection(y.copy(), y[0].copy(), (r > 0.).astype(float), 0., 0., 0)
    if not np.isfinite(scale) or not np.sqrt(np.finfo(float).tiny) <= scale <= np.sqrt(np.finfo(float).max/(4.*y.shape[1])):
        raise ValueError("Rescale the path before computing squared distances")
    x /= scale
    # Feasible trial values and the optimum lie in the convex hull. A wider
    # radius than its diameter can be relaxed to infinity.
    cap = 2.*np.sqrt(y.shape[1])
    r = np.divide(r, scale, out=np.full(len(y), np.inf), where=r <= scale*cap)
    baseline = np.einsum("ij,ij", x, x)/len(y)
    c = np.zeros(y.shape[1])
    scale2 = scale*scale
    for iteration in range(1, maximum+1):
        d = _norm(x-c)
        alpha = _alpha(d, r)
        mass = alpha.sum()
        new = np.einsum("i,ij->j", alpha, x)/mass if mass > 0. else c
        distance = alpha*_norm(x-new)
        mask = distance > r
        if mask.any():
            alpha *= np.min(r[mask]/distance[mask])
        # These trial weights and their own center give a feasible table
        # before convergence. Compute its dual certificate at the old center.
        move = alpha[:, None]*(x-new)
        trial = x-move
        upper = np.einsum("ij,ij", trial, trial)/len(y)
        lower = max(0., np.mean(np.maximum(0., d-r)**2) - np.sum(c*c))
        if lower > upper+2.e-13*baseline:
            raise ArithmeticError("Invalid projection certificate")
        if upper-lower <= tolerance*baseline:
            values = y-scale*move
            return Projection(values, y[0]+(mean+scale*new), alpha,
                              float(upper*scale2), float(min(upper, lower)*scale2), iteration)
        # A flat interval in the scalar Huber objective or nearly collinear
        # points can yield arbitrarily slow fixed-point convergence.
        if iteration % 12 == 0 or y.shape[1] == 1:
            c = _line(x, r, c, new-c)
        else:
            c = new
    raise ArithmeticError("No certified movement-limited projection")


def _inputs(n, a, budget):
    if (not isinstance(n, Integral) or n < 1 or a < 0. or not np.isfinite(a)
            or not isinstance(budget, Integral) or budget < 1):
        raise ValueError("Use a positive sample count, positive budget and finite bound")


def count_radius(count, n, a, budget):
    """P162, with a cap on the precision demand at most the path length."""
    _inputs(n, a, budget)
    count = np.asarray(count)
    if count.dtype.kind not in "iu" or np.any(count < 0) or np.any(count > n):
        raise ValueError("Invalid high-label count")
    count = count.astype(float)
    return (a/n)*np.sqrt(count)*(1.+np.sqrt(2.*np.log(np.minimum(1.+count, budget))))


def bound_scale(s, n, b, budget):
    """P163 one-sided confidence bound, vectorized over unmarked positions."""
    _inputs(n, 1., budget)
    s = np.asarray(s, float)
    if np.any(s < 0.) or not np.isfinite(s).all() or b <= 0. or not np.isfinite(b):
        raise ValueError("Invalid empirical scale or summand bound")
    lo = np.minimum(s, float(n))
    if budget == 1:
        return lo
    hi = np.full_like(s, float(n))
    for _ in range(54):
        mid = .5*(lo+hi)
        h = np.log(np.minimum(1.+mid, budget))
        accept = mid-2.*np.sqrt(b*mid*h) <= s
        lo, hi = np.where(accept, mid, lo), np.where(accept, hi, mid)
    # Round toward the conservative endpoint.
    return hi


def adaptive_radius(s, n, a, budget, centered=False):
    """Input s is in units of squared norm divided by a squared, summed over n.

    For centered=True the required sum is n/(n-1) times the centered sum.
    For centered=False it is the sum of uncentered squared norms.
    """
    _inputs(n, a, budget)
    if centered and n < 2:
        raise ValueError("Centered variation needs at least two observations")
    b = 2.*n/(n//2) if centered else 1.
    u = bound_scale(s, n, b, budget)
    h = np.log(np.minimum(1.+u, budget))
    return (a/n)*(np.sqrt(2.*u*h)+(4./3.)*h)


def serial(observed, position, length, step, reverse=None):
    """Use fresh independent randomness on every call of step/reverse.

    The caller supplies an independent uniform position for the observation.
    Transition functions must return a new object without mutating the input.
    A missing reverse assumes the supplied kernel is reversible.
    """
    if (not isinstance(length, Integral) or not isinstance(position, Integral)
            or not 0 <= position < length):
        raise ValueError("Position outside path")
    backward = step if reverse is None else reverse
    path = [None]*length
    path[position] = observed
    for j in range(position-1, -1, -1):
        path[j] = backward(path[j+1])
    for j in range(position+1, length):
        path[j] = step(path[j-1])
    return path
