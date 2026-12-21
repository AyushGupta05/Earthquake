"""P118. Bracket the best joint MAE comparison with any fixed convex blend.

The alternative can see all labels. It may use a separate simplex and additive
shift in each stratum. A feasible forecast is an upper witness. Weighted sums
of supports give a lower witness even if the LP dual has numerical errors.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


@dataclass(frozen=True)
class Bracket:
    lower: float
    upper: float
    deltas: np.ndarray
    blend: np.ndarray
    price: np.ndarray
    iterations: int
    tolerance: float
    supports: tuple

    @property
    def status(self):
        if self.lower > 1.e-7:
            return "separated"
        if self.upper < -1.e-7:
            return "beaten"
        return "inconclusive"


def normalized(w):
    """Project nonnegative masses onto a simplex by radial normalization."""
    w = np.maximum(0., w)
    total = w.sum(axis=-1, keepdims=True)
    return np.divide(w, total, out=np.full_like(w, 1./w.shape[-1]), where=total > 0.)


def populations(y, t, weights, low=False, events=None):
    y, w = np.asarray(y, float), np.asarray(weights, float)
    if (y.ndim != 1 or y.shape != w.shape or not np.isfinite(t)
            or not np.isfinite(y).all() or not np.isfinite(w).all() or (w < 0.).any()):
        raise ValueError("Invalid labels or weights")
    high = y >= t
    masks = (np.logical_not(high) if low else np.ones_like(high), high)
    z = np.stack([w*mask for mask in masks])
    if events is not None:
        e = np.asarray(events)
        if e.shape != y.shape or e.dtype.kind not in "iu":
            raise ValueError("Invalid event identifiers")
        _, index = np.unique(e, return_inverse=True)
        for row in z:
            volume = np.bincount(index, weights=row)[index]
            np.divide(row, volume, where=volume > 0., out=row)
    total = z.sum(axis=1, keepdims=True)
    if not np.isfinite(total).all() or (total <= 0.).any():
        raise ValueError("Empty comparison population")
    return (z/total).T


class Sample:
    def __init__(self, residual, baseline, weights, offset):
        self.a = np.ascontiguousarray(residual.T)
        self.w = np.ascontiguousarray(weights.T)
        self.base = (baseline*self.w).sum(axis=1)
        # A larger intercept than this bound can always move inward, improving
        # every error. The alternative therefore includes unrestricted shifts.
        self.bound = float(np.abs(residual).max()) if offset else 0.

    def support(self, theta):
        with np.errstate(all="ignore"):
            score = theta[:-1]@self.a+theta[-1]
            signs = self.w*np.sign(score)
            grad = np.column_stack([signs@self.a.T, signs.sum(axis=1)])
        value = (self.w*np.abs(score)).sum(axis=1)-self.base
        if not np.isfinite(grad).all() or not np.isfinite(value).all():
            raise ArithmeticError("Invalid MAE or support")
        return value, grad


def master(cuts, base, bounds):
    """Lower model. Variables per group are mixture, shift and two epigraphs."""
    n, groups, classes, terms = cuts.shape
    width = terms+classes
    total = groups*width+1
    origin = np.arange(groups)*width
    z = (origin[:, None]+terms+np.arange(classes)).ravel()
    c = np.zeros(total)
    c[-1] = 1.
    eq = np.zeros((groups, total))
    eq[np.arange(groups)[:, None], origin[:, None]+np.arange(terms-1)] = 1.
    limits = []
    for b in bounds:
        limits.extend([(0., 1.)]*(terms-1)+[(-b, b)]+[(None, None)]*classes)
    limits.append((None, None))
    ids = np.arange(n*groups*classes).reshape(n, groups, classes)
    ids2 = np.tile(np.arange(classes), groups)+ids.size
    data = np.concatenate([cuts.ravel(), -np.ones(ids.size), np.ones(len(z)), -np.ones(classes)])
    row = np.concatenate([np.repeat(ids.ravel(), terms), ids.ravel(), ids2,
                          ids.size+np.arange(classes)])
    col = np.concatenate([np.tile(np.repeat(origin[:, None]+np.arange(terms), classes,
                                           axis=0).ravel(), n),
                          np.tile(z, n), z, np.full(classes, total-1)])
    mat = coo_matrix((data, (row, col)), shape=(ids.size+classes, total)).tocsr()
    rhs = np.concatenate([np.tile(base.ravel(), n), np.zeros(classes)])
    options = dict(primal_feasibility_tolerance=1.e-9, dual_feasibility_tolerance=1.e-9)
    fit = linprog(c, A_ub=mat, b_ub=rhs, A_eq=eq, b_eq=np.ones(groups),
                  bounds=limits, method="highs-ds", options=options)
    if not fit.success:
        raise ArithmeticError(fit.message)
    theta = fit.x[:-1].reshape(groups, width)[:, :terms].copy()
    theta[:, :-1] = normalized(theta[:, :-1])
    theta[:, -1] = np.clip(theta[:, -1], -bounds, bounds)
    price = normalized(-fit.ineqlin.marginals[-classes:])
    # Form an actual convex combination of cut supports for each class,
    # taking arbitrary mixtures for classes that received zero LP weight.
    mass = -fit.ineqlin.marginals[:-classes].reshape(n, groups, classes)
    factors = normalized(np.moveaxis(mass, 0, -1))
    avg = np.einsum("gcn,ngct->gct", factors, cuts)
    g = (avg*price[None, :, None]).sum(axis=1)
    lower = (np.min(g[:, :-1], axis=1)-bounds*np.abs(g[:, -1])).sum()
    lower -= float((base*price[None, :]).sum())
    if not np.isfinite(lower) or not np.isfinite(theta).all() or not np.isfinite(price).all():
        raise ArithmeticError("Invalid lower witness")
    return theta, lower, price, factors


def solve(bank, y, q, weights, strata, offset=True, tol=2.e-6, max_steps=160, initial=None):
    """Compare to q on every supplied mean. Rows of the solution follow sorted strata."""
    x, y, q, w = (np.asarray(v, float) for v in (bank, y, q, weights))
    g = np.asarray(strata)
    if (y.ndim != 1 or x.ndim != 2 or w.ndim != 2 or q.shape != y.shape or g.shape != y.shape
            or g.dtype.kind not in "iu" or len(x) != len(y) or len(w) != len(y)
            or not len(y) or not w.shape[1] or not x.shape[1] or (w < 0.).any()
            or not all(np.isfinite(obj).all() for obj in (x, y, q, w))
            or not np.allclose(w.sum(axis=0), 1., rtol=1.e-10, atol=1.e-12)
            or not 0. < tol < 1. or type(max_steps) is not int or max_steps < 1):
        raise ValueError("Unaligned predictions, strata or weights")
    samples = []
    for i in np.unique(g):
        ix = g == i
        samples.append(Sample(x[ix]-y[ix, None], abs(q[ix]-y[ix]), w[ix], offset))
    bounds = np.array([s.bound for s in samples])
    base = np.stack([s.base for s in samples])
    groups, m = len(samples), x.shape[1]
    theta = np.zeros((groups, m+1))
    theta[:, :-1] = 1./m
    if initial is not None:
        init = np.asarray(initial, float)
        if init.shape != (groups, m) or not np.isfinite(init).all():
            raise ValueError("Invalid initialization")
        theta[:, :-1] = normalized(init)
    cuts, path = [], []
    upper, lower = np.inf, -np.inf
    for step in range(1, max_steps+1):
        values, grads = zip(*(s.support(a) for s, a in zip(samples, theta)))
        delta = np.sum(values, axis=0)
        if delta.max() < upper:
            upper, deltas, blend = float(delta.max()), delta.copy(), theta.copy()
        cuts.append(np.stack(grads))
        path.append(theta.copy())
        theta, val, price, factors = master(np.stack(cuts), base, bounds)
        if val > lower:
            lower, witness, alpha = float(val), price.copy(), factors.copy()
        if lower > upper+1.e-9:
            raise ArithmeticError("A lower witness exceeded a feasible value")
        if upper-lower <= tol:
            break
    atoms = []
    for i, j in np.ndindex(alpha.shape[:2]):
        for k in np.flatnonzero(alpha[i, j]*witness[j] > 0.):
            atoms.append((i, j, float(alpha[i, j, k]), path[k][i].copy(), cuts[k][i, j].copy()))
    return Bracket(lower, upper, deltas, blend, witness, step, tol, tuple(atoms))
