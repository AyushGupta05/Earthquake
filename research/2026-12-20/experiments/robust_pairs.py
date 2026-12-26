"""P119. Robust absolute error with several budgets and uncertain inputs.

These are small exact-formulation oracles for testing the results. They allocate
a dense pair matrix. They are not intended to fit a large earthquake catalogue.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment, linprog


def matrix(x):
    a = np.asarray(x, float)
    if a.ndim != 2 or not min(a.shape) or not np.isfinite(a).all():
        raise ValueError("Expected a nonempty finite matrix")
    return a


def directed(x, y):
    """Least directed cost for coordinatewise nondecreasing unit Lipschitz maps."""
    a, b = matrix(x), matrix(y)
    if a.shape[1] != b.shape[1]:
        raise ValueError("Feature width mismatch")
    return np.maximum(0., np.max(a[:, None]-b[None, :], axis=2))


def distances(left, right, k):
    lo, hi = matrix(left), matrix(right)
    if lo.shape != hi.shape or np.any(lo > hi) or not np.isfinite(k) or k < 0.:
        raise ValueError("Invalid boxes or slope")
    return k*directed(lo, hi)


def cost_matrix(cost):
    a = matrix(cost)
    if len(a) != a.shape[1] or np.any(a.diagonal() != 0.) or np.any(a < 0.):
        raise ValueError("Expected nonnegative square costs with zero diagonal")
    return a


def defect(cost):
    """Maximum shortcut penalty and its directed witness. Cubic time."""
    d = cost_matrix(cost)
    best, edge = 0., (0, 0, 0)
    for j in range(len(d)):
        diff = d-d[:, j, None]-d[None, j, :]
        i, k = np.unravel_index(diff.argmax(), diff.shape)
        if diff[i, k] > best:
            best, edge = float(diff[i, k]), (int(i), j, int(k))
    return best, edge


def vector(y, n):
    y = np.asarray(y, float)
    if y.shape != (n,) or not np.isfinite(y).all():
        raise ValueError("Expected a finite aligned vector")
    return y


def witness(cost):
    d = cost_matrix(cost)
    gap, (i, j, k) = defect(d)
    if gap <= 0.:
        raise ValueError("Triangle inequalities hold")
    y, weights = np.zeros(len(d)), np.zeros(len(d), dtype=np.int64)
    weights[[i, j, k]] = 1
    y[j] = d[j, k]+gap
    y[i] = y[j]+d[i, j]+gap
    return y, weights


def floor_and_edges(cost, y, bands=None):
    """Protect all rows with minimum errors m. Remaining errors cover edges."""
    d = cost_matrix(cost)
    y = vector(y, len(d))
    if bands is None:
        m = np.zeros_like(y)
    else:
        low, up = (vector(v, len(d)) for v in bands)
        if np.any(low[:, None]-up[None, :] > d):
            raise ValueError("Incompatible prediction bands")
        upper = np.min(up[None, :]+d, axis=1)
        lower = np.max(low[:, None]-d, axis=0)
        m = np.maximum(0., np.maximum(y-upper, lower-y))
    raw = y[:, None]-y[None, :]-d-m[:, None]-m[None, :]
    return m, np.maximum(0., np.maximum(raw, raw.T))


@dataclass(frozen=True)
class Result:
    value: float
    lower: float
    errors: np.ndarray
    costs: np.ndarray
    prices: np.ndarray
    edges: np.ndarray
    pair_mass: np.ndarray


def optimize(cost, y, criteria, budgets, bands=None):
    """Minimize the largest excess and independently solve its pricing dual."""
    d = cost_matrix(cost)
    m, edge = floor_and_edges(d, y, bands)
    a = matrix(criteria)
    b = vector(budgets, len(a))
    if a.shape[1] != len(d) or (a < 0.).any() or (a.sum(axis=1) <= 0.).any():
        raise ValueError("Use nonnegative, nonempty risks")
    first, second = np.nonzero(np.triu(edge > 0., k=1))
    gains = edge[first, second]
    inc = np.zeros((len(first), len(m)))
    inc[np.arange(len(first)), first] = 1.
    inc[np.arange(len(first)), second] = 1.
    rhs = b-a@m
    rows = np.block([[-inc, np.zeros((len(inc), 1))], [a, -np.ones((len(a), 1))]])
    p = linprog(np.r_[np.zeros(len(m)), 1.], rows, np.r_[-gains, rhs],
                bounds=[(0., None)]*len(m)+[(None, None)], method="highs-ds")
    u = linprog(np.r_[-gains, rhs], np.column_stack([inc.T, -a.T]), np.zeros(len(m)),
                A_eq=np.r_[np.zeros(len(gains)), np.ones(len(a))][None, :], b_eq=[1.],
                bounds=(0., None), method="highs-ds")
    if not p.success or not u.success:
        raise ArithmeticError((p.message, u.message))
    z = np.maximum(0., p.x[:-1])
    # Repair the few ulps sometimes left by an LP solve in both witnesses.
    z += .5*max(0., np.max(gains-z[first]-z[second], initial=0.))
    err = z+m
    risk = a@err-b
    price = np.maximum(0., u.x[len(inc):])
    price /= price.sum()
    mass = np.maximum(0., u.x[:len(inc)])
    capacity = price@a
    used = np.einsum("i,ij->j", mass, inc)
    ratio = np.minimum(1., np.divide(capacity, used, out=np.ones_like(used), where=used > 0.))
    mass *= np.minimum(ratio[first], ratio[second])
    lower = float(gains@mass-rhs@price)
    if (not np.isfinite(lower) or not np.isfinite(risk).all()
            or np.max(abs(risk.max()-np.array([lower, p.fun, -u.fun]))) > 2.e-7
            or np.any(np.einsum("i,ij->j", mass, inc) > capacity+1.e-12)):
        raise ArithmeticError("Could not certify the minimax LP to tolerance")
    return Result(float(risk.max()), lower, err, risk, price,
                  np.column_stack([first, second]), mass)


def extend(left, right, k, y, error, query, bands=None):
    """Return the smallest and largest admissible values of the fitted map."""
    d = distances(left, right, k)
    y, e = vector(y, len(d)), vector(error, len(d))
    lo, hi = y-e, y+e
    if bands is not None:
        lo = np.maximum(lo, vector(bands[0], len(d)))
        hi = np.minimum(hi, vector(bands[1], len(d)))
    if np.any(e < 0.) or np.any(lo[:, None]-hi[None, :] > d+2.e-9):
        raise ValueError("These error radii have no admissible extension")
    low = np.max(lo[:, None]-k*directed(left, query), axis=0)
    high = np.min(hi[None, :]+k*directed(query, right), axis=1)
    return low, high


def match(edge, counts):
    """Exact finite combinatorics for small integer inputs. No regression LP."""
    e = cost_matrix(edge)
    c = np.asarray(counts)
    if (np.any(e != e.T) or c.shape != (len(e),) or c.dtype.kind not in "iu"
            or np.any(c < 0) or not 1 <= sum(map(int, c)) <= 18):
        raise ValueError("Use a symmetric gain matrix and 1 to 18 unit vertices")
    ix = np.repeat(np.arange(len(e)), c.astype(np.int64))
    a = e[np.ix_(ix, ix)]
    # A permutation symmetrized with its reverse is a fractional matching.
    i, j = linear_sum_assignment(a, maximize=True)
    fractional = .5*float(a[i, j].sum())

    @lru_cache(None)
    def integer(mask):
        if not mask:
            return 0.
        u = mask.bit_length()-1
        rest = mask ^ (1 << u)
        best = integer(rest)
        for v in range(u):
            if (rest >> v) & 1 and a[u, v] > 0.:
                best = max(best, float(a[u, v])+integer(rest ^ (1 << v)))
        return best
    return fractional, integer((1 << len(ix))-1)
