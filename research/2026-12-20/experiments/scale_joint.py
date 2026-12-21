"""P98. Evaluate upward moves under joint changes of multiplicity and scale."""
import numpy as np

from experiments.exposure_policy import support, worst_mean
from experiments.proximal import vectors


def cells(r, x, y, w, size, knots, eps=0.):
    """A signed cost matrix indexed by clipped interval and event multiplicity."""
    r, x, y, w, size = vectors(r, x, y, w, size)
    t = np.asarray(knots, float)
    if (not len(x) or not 0. <= eps < .5 or np.any(x < r) or t.ndim != 1 or len(t) < 2
            or not np.isfinite(t).all() or (np.diff(t) <= 0.).any() or (r < t[0]).any()
            or (x > t[-1]).any() or np.any(size < 1) or np.any(np.floor(size) != size)
            or w.min() < 0. or not 0. < w.sum() < np.inf):
        raise ValueError("Aligned bounded upward actions with positive total weight required")
    unique, ix = np.unique(size, return_inverse=True)
    weights = np.bincount(ix, weights=w)
    part = np.zeros((len(t)-1, len(unique)))
    move = x > r
    for j, (l, h) in enumerate(zip(t[:-1], t[1:])):
        ids = move & (r < h) & (x > l)
        a, b = np.maximum(r[ids], l), np.minimum(x[ids], h)
        z = np.clip(y[ids], l, h)
        cost = (1.-eps)*(abs(b-z)-abs(a-z))+eps*(b-a)
        part[j] = np.bincount(ix[ids], weights=w[ids]*cost, minlength=len(unique))
    raw = (1.-eps)*(abs(x-y)-abs(r-y))+eps*(x-r)
    if abs(part.sum()-np.sum(w*raw)) > 1.e-11*w.sum():
        raise ArithmeticError("Charges fail to reproduce aggregate loss")
    return unique, weights, part


def extreme(size, mass, grid, scale=2., batch=2048):
    """Exact maximum sign test. Also return the mean of the exhibited witness.

    The worst *unnormalized* sum with first-size multiplier one determines the
    required sign. A different profile could maximize the normalized average.
    """
    n, m = vectors(size, mass)
    changes = np.asarray(grid, float)
    if (changes.ndim != 2 or not len(changes) or changes.shape[1] != len(n)
            or not len(n) or not np.isfinite(changes).all() or not 1. <= scale < np.inf
            or m.min() < 0. or not 0. < m.sum() < np.inf or batch < 1):
        raise ValueError("Invalid interval charges, scale or weight support")
    # Slopes at cells with a uniform sign have a known maximizer.
    pos = changes.max(1) > 0.
    neg = changes.min(1) < 0.
    active = np.where(pos & neg)[0] if scale > 1. else np.empty(0, int)
    if len(active) > 22:
        raise ValueError("Exhaustive mode is intended for the half-unit grid")
    slopes = np.where(pos & ~neg, scale, 1.)
    first = np.einsum("i,ij->j", slopes, changes)
    free = changes[active]
    sub = 1 << len(active)
    best = -np.inf
    answer = None
    for start in range(0, sub, batch):
        ids = np.arange(start, min(start+batch, sub))
        bits = (ids[:, None] >> np.arange(len(active))) & 1
        totals = first+(scale-1.)*np.einsum("bi,ij->bj", bits, free)
        values, rules = support(n, totals)
        i = int(np.argmax(values))
        if values[i] > best:
            best = float(values[i])
            improvement = slopes.copy()
            improvement[active] += (scale-1.)*bits[i]
            answer = improvement, rules[i].copy()
    coeff, profile = answer
    actual = float(np.einsum("i,ij,j->", coeff, changes, profile))
    if not np.isfinite(actual) or abs(best-actual) > 1.e-10*max(1., np.sum(abs(changes))*scale):
        raise ArithmeticError("Exposure support does not match the vertex")
    return dict(max_charge=best, witness=actual/np.sum(profile*m), passed=best <= 0.,
                active=len(active), vertices=sub, high_slopes=int(np.sum(coeff > 1.)))


def check(r, x, y, size, knots):
    unique, mass, matrix = cells(r, x, y, np.ones(len(r)), size, knots)
    denom = mass/unique
    checks = []
    for j, row in enumerate(matrix):
        val, _ = worst_mean(unique, row, mass)
        records = float(row.sum()/mass.sum())
        events = float(np.sum(row/unique)/denom.sum())
        if val < max(records, events)-1.e-11:
            raise ArithmeticError("Adverse weight misses one of the endpoint risks")
        checks.append(dict(left=knots[j], right=knots[j+1], records=records,
                    events=events, adverse=val,
                    missed=val > 1.e-12 and max(records, events) <= 1.e-12))
    total, _ = worst_mean(unique, matrix.sum(0), mass)
    result = extreme(unique, mass, matrix)
    result.update(worst_all=total, adverse_cells=sum(x["adverse"] > 1.e-12 for x in checks),
                  missed_cells=sum(x["missed"] for x in checks))
    return result, checks
