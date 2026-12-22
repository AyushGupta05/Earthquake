"""P208. Point comparators detecting failures of the strong set order.

All costs are normalized by total mass and length. The vertex lists describe
compact convex sets in the cube. This is a small LP check, not a full search
for the most damaging comparator or for a violating pair of points.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import block_diag
from scipy.optimize import linprog


def vertices(points):
    v = np.asarray(points, float)
    if v.ndim != 2 or not v.size or not np.all(np.abs(v) <= 1.):
        raise ValueError("Expected a nonempty vertex list in the sign cube")
    return v


def lp(cost, mat, rhs, eq=None, val=None, bounds=(0., None)):
    result = linprog(cost, mat, rhs, eq, val, bounds=bounds, method="highs-ds",
                     options=dict(primal_feasibility_tolerance=1.e-9,
                                  dual_feasibility_tolerance=1.e-9))
    if not result.success:
        raise ArithmeticError(result.message)
    return result


def normal(points, target):
    """Sup distance to the convex hull and a separating normal of 1-norm <= 1."""
    v = vertices(points)
    a = np.asarray(target, float)
    n = v.shape[1]
    if a.shape != (n,) or not np.all(np.abs(a) <= 1.):
        raise ValueError("Bad target")
    r = np.c_[v, -v, -np.ones(len(v))]
    obj = np.r_[-a, a, 1.]
    res = lp(obj, np.vstack([r, np.r_[np.ones(2*n), 0.]]), np.r_[np.zeros(len(v)), 1.],
             bounds=[(0., 1.)]*(2*n)+[(-1., 1.)])
    p = res.x[:n]-res.x[n:2*n]
    d = max(0., float(np.min(np.sum((a-v)*p, axis=1))))
    if abs(res.fun+d) > 1.e-7:
        raise ArithmeticError("Inconsistent separation")
    return d, p


def values(first, second, mass, score, anchor):
    """Minimum sum of hinges from vertex mixtures, with and without CDF order.

    Use equal interval lengths and anchor locations 0, 1, 2. The order
    constraints apply to the conditional signs, not mixture coefficients.
    """
    f, s = vertices(first), vertices(second)
    b, c, a = (np.asarray(x, float) for x in (mass, score, anchor))
    n = f.shape[1]
    if (s.shape[1] != n or any(x.shape != (n,) for x in (b, c, a))
            or not np.all(np.isin(a, [0., 1., 2.])) or not np.isfinite(c).all()
            or not (b > 0.).all() or not np.isfinite(b.sum())):
        raise ValueError("Invalid game")
    m = len(f)+len(s)
    sign = np.where(a[None, :] <= np.arange(2)[:, None], 1., -1.).ravel()
    coef = sign[:, None]*block_diag(f.T, s.T)
    mat = np.c_[coef, -np.eye(2*n)]
    rhs = sign*np.tile(c, 2)
    eq = np.zeros((2, m+2*n))
    eq[0, :len(f)] = 1.
    eq[1, len(f):m] = 1.
    cost = np.r_[np.zeros(m), .5*np.tile(b/b.sum(), 2)]
    separate = lp(cost, mat, rhs, eq, [1., 1.])
    order = np.c_[-f.T, s.T, np.zeros((n, 2*n))]
    actual = lp(cost, np.vstack([mat, order]), np.r_[rhs, np.zeros(n)], eq, [1., 1.])
    return float(separate.fun), float(actual.fun)


def witness(first, second, x_index=0, y_index=0, minimum=False):
    """Detect a missing join or meet of the designated two vertices.

    Return the best of the theorem's geometric grid, reflected back to
    original coordinates if testing a missing meet. Assumes joint feasibility.
    """
    f, s = vertices(first), vertices(second)
    if s.shape[1] != f.shape[1]:
        raise ValueError("Mismatched vertex dimensions")
    x, y = f[x_index], s[y_index]
    if minimum:
        f, s, x, y = -s, -f, -y, -x
    c = np.maximum(x, y)
    distance, p = normal(f, c)
    if distance < 1.e-6:
        raise ValueError("Missing join or meet is too close for this LP check")
    scale = (abs(p)+1./len(p))/2.
    only = (p > 0.) & (y > x)
    a = np.where(only, 2., np.where(p > 0., 1., 0.))
    steps = int(np.ceil(np.log2(8./distance)))
    best = None
    for k in range(1, steps+1):
        w = np.where(only, 2.**-k, 1.)*scale
        before, after = values(f, s, w, c, a)
        if best is None or after-before > best["gap"]:
            best = dict(gap=after-before, separate=before, linked=after, step=k,
                        weights=w/w.sum(), score=-c if minimum else c,
                        anchor=2.-a if minimum else a)
    best.update(distance=distance, steps=steps, bound=distance/(8.*steps))
    if best["gap"] < best["bound"]-1.e-7:
        raise AssertionError("Quantitative bound failed")
    return best


def random_trial(seed, varied, minimum):
    rng = np.random.default_rng([208, seed, int(varied), int(minimum)])
    n = 3+seed % 7
    # Include zero for joint feasibility. Opposite signs in the first two
    # coordinates give the proposed maximum a nontrivial separation.
    f = np.vstack([rng.uniform(-1., 1., size=(n+2, n)), np.zeros(n)])
    f[:, :2] *= .25
    f[0, :2] = rng.uniform(.6, 1.)*np.array([1., -1.])
    s = f.copy()
    if varied:
        s[1:-1] = rng.uniform(-1., 1., size=(n+1, n))
        s[1:-1, :2] *= .25
    s[1, :2] = rng.uniform(.6, 1.)*np.array([-1., 1.])
    if not varied:
        f = s
    data = witness(f, s, 0, 1, minimum)
    low, high = values(f, s, data.pop("weights"), data.pop("score"), data.pop("anchor"))
    delta = max(abs(low-data["separate"]), abs(high-data["linked"]))
    if delta > 1.e-7:
        raise AssertionError("Witness did not reproduce")
    return dict(seed=seed, varied=varied, minimum=minimum, signals=n, check=delta, **data)


def thin(e):
    """A thin, full-dimensional polytope for which a rate needs a margin."""
    if not 0. <= e <= .5:
        raise ValueError("Expected 0 <= e <= .5")
    v = np.array([[t, (1.-e)*t+e*r, -e*t+e*e*s]
                  for t in [-1., 1.] for r in [-1., 1.] for s in [-1., 1.]])
    lo, hi = values(v, v, [1., 1., 1.], [1., -1., 1.], [1., 1., 0.])
    # Analytical optimum equals zero at e=0 and (1-e)^2/3 otherwise.
    gap = (1.-e)**2/3. if e > 0. else 0.
    if abs(hi-lo-gap) > 1.e-7:
        raise AssertionError((e, lo, hi, gap))
    return dict(e=e, separate=lo, linked=hi, gap=hi-lo, predicted=gap)


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    cases = [random_trial(seed, varied, minimum)
             for seed in range(32) for varied in (False, True) for minimum in (False, True)]
    df = pd.DataFrame(cases)
    df.to_csv(out/"witness.csv", index=False)
    print(df.groupby(["varied", "minimum"]).agg({"gap":["min", "max"], "check":"max"}))
    df = pd.DataFrame([thin(e) for e in [0., .5, .2, .1, .05, .02, .01, .005, .002, .001]])
    df.to_csv(out/"thin.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/order_checks"))
    run(parser.parse_args().out)
