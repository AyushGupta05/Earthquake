"""Independent small optimization checks for P259."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

from experiments.event_transport import common, inputs, match, pinball, project


def direct(a, b, w, lo, hi, tau=None):
    """Exhaust all knots of the reference term, including clipped endpoints."""
    a, b, w = inputs(a, b, w, lo, hi)
    y = np.unique(np.r_[lo, hi, np.clip(b, lo, hi)])[:, None]
    def loss(t):
        return abs(t) if tau is None else pinball(t, tau)
    return float(np.einsum("ij,j->i", loss(y-a)-loss(y-b), w).max())


def coupling(a, b, w, lo, hi, tau=None):
    """Primal LP on n*n coupling masses and n nonnegative loss variables."""
    a, b, w = inputs(a, b, w, lo, hi)
    c = np.clip(b, lo, hi)
    n = len(a)
    obj = np.r_[np.zeros(n*n), np.ones(n)]
    margins = np.zeros((2*n, len(obj)))
    for i in range(n):
        margins[i, n*i:n*(i+1)] = 1.
        margins[n+i, i:n*n:n] = 1.
    # The first term is proportional to the row mean of c less a.
    factors = (1., -1.) if tau is None else (tau, tau-1.)
    inequality = np.zeros_like(margins)
    bounds = np.empty(2*n)
    for i in range(n):
        for j, s in enumerate(factors):
            inequality[2*i+j, n*i:n*(i+1)] = s*c
            inequality[2*i+j, n*n+i] = -1.
            bounds[2*i+j] = s*w[i]*a[i]
    ans = linprog(obj, inequality, bounds, margins, np.r_[w, w], method="highs")
    if not ans.success:
        raise ArithmeticError(ans.message)
    return float(ans.fun-w@(abs(c-b) if tau is None else pinball(c-b, tau)))


def unrestricted(b, w, lo, hi):
    """Separate station variables and absolute loss epigraphs, every baseline knot."""
    b, w = np.asarray(b, float), np.asarray(w, float)
    w = w/w.sum()
    knots = np.unique(np.r_[lo, hi, np.clip(b.ravel(), lo, hi)])
    n = len(w)
    dim = n+n*len(knots)+1
    ub, rhs = [], []
    for j, y in enumerate(knots):
        sl = slice(n+j*n, n+(j+1)*n)
        for sign in (-1., 1.):
            h = np.zeros((n, dim))
            h[:, :n] = np.eye(n)*sign
            h[:, sl] = -np.eye(n)
            ub.extend(h)
            rhs.extend([sign*y]*n)
        for v in b:
            h = np.zeros(dim)
            h[sl] = w
            h[-1] = -1.
            ub.append(h)
            rhs.append(w@abs(v-y))
    ans = linprog(np.eye(1, dim, dim-1)[0], ub, rhs, bounds=(None, None), method="highs")
    if not ans.success:
        raise ArithmeticError(ans.message)
    return float(ans.fun)


def flow(a, b, w, lo, hi):
    """Independent integral max flow for integer test cases on unit segments."""
    a, b, w = (np.asarray(x) for x in (a, b, w))
    if any(x.dtype.kind not in "iu" for x in (a, b, w)) or lo != int(lo) or hi != int(hi):
        raise ValueError("Use integer endpoints and weights")
    x = np.arange(lo, hi)[:, None]
    m = len(x)
    if not m:
        return 0.
    up = np.sum(w*((b <= x) & (x < a)), axis=1)
    down = np.sum(w*((a <= x) & (x < b)), axis=1)
    graph = np.zeros((2*m+2, 2*m+2), dtype=np.int32)
    graph[0, 1:m+1] = up
    graph[1:m+1, m+1:-1] = np.triu(np.full((m, m), int(up.sum())+1))
    graph[m+1:-1, -1] = down
    return maximum_flow(csr_matrix(graph), 0, 2*m+1).flow_value/w.sum()


def order_error(a, b, w, lo, hi, targets):
    _, b, w = inputs(a, b, w, lo, hi)
    c = np.clip(b, lo, hi)
    k = np.unique(np.r_[targets, c])[:, None]
    call = np.maximum(targets-k, 0.)-np.maximum(c-k, 0.)
    return max(abs(w@(targets-c)), np.einsum("ij,j->i", call, w).max())


def sample(rng, k):
    n = int(rng.integers(1, 13))
    if k % 2 == 0:
        a, b = rng.integers(-8, 9, size=(2, n))
        w = rng.integers(0, 8, size=n)
        lo, hi = sorted(rng.integers(-7, 8, size=2))
    else:
        a, b = rng.normal(size=(2, n))
        w = rng.uniform(.01, 2., size=n)
        lo, hi = sorted(rng.normal(size=2))
    if not w.any():
        w[0] = 1
    if k % 7 == 1:
        a[::2] = a[0]
    if k % 9 == 2:
        b[::2] = b[0]
    if k % 11 == 0:
        hi = lo
    elif k % 11 == 1:
        hi = lo+(1.e-7 if k % 2 else 1)
    tau = [0., .05, .5, .9, 1., float(rng.uniform())][k % 6]
    return a, b, w, lo, hi, tau


def check(rng, k):
    a, b, w, lo, hi, tau = sample(rng, k)
    p = project(a, b, w, lo, hi)
    sep, pair = match(a, b, w, lo, hi)
    f = direct(a, b, w, lo, hi)
    g = direct(a, b, w, lo, hi, tau)
    v, r, wt = inputs(a, b, w, lo, hi)
    clip = np.clip(r, lo, hi)
    pin = wt@(pinball(p.targets-v, tau)-pinball(clip-r, tau))
    independent = wt@(pinball(clip-v, tau)-pinball(clip-r, tau))
    if p.label < lo or p.label > hi:
        raise ArithmeticError("Witness outside interval")
    errors = dict(order=order_error(a, b, w, lo, hi, p.targets), projection=abs(f-p.excess),
                  witness=abs(wt@(abs(v-p.label)-abs(r-p.label))-f),
                  match=abs(f-sep+2*pair), pinball=abs(g-pin), matched_pin=abs(g-independent+pair))
    if k % 2 == 0:
        errors["flow"] = abs(flow(a, b, w, lo, hi)-pair)
    if k < 512:
        errors.update(lp=abs(coupling(a, b, w, lo, hi)-f),
                      lp_pin=abs(coupling(a, b, w, lo, hi, tau)-g))
        rows = np.vstack([b, rng.normal(size=(int(rng.integers(1, 5)), len(b)))])
        value, midpoint = common(rows, w, lo, hi)
        losses = [direct(np.full(len(b), midpoint), row, w, lo, hi) for row in rows]
        errors.update(multi_lp=abs(value-unrestricted(rows, w, lo, hi)),
                      multi_value=abs(value-max(losses)))
    if not np.isfinite(list(errors.values())).all() or max(errors.values()) > 1.e-7:
        raise ArithmeticError((k, errors))
    return dict(problem=k, atoms=len(a), integer=k % 2 == 0, tau=tau,
                point=lo == hi, separate=sep, shared=f, gap=2*pair, **errors)


def main(dest=Path("results/event_transport")):
    rng = np.random.default_rng(259)
    rows = pd.DataFrame([check(rng, k) for k in range(4096)])
    dest.mkdir(exist_ok=True, parents=True)
    rows.to_csv(dest/"checks.csv", index=False, float_format="%.17g")
    print(rows.loc[:, "order":].agg(["count", "max"]).T)
    print("positive gap", (rows.gap > 1.e-9).sum(),
          "reversal", ((rows.separate > 1.e-9) & (rows.shared < -1.e-9)).sum())


if __name__ == "__main__":
    main()
