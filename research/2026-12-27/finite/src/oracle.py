"""Known-posterior comparison, with a polynomial alternative to enumeration.

Capacities in the cut are exact for the supplied binary floating costs.
The assignment, norms and square roots use floating point.
"""
from collections import deque
from fractions import Fraction
from math import fsum, sqrt

import numpy as np
from scipy.optimize import linear_sum_assignment

from directional import _check, _release, matrix as _matrix
from shuffled import capped_value


def _rest(m, prefix):
    selected = set(prefix)
    return [i for i in range(m) if i not in selected]


def _cut(p, rows, cols, price):
    """Minimum vertex purchase cost plus uncovered mass, in edge-mass units.

    Integer Edmonds-Karp on the unused square. Only used for small suffixes.
    """
    h = len(rows)
    source, sink = 2*h, 2*h+1
    edges = [(source, i, price) for i in range(h)]
    edges.extend((h+j, sink, price) for j in range(h))
    edges.extend((i, h+j, p[u, v]) for i, u in enumerate(rows)
                 for j, v in enumerate(cols) if p[u, v] > 0)
    scale = max(float(w).as_integer_ratio()[1] for _, _, w in edges)
    cap = [{} for _ in range(sink+1)]
    for i, j, w in edges:
        cap[i][j] = int(Fraction(float(w))*scale)
        cap[j][i] = 0
    while True:
        parent = {source: None}
        q = deque([source])
        while q and sink not in parent:
            u = q.popleft()
            for v, w in cap[u].items():
                if w and v not in parent:
                    parent[v] = u
                    q.append(v)
        if sink not in parent:
            return ([row for i, row in enumerate(rows) if i not in parent],
                    [col for j, col in enumerate(cols) if h+j in parent])
        v, path = sink, []
        while v != source:
            u = parent[v]
            path.append((u, v))
            v = u
        delta = min(cap[u][v] for u, v in path)
        for u, v in path:
            cap[u][v] -= delta
            cap[v][u] += delta


def _cost(p, x, y):
    k, h = len(x), len(p)-len(x)
    u, v = _rest(len(p), x), _rest(len(p), y)
    miss = fsum(1-p[i, j] for i, j in zip(x, y))
    return miss/sqrt(k or 1) + fsum(p[np.ix_(u, v)].flat)/(h or 1)


def approximate(matrix, k):
    """Return coefficient and prefix positions. Factor seven in real arithmetic."""
    p = _matrix(matrix)
    m = len(p)
    _check(m, k)
    k = int(k)
    h = m-k
    if not k:
        return _cost(p, [], []), (), ()
    # Exactly h real rows and h real columns are assigned to dummies.
    weights = np.zeros((m+h, m+h))
    weights[:m, :m] = 1-p
    weights[m:, m:] = np.inf
    i, j = linear_sum_assignment(weights)
    keep = (i < m) & (j < m)
    x, y = i[keep].tolist(), j[keep].tolist()
    if h and 9*h*h < k:
        u, v = _rest(m, x), _rest(m, y)
        a, b = _cut(p, u, v, 1.5*h/sqrt(k))
        retained_cols = sorted(set(v)-set(b))
        idx = sorted(range(k), key=lambda z: fsum(p[x[z], retained_cols]))[:len(a)]
        for z, incoming in zip(idx, a):
            x[z] = incoming
        remaining = _rest(m, x)
        unused_slots = set(range(k))-set(idx)
        dest = sorted(unused_slots, key=lambda z: (fsum(p[remaining, y[z]]), z))
        for z, incoming in zip(dest, b):
            y[z] = incoming
    return _cost(p, x, y), tuple(x), tuple(y)


def oracle_file(left, right, matrix, k, rng):
    """Use known edge probabilities for one block. Keep the positions private."""
    _, x, y = approximate(matrix, k)
    if len(left) != len(matrix):
        raise ValueError("matrix and lists disagree")
    return _release(left, right, x, y, rng)


def summary(matrix):
    """Return root score s, capped uncertainty D, majority count H, cut cost C."""
    p = _matrix(matrix)
    m = len(p)
    scale = float(np.max(p))
    s = scale*sqrt(fsum(((p/scale)**2).flat)) if scale else 0.
    d = capped_value(p*(1-p), max(s, 1.))
    x, y = np.nonzero(p > .5)
    k, h = len(x), m-len(x)
    u, v = _rest(m, x), _rest(m, y)
    if h == 0:
        return s, d, k, 0.
    if h*h >= k:  # no vertex cheaper than paying for all its edges
        return s, d, k, fsum(p[np.ix_(u, v)].flat)/h
    a, b = _cut(p, u, v, h/sqrt(k))
    rest = p[np.ix_(sorted(set(u)-set(a)), sorted(set(v)-set(b)))]
    return s, d, k, (len(a)+len(b))/sqrt(k) + fsum(rest.flat)/h


def marks(matrix):
    """Mask of possible retained edges for the reverse proof, before truth."""
    p = _matrix(matrix)
    s, d, _, _ = summary(p)
    if not s:
        return np.zeros_like(p, dtype=bool)
    return (p > .5).any(axis=1)[:, None] | (p > 2*d/s)

