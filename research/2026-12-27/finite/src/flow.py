"""Small finite transportation problems without absolute LP tolerances.

Normalize the decimal representations of the supplied probabilities exactly.
Route integer units by shortest augmenting paths on a bipartite residual graph.
The cost matrix is interpreted as exact binary64 values, not symbolic radicals.
"""
from fractions import Fraction
from math import lcm
import numpy as np


def law(counts, masses):
    x = np.asarray(counts)
    raw = np.asarray(masses, dtype=object)
    if (x.ndim != 2 or min(x.shape) < 1 or raw.shape != (len(x),)
            or x.dtype.kind not in 'iuf' or not np.all(np.isfinite(x))
            or np.any((x < 0) | (x >= 2**53)) or not np.all(x == np.floor(x))):
        raise ValueError("need rows of exactly representable counts and masses")
    try:
        p = [Fraction(str(v)) for v in raw]
    except (ValueError, ZeroDivisionError) as e:
        raise ValueError("invalid masses") from e
    total = sum(p)
    if min(p) < 0 or abs(total - 1) >= Fraction(1, 10**12):
        raise ValueError("nonnegative probabilities summing to one required")
    return x.astype(np.int64), [v/total for v in p]


def _paths(supply, costs, flow, check=False):
    """Bellman-Ford. At termination check absence of negative cost cycles."""
    a, b = len(supply), len(costs[0])
    dist = [0 if v or check else None for v in supply] + [0 if check else None]*b
    prev = [None]*(a+b)
    arcs = [(i, a+j, w) for i, row in enumerate(costs) for j, w in enumerate(row)]
    arcs += [(v, u, -w) for u, v, w in arcs if flow[u][v-a]]
    for _ in range(a+b):
        changed = False
        for u, v, w in arcs:
            if dist[u] is not None and (dist[v] is None or dist[v] > dist[u]+w):
                dist[v], prev[v], changed = dist[u]+w, u, True
        if not changed:
            return dist, prev
    raise ArithmeticError("negative residual cycle")


def solve(p, q, cost):
    """Return value and plan for normalized Fraction marginals and finite costs."""
    p, q = list(p), list(q)
    if not p or not q or min(p+q) < 0 or sum(p) != 1 or sum(q) != 1:
        raise ValueError("normalized rational supplies required")
    c = np.asarray(cost, dtype=float)
    a, b = len(p), len(q)
    if c.shape != (a, b) or not np.isfinite(c).all() or (c < 0).any():
        raise ValueError("nonnegative finite transport costs required")
    unit = lcm(*(v.denominator for v in p+q))
    supply, demand = [[int(v*unit) for v in row] for row in (p, q)]
    scale = max(float(v).as_integer_ratio()[1] for v in c.flat)
    weights = [[int(Fraction(float(w))*scale) for w in row] for row in c]
    flow = [[0]*b for _ in range(a)]
    while any(supply):
        dist, prev = _paths(supply, weights, flow)
        j = min((j for j in range(b) if demand[j]), key=lambda j: dist[a+j])
        v = a+j
        amount = demand[j]
        path = []
        while prev[v] is not None:
            u = prev[v]
            if u < a:
                path.append((u, v-a, 1))
            else:
                path.append((v, u-a, -1))
                amount = min(amount, flow[v][u-a])
            v = u
        amount = min(amount, supply[v])
        if amount <= 0:
            raise ArithmeticError("empty augmentation")
        for i, col, sign in path:
            flow[i][col] += sign*amount
        supply[v] -= amount
        demand[j] -= amount
    _paths(supply, weights, flow, check=True)
    if (any(min(row) < 0 for row in flow)
            or [Fraction(sum(row), unit) for row in flow] != p
            or [Fraction(sum(col), unit) for col in zip(*flow)] != q):
        raise ArithmeticError("invalid marginals")
    total = sum(z*w for row, costs in zip(flow, weights) for z, w in zip(row, costs))
    plan = np.array([[z/unit for z in row] for row in flow])
    value = total/(unit*scale)
    if (total and not value) or any(z and not f for row, vec in zip(flow, plan)
                                    for z, f in zip(row, vec)):
        raise ArithmeticError("positive transport mass or cost underflows float")
    return value, plan
