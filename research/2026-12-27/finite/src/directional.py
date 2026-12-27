"""Worst-family rate coefficients for unknown marginals. Small finite supports."""
from itertools import combinations, permutations
from math import fsum, sqrt

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import eye, kron, vstack
from shuffled import File, _law


def _check(m, *counts):
    if m < 1 or any(not isinstance(c, (int, np.integer)) or not 0 <= c <= m
                    for c in (m, *counts)):
        raise ValueError("positive list length and integer counts in [0,m] required")


def cost(m, n, k):
    _check(m, n, k)
    if n == k:
        return 0.
    return (k-n)/sqrt(k) if n < k else (n-k)/max(m-k, sqrt(k))


def best(p, k):
    """Return G and a minimizing prefix. Factorial search, for tiny examples."""
    p = np.asarray(p, dtype=float)
    if (p.ndim != 2 or p.shape[0] != p.shape[1] or
            not np.all((p >= 0) & (p <= 1)) or
            any(np.any(p.sum(axis=a) > 1+1e-12) for a in (0, 1))):
        raise ValueError("square doubly substochastic posterior required")
    m = len(p)
    _check(m, k)
    indices = range(m)

    def candidates():
        for x in combinations(indices, k):
            for y in permutations(indices, k):
                miss = fsum(1-p[i, j] for i, j in zip(x, y))
                rest = fsum(p[i, j] for i in indices if i not in x
                            for j in indices if j not in y)
                yield miss/sqrt(k or 1) + rest/(m-k or 1), x, y
    return min(candidates())


def _release(left, right, x, y, rng):
    if not isinstance(rng, np.random.Generator):
        raise TypeError("supply independent Generator")
    m, k = len(left), len(x)
    if len(right) != m:
        raise ValueError("unequal lists")
    order = rng.permutation(k)

    def permute(values, prefix):
        keep = np.asarray(prefix, dtype=int)
        mask = np.ones(m, dtype=bool)
        mask[keep] = False
        return np.asarray(values)[np.r_[keep[order], rng.permutation(np.flatnonzero(mask))]]
    return File(k, permute(left, x), permute(right, y))


def partial(left, right, p, k, rng):
    """Condition on the anchor and a jointly chosen target count."""
    _, x, y = best(p, k)
    if len(left) != len(p):
        raise ValueError("matrix and arrays disagree")
    return _release(left, right, x, y, rng)


def convert(file, k, rng):
    m, n = len(file.left), file.count
    _check(m, n, k)
    y = np.arange(k)
    if n > k and (m-k)**2 < k:
        y[:n-k] = np.arange(k, n)
    return _release(file.left, file.right, np.arange(k), y, rng)


def transport(m, source, p, target, q):
    """One direction. Return coefficient and joint plan, including zero rows."""
    _check(m)
    x, p = _law(source, p)
    y, q = _law(target, q)
    if x.shape[1] != y.shape[1] or max(x.max(), y.max()) > sqrt(m):
        raise ValueError("incompatible counts")
    a, b = len(x), len(y)
    c = np.array([[fsum(cost(m, int(i), int(j)) for i, j in zip(u, v))
                   for v in target] for u in source])
    eq = vstack([kron(eye(a), np.ones((1, b))),
                 kron(np.ones((1, a)), eye(b))], format='csr')
    rhs = np.r_[p, q]
    res = linprog(c.ravel(), A_eq=eq, b_eq=rhs, method='highs',
                  options={'primal_feasibility_tolerance': 1e-10,
                           'dual_feasibility_tolerance': 1e-10})
    if not res.success or not np.allclose(eq @ res.x, rhs, atol=1e-13, rtol=1e-10):
        raise ArithmeticError("unresolved transport marginals")
    return float(res.fun), res.x.reshape(a, b)
