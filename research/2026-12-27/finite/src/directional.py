"""Worst-family rate coefficients for unknown marginals. Small finite supports."""
from itertools import combinations, permutations
from math import fsum, sqrt

import numpy as np
from flow import law, solve
from shuffled import File


def _check(m, *counts):
    def integer(c):
        return type(c) is int or (isinstance(c, np.integer) and c.dtype.kind in "iu")
    if (not integer(m) or int(m) < 1 or
            any(not integer(c) or not 0 <= int(c) <= int(m) for c in counts)):
        raise ValueError("positive list length and integer counts in [0,m] required")


def cost(m, n, k):
    _check(m, n, k)
    m, n, k = int(m), int(n), int(k)
    if n == k:
        return 0.
    return (k-n)/sqrt(k) if n < k else (n-k)/max(m-k, sqrt(k))


def matrix(p):
    """Validate binary64 assignment probabilities, allowing summation noise."""
    p = np.asarray(p, dtype=float)
    if (p.ndim != 2 or not len(p) or p.shape[0] != p.shape[1]
            or not np.all((p >= 0) & (p <= 1))
            or any(np.any(p.sum(axis=i) > 1+1e-12) or
                   np.any((p > .5).sum(axis=i) > 1) for i in (0, 1))):
        raise ValueError("square doubly substochastic matrix required")
    if np.any((p > 0) & (p < np.finfo(float).tiny)):
        raise ArithmeticError("subnormal matrix probabilities are unsupported")
    return p


def best(p, k):
    """Return G and a minimizing prefix. Factorial search, for tiny examples."""
    p = matrix(p)
    m = len(p)
    _check(m, k)
    k = int(k)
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
    n, k = int(n), int(k)
    y = np.arange(k)
    if n > k and (m-k)**2 < k:
        y[:n-k] = np.arange(k, n)
    return _release(file.left, file.right, np.arange(k), y, rng)


def transport(m, source, p, target, q):
    """One direction. Return coefficient and joint plan, including zero rows."""
    _check(m)
    m = int(m)
    x, p = law(source, p)
    y, q = law(target, q)
    if x.shape[1] != y.shape[1] or max(x.max(), y.max()) > m:
        raise ValueError("incompatible counts")
    c = np.array([[fsum(cost(m, int(i), int(j)) for i, j in zip(u, v))
                   for v in y] for u in x])
    return solve(p, q, c)
