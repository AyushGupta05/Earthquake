"""Selection under imperfect links at a fixed target.

Use feasible integer budgets chosen before seeing the validation data.
The preprocessor sees assignment draws only. The analyst receives a plain
file containing the shuffled prefix of pairs and both unused suffixes.
"""
from collections import defaultdict, deque
from fractions import Fraction
from itertools import combinations, permutations
from math import isqrt

import numpy as np

from choice import disagreement
from directional import _release
from flagged import _input
from learning import _below, _integer, _vector
from mismatch import _majorities, plain_file


def _scale(m, bound):
    """D = ceil(1 + bound*sqrt(m)), with an exact ceiling for rational bounds."""
    if _integer(bound):
        bound = int(bound)
    if (not isinstance(bound, (int, float, Fraction))
            or isinstance(bound, bool) or not 0 <= bound <= 1):
        raise ValueError("the population bound must be in [0,1]")
    x = m*Fraction(bound)**2
    f = isqrt(x.numerator//x.denominator)
    return 1+f+int(f*f < x)


def _source_side(adjacency, source, sink):
    """Edmonds-Karp. Return the source side of the final residual graph cut."""
    while True:
        prev = {source: source}
        queue = deque([source])
        while queue and sink not in prev:
            u = queue.popleft()
            for v, capacity in adjacency[u].items():
                if capacity and v not in prev:
                    prev[v] = u
                    queue.append(v)
        if sink not in prev:
            return set(prev)
        steps = []
        v = sink
        while v != source:
            u = prev[v]
            steps.append((u, v))
            v = u
        add = min(adjacency[u][v] for u, v in steps)
        for u, v in steps:
            adjacency[u][v] -= add
            adjacency[v][u] += add


def _cut(samples, D, B):
    """Each left node groups majority edges absent from the same draws.

    At fixed sample-side choices, the optimal inclusion decision for each
    edge in a group is the same, with arbitrary resolution of ties. Pooling
    the parallel capacities preserves the optimum.
    """
    t, m = samples.shape
    groups = defaultdict(list)
    for i, j, hits in _majorities(samples):
        missing = () if hits == t else tuple(np.flatnonzero(samples[:, i] != j))
        groups[missing].append((i, j))
    source = len(groups)+t
    sink = source+1
    residual = [defaultdict(int) for _ in range(sink+1)]
    for r in range(t):
        residual[r][sink] = B*m
    for u, (missing, pairs) in enumerate(groups.items(), t):
        residual[source][u] = t*len(pairs)
        for r in missing:
            residual[u][int(r)] = B*D*len(pairs)
    keep = _source_side(residual, source, sink)
    return [e for u, pairs in enumerate(groups.values(), t) if u in keep for e in pairs]


def stable_file(left, right, draws, rng, *, penalty, max_unrelated=1):
    """Minimize the size penalty and clipped empirical misses over majority edges.

    penalty is the positive integer B multiplying empirical loss. The other
    parameter is a population bound on the absolute unrelated mean, as in
    choice.unanimous_draws. The existence proof needs B and the t/D ratio
    sufficiently large and the imperfections sufficiently small. This is
    a reference implementation with no finite calibration guarantee.
    """
    if not _integer(penalty) or penalty < 1:
        raise ValueError("the penalty must be a positive integer")
    samples, _ = _input(left, right, draws, rng, None)
    edges = _cut(samples, _scale(len(left), max_unrelated), int(penalty))
    return _release(left, right, [i for i, _ in edges], [j for _, j in edges], rng)


def quota_file(left, right, draws, rng):
    """Fixed quota by strict-majority frequency, for iid edgewise guarantees."""
    return plain_file(left, right, draws, rng, rule="fixed")


def _exhaustive_quota(samples, D):
    """Reference implementation for small lists. Exponential in m."""
    t, m = samples.shape
    k = (m+1)//2
    candidates = (tuple(zip(L, R)) for L in combinations(range(m), k)
                  for R in permutations(range(m), k))

    def cost(pairs):
        return sum(min(m, D*sum(int(row[i]) != j for i, j in pairs))
                   for row in samples)

    return min(candidates, key=cost)


def clipped_quota_file(left, right, draws, rng, *, max_unrelated=1):
    """Exhaustive fixed-quota minimization for small clipped-loss examples."""
    samples, _ = _input(left, right, draws, rng, None)
    edges = _exhaustive_quota(samples, _scale(len(left), max_unrelated))
    return _release(left, right, [i for i, _ in edges], [j for _, j in edges], rng)


def consensus_file(left, right, draws, rng):
    """Keep all unanimous edges with no minimum-size assumption."""
    samples, _ = _input(left, right, draws, rng, None)
    keep = (samples[0] >= 0) & (samples == samples[0]).all(axis=0)
    return _release(left, right, np.flatnonzero(keep), samples[0, keep], rng)


def stable_choice(file, plus, minus, rng):
    """Choose a candidate by product majority, including fair ties at size zero."""
    m, n = len(file.left), file.count
    if (hasattr(file, "secondary") or m < 2 or not _integer(n)
            or not 0 <= n <= m or len(plus) != m):
        raise ValueError("need a plain file and predictions for the whole list")
    a = disagreement(plus, minus, rng)
    y = _vector(file.right, m, True)
    score = sum(int(u)*int(v) for u, v in zip(a[:n], y[:n]))
    return (1 if score > 0 else -1) if score else 2*_below(rng, 2)-1
