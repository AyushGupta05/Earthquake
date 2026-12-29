"""Simulate training files using iid draws of whole posterior matchings.

-1 denotes an unmatched left endpoint. Other entries are zero-based right
positions. Never return indices, shuffle keys or posterior draws to the learner.
No routine here estimates or validates the linkage law.
"""
from collections import Counter
from math import isqrt

import numpy as np

from directional import _check, _release


def _samples(draws, full):
    samples = np.asarray(draws)
    if (samples.ndim != 3 or min(samples.shape) < 1
            or samples.dtype.kind not in "iu"):
        raise ValueError("need t x blocks x m integer posterior draws")
    m = samples.shape[-1]
    if np.any(samples < (0 if full else -1)) or np.any(samples >= m):
        raise ValueError("invalid partial matching")
    samples = samples.astype(np.intp, copy=False)
    for s in samples.reshape(-1, m):
        if np.max(np.bincount(s[s >= 0], minlength=m)) > 1:
            raise ValueError("a right endpoint cannot occur twice")
    return samples


def _fill(m, k, pairs):
    """Complete a disjoint prefix of at most k edges in fixed order."""
    x, y = [i for i, _ in pairs], [j for _, j in pairs]
    if len(x) < k:
        left, right = set(x), set(y)
        x.extend([i for i in range(m) if i not in left][:k-len(x)])
        y.extend([j for j in range(m) if j not in right][:k-len(y)])
    return x, y


def _empirical(samples, k):
    t, m = samples.shape
    votes = Counter((i, int(row[i])) for row in samples for i in np.flatnonzero(row >= 0))
    # Strict majorities are disjoint. At most m survive.
    heavy = sorted(((-n, i, j) for (i, j), n in votes.items() if 2*n > t))
    return _fill(m, k, [(i, j) for _, i, j in heavy[:k]])


def _greedy(x, y, batches):
    """A maximal matching on the union of the sampled residual graphs."""
    rows, cols = set(x), set(y)
    additions = []
    for s in batches:
        for i, j in enumerate(s):
            if j >= 0 and i not in rows and j not in cols:
                rows.add(i)
                cols.add(int(j))
                additions.append((i, int(j)))
    return additions


def _route(x, y, additions, slots):
    """Insert both endpoints in separate prefix slots, preserving disjointness."""
    a, b = list(x), list(y)
    n = len(additions)
    for z, (i, j) in enumerate(additions):
        a[slots[z]] = i
        b[slots[n+z]] = j
    return a, b


def _pilot(samples, count, full):
    t, m = samples.shape
    if count is None:
        # A missing entry on both draws is not a linked pair.
        first = samples[0]
        keep = first >= 0
        if t >= 2:
            keep &= first == samples[1]
        x = np.flatnonzero(keep)
        return x.tolist(), first[x].tolist(), samples[2:]
    _check(m, count)
    k = int(count)
    h = m-k
    if full or h*h >= k or not h:
        return *_empirical(samples, k), samples[:0]
    return *_empirical(samples[:1], k), samples[1:]


def _selection(samples, count, full, rng):
    x, y, fresh = _pilot(samples, count, full)
    k = len(x)
    m = samples.shape[1]
    h = m-k
    if h and h*h < k:
        if full:
            # The promise of complete matchings is used here. Never infer it
            # merely because every supplied posterior draw happened to be full.
            used = set(y)
            suffix = [j for j in range(m) if j not in used]
            for i, j in zip(rng.permutation(k)[:h], suffix):
                y[i] = j
        elif len(fresh):
            limit = 1 + isqrt(k-1)//h  # ceil(sqrt(k)/h)
            add = _greedy(x, y, fresh[:limit])
            x, y = _route(x, y, add, rng.permutation(k)[:2*len(add)])
    return x, y


def posterior_files(left, right, draws, rng, *, counts=None, full=False):
    """Return a tuple of File(count, left, right), without exposing any routing.

    Supply one array per side per block, with m records, and an independent
    NumPy Generator. The draws must be iid conditional on the same anchor and
    independent of the actual matching and task rows given that anchor.
    counts=None uses the agreement count (cardinality at one draw). Otherwise
    supply one fixed integer quota per block, independent of the draws.
    full=True requires the posterior to be supported on full permutations.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError("supply an independent NumPy Generator")
    if not isinstance(full, (bool, np.bool_)):
        raise TypeError("full must be a Boolean")
    s = _samples(draws, full)
    _, b, m = s.shape
    if len(left) != b or len(right) != b or (counts is not None and len(counts) != b):
        raise ValueError("block dimensions differ")
    result = []
    for z in range(b):
        if len(left[z]) != m or len(right[z]) != m:
            raise ValueError("list lengths differ")
        if counts is not None:
            _check(m, counts[z])
        quota = None if counts is None else counts[z]
        x, y = _selection(s[:, z], quota, full, rng)
        result.append(_release(left[z], right[z], x, y, rng))
    return tuple(result)
