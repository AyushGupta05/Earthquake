"""Block and row selection with iid draws of the matching given anchors.

A permutation maps each left index to the corresponding observed right index.
Callers supply posterior draws from the linkage model using anchors alone.
Nothing here learns that model or validates its statistical assumptions.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LinkedBlock:
    index: int
    left: np.ndarray
    right: np.ndarray


def _check(draws, count):
    s = np.asarray(draws)
    if (s.ndim != 3 or s.shape[0] != count or min(s.shape) < 1
            or not np.issubdtype(s.dtype, np.integer)):
        raise ValueError(f"expected {count} x blocks x rows integer indices")
    m = s.shape[-1]
    if np.any(s < 0) or np.any(s >= m):
        raise ValueError("permutation index out of range")
    for batch in s:
        for row in batch:
            if not np.all(np.bincount(row.astype(np.intp), minlength=m) == 1):
                raise ValueError("each row must be a permutation")
    return s.astype(np.intp, copy=False)


def _inputs(left, right, draws):
    s = _check(draws, 2)
    b, m = s.shape[1:]
    if len(left) != b or len(right) != b:
        raise ValueError("one left and right array per block required")
    if any(len(x) != m or len(y) != m for x, y in zip(left, right)):
        raise ValueError("invalid number of records")
    return s


def select(left, right, draws, rng):
    """Return only the retained, randomly relabeled blocks.

    Supply exactly two conditionally independent *joint* permutation draws.
    Use an independent NumPy Generator. Retain index i if the two draws
    agree on half of its rows or more. Match using the first draw. Keep
    neither the reorderings nor linkage scores as downstream inputs.
    """
    s = _inputs(left, right, draws)
    b, m = s.shape[1:]
    result = []
    keep = 2 * np.sum(s[0] == s[1], axis=1) >= m
    for i in range(b):
        if keep[i]:
            order = rng.permutation(m)
            x = np.asarray(left[i])[order]
            y = np.asarray(right[i])[s[0, i, order]]
            result.append(LinkedBlock(i, x, y))
    return tuple(result)


def select_rows(left, right, draws):
    """Keep each row where two posterior matchings agree, in left order.

    Return one block per input, including empty blocks. The learner sees
    the block counts and the pairs. Do not include row keys as features.
    Both draws must be independent given the anchor, as in select().
    """
    s, t = _inputs(left, right, draws)
    result = []
    for i in range(len(s)):
        j = np.flatnonzero(s[i] == t[i])
        x = np.asarray(left[i])[j]
        y = np.asarray(right[i])[s[i, j]]
        result.append(LinkedBlock(i, x, y))
    return tuple(result)


def row_diagnostic(draws):
    """Unbiased estimates of each block's row-average c_ij (1 - c_ij)."""
    s, t, u, v = _check(draws, 4)
    return np.mean((s == t) & (u != v), axis=1)


def overlap_diagnostic(draws):
    """An unbiased [0,1] estimate of C_i(1-C_i) for each block, given anchors."""
    s = _check(draws, 4)
    u = np.mean(s[0] == s[1], axis=1)
    v = np.mean(s[2] == s[3], axis=1)
    return u * (1 - v)


def diagnostic_interval(samples, alpha=0.05):
    """Simultaneous Hoeffding bounds for the max expected gap over blocks.

    Each row must be the output of overlap_diagnostic for one independent
    realization of the entire anchor experiment. Repeated draws at fixed
    anchors do not supply independent realizations of the anchor process.
    """
    z = np.asarray(samples, dtype=float)
    if (z.ndim != 2 or min(z.shape) < 1 or not 0 < alpha < 1
            or not np.all((z >= 0) & (z <= 1))):
        raise ValueError("invalid samples or confidence level")
    n, b = z.shape
    radius = np.sqrt(np.log(2 * b / alpha) / (2 * n))
    peak = z.mean(axis=0).max()
    # h(c) = sqrt(c)-c in [0,1/4]. Its square is at most c(1-c).
    # c(1-c) <= 2 h(c). Clamp to the range of h even on coverage failures.
    return (float(np.clip((peak - radius) / 2, 0, .25)),
            float(min(.25, np.sqrt(peak + radius))))
