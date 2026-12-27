"""Paired row extraction, the posterior diagnostic and count comparisons.

The first routine needs only two joint posterior samples. The optional
diagnostic uses a marginal matching matrix. Return rates in original
square-root count units, with the common sqrt(L/m) factor omitted.
"""

from dataclasses import dataclass
import math
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import eye, kron, vstack

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from select_blocks import LinkedBlock, _inputs, select_rows


def shuffled_rows(left, right, draws, rng):
    """Retain agreements and independently permute pairs in each block.

    A draw maps left indices to observed right indices. Supply two conditionally
    iid draws of the full tuple of permutations from the anchor alone, and
    an independent numpy.random.Generator. Never return the order or row keys.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError("provide an independent NumPy generator")
    output = []
    for block in select_rows(left, right, draws):
        order = rng.permutation(len(block.left))
        output.append(LinkedBlock(block.index, block.left[order], block.right[order]))
    return tuple(output)


@dataclass(frozen=True)
class File:
    """An observed count and two arrays. Only the first count slots are paired."""

    count: int
    left: np.ndarray
    right: np.ndarray


def recount(file, count, rng):
    """Convert a linked sample plus independent marginal slots to another count.

    This is the simulation kernel from the paper. It never synthesizes values.
    Its output approximates the target law in total variation. A count
    reduction can move previously paired records into the unpaired lists.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError("provide an independent NumPy generator")
    n, k, m = file.count, count, len(file.left)
    if (not all(isinstance(v, (int, np.integer)) and 0 <= v <= m for v in (n, k))
            or not m or len(file.right) != m):
        raise ValueError("incompatible counts and lists")
    n, k = int(n), int(k)
    x, y = np.array(file.left, copy=True), np.array(file.right, copy=True)
    if n < k:
        # Include k-n previously independent slots and hide their positions.
        order = rng.permutation(k)
        x[:k], y[:k] = x[order], y[order]
    elif n > k and n-k <= k:
        # Each extra right endpoint trades places with a distinct retained one.
        j = rng.permutation(k)[:n-k]
        y[j], y[k:n] = y[k:n].copy(), y[j].copy()
    # If n > 2k the crude product-distance bound suffices for the identity.
    return File(k, x, y)


def training_files(left, right, draws, rng):
    """Release a paired prefix and two extra lists without knowing the marginals.

    The delivered count is the number of agreements. If very few slots
    disagree, the kernel completes the matching and reassigns a random
    subset. There is no guarantee that an individual output pair is correct.
    The bound concerns the law of the entire sample. Never include source
    positions or linkage scores in the returned features.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError("provide an independent NumPy generator")
    s, t = _inputs(left, right, draws)
    b, m = s.shape
    result = []
    for i in range(b):
        x, y = np.asarray(left[i]), np.asarray(right[i])
        keep = s[i] == t[i]
        n = int(keep.sum())
        if (m-n)**2 <= m:
            order = rng.permutation(m)
            full = File(m, x[order], y[s[i, order]])
            result.append(recount(full, n, rng))
        else:
            agreed = rng.permutation(np.flatnonzero(keep))
            rest = np.flatnonzero(~keep)
            ix = np.r_[agreed, rng.permutation(rest)]
            iy = np.r_[s[i, agreed], rng.permutation(s[i, rest])]
            result.append(File(n, x[ix], y[iy]))
    return tuple(result)


def capped_value(residual, s):
    """Maximize residual dot w under l2 <= 1 and linf <= 1/s."""
    a = np.asarray(residual, dtype=float).ravel()
    if not math.isfinite(s) or s <= 0 or not np.all((a >= 0) & np.isfinite(a)):
        raise ValueError("nonnegative finite weights and positive scale required")
    r = np.sort(a[a > 0])[::-1]
    if len(r) <= s*s:
        return float(r.sum()/s)
    # Saturate the largest j entries and use all remaining squared norm
    # proportionally to the unsaturated entries. Scale to avoid underflow.
    r0 = r[0]
    tail = r/r0
    squares = np.cumsum(tail[::-1]**2)[::-1]
    stop = min(len(r), math.floor(s*s)+1)
    candidates = np.flatnonzero(tail[:stop]**2 * (s*s-np.arange(stop)) <= squares[:stop])
    if not len(candidates):
        raise ArithmeticError("no optimal saturation point")
    j = int(candidates[0])
    return float(r[:j].sum()/s + r0*math.sqrt(max(0., 1-j/(s*s))*squares[j]))


def diagnostic(matrix):
    """Return (s,D) for a square marginal matrix of assignment probabilities.

    Average D over independent anchors before maximizing across blocks.
    This does not estimate, or validate, the matching model.
    """
    p = np.asarray(matrix, dtype=float)
    if (p.ndim != 2 or p.shape[0] != p.shape[1] or not len(p)
            or not np.all((p >= 0) & (p <= 1))
            or not all(np.allclose(p.sum(axis=j), 1, atol=1e-10, rtol=0)
                       for j in (0, 1))):
        raise ValueError("a nonempty doubly stochastic matrix is required")
    s = math.sqrt(np.sum(p*p))
    return s, capped_value(p*(1-p), s)


def _law(counts, masses):
    x, p = np.asarray(counts, dtype=float), np.asarray(masses, dtype=float)
    if (x.ndim != 2 or min(x.shape) < 1 or p.shape != (len(x),)
            or not np.all(np.isfinite(x) & (x >= 0) & (x == np.floor(x)))
            or not np.all(p >= 0) or not abs(p.sum()-1) < 1e-12):
        raise ValueError("need rows of counts and probability masses")
    return np.sqrt(x), p / p.sum()


def count_costs(source, p, target, q):
    """Directed costs and W1 on two small count laws with b columns each."""
    x, p = _law(source, p)
    y, q = _law(target, q)
    if x.shape[1] != y.shape[1]:
        raise ValueError("block counts must agree")
    n, k = len(x), len(y)
    delta = y[None, :, :] - x[:, None, :]
    metric = np.abs(delta).sum(axis=2).ravel()
    eq = vstack([kron(eye(n), np.ones((1, k))),
                 kron(np.ones((1, n)), eye(k))], format="csr")
    sol = linprog(metric, A_eq=eq, b_eq=np.r_[p, q], bounds=(0, None), method="highs")
    if not sol.success or np.max(np.abs(eq @ sol.x - np.r_[p, q])) > 1e-8:
        raise ArithmeticError("transport problem could not be solved")
    forward = float(np.sum(sol.x * np.maximum(delta, 0).sum(axis=2).ravel()))
    backward = float(np.sum(sol.x * np.maximum(-delta, 0).sum(axis=2).ravel()))
    if abs(forward+backward-sol.fun) > 1e-7:
        raise ArithmeticError("transport identity failed")
    return forward, backward, float(sol.fun)
