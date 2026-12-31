"""Pool predictions and labels on cycles of sampled assignments.

No fitting, key fields or true edges. A proposal maps original left positions
to original right positions. Inputs use signs (-1,+1), rows by candidate.
This interface constrains what a learner observes. It is not a privacy system.
"""
from dataclasses import dataclass
from operator import index

import numpy as np


def _positive(k):
    if isinstance(k, (bool, np.bool_)) or index(k) < 1:
        raise ValueError("expected a positive integer")
    return index(k)


def _permutation(values, m):
    p = np.asarray(values)
    if (p.shape != (m,) or m == 0 or p.dtype.kind not in "iu"
            or p.min() < 0 or p.max() >= m):
        raise ValueError("expected a nonempty zero-based permutation")
    p = p.astype(np.intp, copy=False)
    if not np.all(np.bincount(p, minlength=m) == 1):
        raise ValueError("repeated position")
    return p


def components(q, r=None):
    """Minimum left index of each cycle (or orbit) for relative proposals.

    Internal routine for validated permutations. For one permutation the scan
    doubles the covered distance on each pass. With two, propagate minima to
    a fixed point. The study checks both against a graph traversal.
    """
    a = np.arange(len(q))
    if r is None:
        jump = q
        for _ in range((len(q)-1).bit_length()):
            a = np.minimum(a, a[jump])
            jump = jump[jump]
    else:
        while True:
            u = np.minimum(a, np.minimum(a[q], a[r]))
            u = u[u]
            if np.array_equal(a, u):
                break
            a = u
    return a


def _relative(first, other):
    inv = np.empty_like(first)
    inv[first] = np.arange(len(first))
    return inv[_permutation(other, len(first))]


def _mark(part, size, take, start):
    # The representatives are already in increasing row order.
    ids = np.flatnonzero(size > 1)
    ids = ids[np.argsort(-size[ids], kind="stable")[:take]]
    lookup = np.zeros(len(size), dtype=np.intp)
    lookup[ids] = np.arange(start, start+len(ids))
    return lookup[part]


@dataclass(frozen=True)
class Plan:
    """Service only. Keep the first n proposed pairs. Never send this object."""
    first: np.ndarray
    marks: np.ndarray
    symbols: int
    orbit: bool = False

    @property
    def n(self):
        return len(self.marks)


def plan(first, second, symbols):
    """Make routing decisions before consulting any predictions or labels."""
    k = _positive(symbols)
    p = _permutation(first, len(first)).copy()
    q = _relative(p, second)
    agree = q == np.arange(len(p))
    if k == 1:
        return Plan(p, np.zeros(len(p)-int(agree.sum())//2, dtype=np.intp), k)
    part = components(q)
    marks = _mark(part, np.bincount(part), k-2, 2)
    marks[agree] = 1
    return Plan(p, marks, k)


@dataclass(frozen=True)
class File:
    """Analyst observations. Positions in distinct unused lists are unrelated."""
    paired_predictions: np.ndarray
    paired_labels: np.ndarray
    marks: np.ndarray
    extra_predictions: np.ndarray
    extra_labels: np.ndarray
    symbols: int
    orbit: bool = False


def _signs(values, ndim):
    z = np.asarray(values)
    if (z.ndim != ndim or z.dtype.kind not in "iuf"
            or not np.all((z == 1) | (z == -1))):
        raise ValueError("expected a sign array")
    return z.astype(float, copy=False)


def _release(route, x, labels, rng):
    y = _signs(labels, 1)
    n = route.n
    m = len(route.first)
    if x.ndim != 2 or len(x) != m or len(y) != m or x.shape[1] == 0:
        raise ValueError("inconsistent file dimensions")
    keep = rng.permutation(n)
    u = n+rng.permutation(m-n)
    v = n+rng.permutation(m-n)
    return File(x[keep], y[route.first[keep]], route.marks[keep],
                x[u], y[route.first[v]], route.symbols, route.orbit)


def release(route, predictions, labels, rng):
    """Use fresh private randomness, independently of the proposals and data."""
    return _release(route, _signs(predictions, 2), labels, rng)


def release_features(route, features, labels, rng):
    """Send a feature matrix in place of predictions to train a new classifier.

    Inputs must omit record keys and must be independent of the routing
    randomization. The shuffles are not a de-identification guarantee.
    """
    if route.orbit:
        raise ValueError("use a two-proposal plan for training")
    return _release(route, np.asarray(features), labels, rng)


def _rows(file):
    x = np.asarray(file.paired_predictions)
    x0 = np.asarray(file.extra_predictions)
    y = _signs(file.paired_labels, 1)
    y0 = _signs(file.extra_labels, 1)
    k = _positive(file.symbols)
    z = np.asarray(file.marks)
    n, d = x.shape
    m = n+len(y0)
    if (file.orbit or min(n, d) < 1 or len(y) != n or x0.shape != (m-n, d)
            or z.shape != (n,) or z.dtype.kind not in "iu" or z.min() < 0
            or z.max() >= min(k, m+2) or (k > 1 and m != n)
            or (k == 1 and 2*n < m)):
        raise ValueError("inconsistent released file")
    x = np.concatenate([x, x0])
    if m == 1:
        return x, np.zeros(1, dtype=np.int64), 1, 0, 0
    z = z.astype(np.intp, copy=False)
    h = np.count_nonzero(z == 1) if k > 1 else 2*(m-n)
    total = int(y.sum()+y0.sum())
    # For distinguished cycles use the centered label sum at every row.
    # For ordinary and agreement marks use the row's own centered label.
    sizes = np.bincount(z)
    # Keep m times the centered sums as integers for exact zero votes.
    dtype = np.int64 if 4*m**3 < 2**63 else object
    s = np.where(z > 1, sizes[z], 1).astype(dtype)
    sums = np.bincount(z, weights=y)
    v = np.zeros(m, dtype=dtype)
    v[:n] = m*np.where(z > 1, sums[z], y).astype(np.int64).astype(dtype)-s*total
    length = n+sum(int(s)*(int(s)-1) for s in sizes[2:])
    return x, v, length, h, total


def _coefficients(v, length, h, total):
    """Signed weights as integer numerators and a shared denominator."""
    m = len(v)
    if m == 1:
        return np.zeros(1, dtype=np.int64), 1
    # |v_i| <= 2*m**2. Each coefficient is bounded by 5*m**4.
    if 5*m**4 >= 2**63:
        v = v.astype(object)
    z = (m-1)*(m*v-int(v.sum()))+(h-1)*length*total
    return z, (m-1)*m*m*length


def _as_float(z, den):
    if z.dtype.kind == "O":
        return np.fromiter((int(t)/den for t in z), float, len(z))
    return z.astype(float)/den


def training_data(file):
    """Return features, pseudo-labels and nonnegative sample weights.

    Exact empirical minimization of weighted zero-one loss is equivalent to
    maximizing the corrected score. Fitting another loss is a separate choice.
    A file of zero total weight makes all classifiers tie. Weights returned
    to third-party learners are floats, so use choose for exact pool ties.
    """
    x, v, length, h, total = _rows(file)
    z, den = _coefficients(v, length, h, total)
    return x, np.where(z < 0, -1, 1), _as_float(np.abs(z), den)


def _scores(file):
    x, v, length, h, total = _rows(file)
    p = _signs(x, 2).astype(np.int64)
    m = len(p)
    if m == 1:
        return [0]*p.shape[1], 1
    # The dot products are bounded by 2*m**3. Complete the products of
    # totals as Python integers to avoid overflow and tie-breaking noise.
    u = int(v.sum())
    den = (m-1)*m*m*length
    return [((m-1)*(m*int(dot)-int(a)*u)+(h-1)*length*int(a)*total)
            for dot, a in zip(p.T @ v, p.sum(axis=0))], den


def score(file):
    """Rank by decreasing scores. No knowledge of G or b is required.

    For fixed candidates with at least two symbols and equal group sizes
    the expected difference equals the clean accuracy gap times
    2*(G-1)/(m-1), for m > 1. These are not probabilities. A marked square
    costs linear time per candidate, regardless of the number of cross pairs.
    """
    z, den = _scores(file)
    return np.array([int(t)/den for t in z])


def choose(file, rng, tolerance=0.):
    """Select uniformly over exact maximizers or within the given tolerance."""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("invalid tolerance")
    z, den = _scores(file)
    num, scale = float(tolerance).as_integer_ratio()
    cutoff = max(z)-(num*den)//scale
    return int(rng.choice([j for j, val in enumerate(z) if val >= cutoff]))


def equal_weights(first, second, labels):
    """Main two-proposal score with direct access and equal group sizes.

    Pass signed labels in original right order. Returns signed weights
    in original left order. Use the sign as a pseudo-label and absolute
    value as sample weight. For unequal groups use direct_weights instead.
    """
    y = _signs(labels, 1)
    m = len(y)
    p = _permutation(first, m)
    q = _relative(p, second)
    h = int(np.count_nonzero(q == np.arange(m)))
    part = components(q)
    dtype = np.int64 if 4*m**3 < 2**63 else object
    size = np.bincount(part)[part].astype(dtype)
    sums = np.bincount(part, weights=y[p])[part].astype(np.int64).astype(dtype)
    total = int(y.sum())
    z, den = _coefficients(m*sums-size*total, int(size.sum()), h, total)
    return _as_float(z, den)


def orbit_plan(first, second, third, symbols):
    """Three proposals, fair signs only. Reserve 0 and pool each other mark.

    This separate sign test does not need the agreement count. Its positive
    marks must be read with orbit_vote(), not score().
    """
    k = _positive(symbols)
    p = _permutation(first, len(first)).copy()
    part = components(_relative(p, second), _relative(p, third))
    marks = _mark(part, np.bincount(part), k-1, 1)
    return Plan(p, marks, k, orbit=True)


def orbit_vote(file):
    """Uncentered three-proposal sign votes. Use fair ties at zero."""
    x = _signs(file.paired_predictions, 2)
    y = _signs(file.paired_labels, 1)
    z = np.asarray(file.marks)
    if (not file.orbit or len(x) != len(y)
            or len(file.extra_labels) or len(file.extra_predictions)
            or z.shape != y.shape or z.dtype.kind not in "iu" or len(y) == 0
            or z.min() < 0 or z.max() >= min(_positive(file.symbols), len(y)+1)):
        raise ValueError("inconsistent orbit file")
    z = z.astype(np.intp, copy=False)
    sums = np.bincount(z, weights=y)
    return (x*np.where(z > 0, sums[z], y)[:, None]).sum(axis=0)


def direct_weights(first, second, labels, third=None):
    """Direct-access variant for unequal group sizes, Appendix A.3.

    Return signed weights in original left coordinates. Use sign and absolute
    magnitude for weighted classification. With two proposals every entry of
    a cycle square weighs one. With three each row averages its whole orbit.
    This differs from equal_weights even on finite equal-size samples.
    """
    y = _signs(labels, 1)
    m = len(y)
    p = _permutation(first, m)
    q = _relative(p, second)
    if m == 1:
        return np.zeros(m)
    h = np.count_nonzero(q == np.arange(m))
    part = components(q, None if third is None else _relative(p, third))
    size = np.bincount(part)[part]
    d = y.mean()
    sums = np.bincount(part, weights=y[p]-d)[part]
    if third is None:
        mass, estimate = int(size.sum()), (m+h)/2
    else:
        mass, estimate = m, h
        sums /= size
    factor = (m*estimate-mass)/(m-1)
    return (sums-sums.mean())/m+factor*d/(m*m)
