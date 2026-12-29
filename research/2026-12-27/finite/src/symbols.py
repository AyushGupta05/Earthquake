"""Coding two drawn matchings through one shuffled, marked matching.

Use selected_file/selected_vote with public s rows (3+12*s symbols).
Use complete_file/restore for exact reconstruction in randomly renamed
coordinates (8*m symbols). The analogous pair profile_file/restore_profile
uses m//2 + O(sqrt(m)) symbols when at least ceil(m/2) edges agree.
For decisions alone use compressed_file/compressed_vote with compressed_size.
A mark is not a privacy safeguard. All pairing
and coding decisions are made before the task values can be consulted.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, isqrt

import numpy as np

from flagged import _input
from learning import _integer, _vector
from sharp import _matrix_vote, disputed_weight


@dataclass(frozen=True)
class Marked:
    left: np.ndarray
    right: np.ndarray
    marks: np.ndarray


def _complete(a):
    free = np.ones(len(a), dtype=bool)
    free[a[a >= 0]] = False
    b = a.copy()
    b[b < 0] = np.flatnonzero(free)
    return b


def _traversal(arcs):
    """Directed partial permutation. Tokens 0 continue, 1 stop, 2 close."""
    touched = arcs >= 0
    incoming = np.zeros(len(arcs), dtype=bool)
    incoming[arcs[touched]] = True
    seen = np.zeros(len(arcs), dtype=bool)
    for starts in (touched & ~incoming, touched & incoming):
        for first in np.flatnonzero(starts):
            if seen[first]:
                continue
            i = first
            while True:
                seen[i] = True
                j = arcs[i]
                if j < 0 or j == first:
                    yield i, 1 if j < 0 else 2
                    break
                yield i, 0
                i = j


def _encode(draws, rows):
    """None for both completed draws. Otherwise keep common edges and
    second-draw alternatives on the given rows, including loops on fills.
    """
    a, b = draws
    first = _complete(a)
    inv = np.empty_like(a)
    inv[first] = np.arange(len(a))
    if rows is None:
        arcs = inv[_complete(b)]
        marks = np.empty_like(a)
        for rank, (i, tag) in enumerate(_traversal(arcs)):
            marks[i] = 8*rank+4*(tag == 2)+2*int(a[i] >= 0)+int(b[i] >= 0)
    else:
        shared = (a >= 0) & (a == b)
        show = np.zeros(len(a), dtype=bool)
        show[rows] = True
        show &= (b >= 0) & ~shared
        arcs = np.where(show, inv[b], -1)
        marks = np.where(shared, 0, np.where(a >= 0, 1, 2))
        for rank, (i, tag) in enumerate(_traversal(arcs)):
            marks[i] = 3+6*rank+2*tag+int(a[i] < 0)
    return first, marks


def _shown(left, right, samples, rng, rows):
    if len(samples) != 2:
        raise ValueError("two draws required")
    first, marks = _encode(samples, rows)
    order = rng.permutation(len(first))
    return Marked(np.asarray(left)[order], np.asarray(right)[first[order]], marks[order])


def _budget(m, s):
    if not _integer(s) or not 0 <= int(s) <= m:
        raise ValueError("integer row budget in [0,m] required")
    return int(s)


def selected_file(left, right, draws, rng, *, s):
    """Send the first draw and a sample of second-draw alternatives."""
    samples, _ = _input(left, right, draws, rng, None)
    m = len(left)
    s = _budget(m, s)
    rows = rng.choice(m, size=s, replace=False)
    return _shown(left, right, samples, rng, rows)


def complete_file(left, right, draws, rng):
    """Encode all of both draws with a rank and three bits per pair."""
    samples, _ = _input(left, right, draws, rng, None)
    return _shown(left, right, samples, rng, None)


def _decode(marks, s):
    m = len(marks)
    limit = 8*m if s is None else 3+12*s
    z = np.asarray(marks)
    if (m < 2 or z.shape != (m,) or z.dtype.kind not in "iu"
            or np.any(z < 0) or np.any(z >= limit)):
        raise ValueError("invalid marks")
    z = z.astype(np.intp, copy=False)
    indices = np.arange(m)
    if s is None:
        order = np.argsort(z)
        rank = z[order]//8
        stop = (z[order]//4 % 2)*2
        a = np.where(z//2 % 2, indices, -1)
        b = np.full(m, -1, dtype=np.intp)
    else:
        moving = indices[z >= 3]
        order = moving[np.argsort(z[moving])]
        rank = (z[order]-3)//6
        stop = (z[order]-3)//2 % 3
        a = np.where((z == 2) | ((z >= 3) & ((z-3) % 2 == 1)), -1, indices)
        b = np.where(z == 0, indices, -1)
        if int(np.count_nonzero(stop != 1)) > s:
            raise ValueError("too many alternatives")
    if len(order) and (stop[-1] == 0 or np.any(rank != indices[:len(order)])):
        raise ValueError("bad traversal")
    start = 0
    for l, (i, end) in enumerate(zip(order, stop)):
        if end == 1 and l == start:
            raise ValueError("empty path")
        if end != 1 and (s is not None or z[i] % 2):
            b[i] = order[start if end else l+1]
            if s is not None and b[i] == a[i]:
                raise ValueError("duplicate first-draw edge")
        if end:
            start = l+1
    return np.stack((a, b))


def selected_vote(file, rng, *, s, center=True, allow_misses=False):
    """Use common edges once and every available disputed edge equally."""
    m = len(file.left)
    if len(file.marks) != m or type(center) is not bool or type(allow_misses) is not bool:
        raise ValueError("inconsistent size or centering choice")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("supply an independent NumPy Generator")
    s = _budget(m, s)
    draws = _decode(file.marks, s)
    x, y = _vector(file.left, m, True), _vector(file.right, m, True)
    w = disputed_weight(m, 1)*m/(m+s)
    return _matrix_vote(x, y, draws, center, rng, w, allow_misses=allow_misses)


def restore(file, rng):
    """New positions only. Return the two lists and both draws."""
    return _rename(file, rng, _decode(file.marks, None))


def _rename(file, rng, draws):
    if not isinstance(rng, np.random.Generator):
        raise TypeError("supply an independent NumPy Generator")
    m = len(file.marks)
    if len(file.left) != m or len(file.right) != m:
        raise ValueError("inconsistent lengths")
    left, right = rng.permutation(m), rng.permutation(m)
    inv = np.empty(m, dtype=np.intp)
    inv[right] = np.arange(m)
    remapped = np.where(draws < 0, -1, inv[draws])
    return np.asarray(file.left)[left], np.asarray(file.right)[right], remapped[:, left]


def _shape(m):
    d = m//2
    h = isqrt(d-1)+1
    return d, h, d//(h+1)


def profile_size(m):
    """Sufficient number of symbols, valid for all integers m >= 2."""
    if not _integer(m) or int(m) < 2:
        raise ValueError("integer list size at least two required")
    d, h, g = _shape(int(m))
    return d+1+10*(h+g)


def _parts(samples, shared):
    """List the nontrivial alternating components and the two isolated sets."""
    _, m = samples.shape
    edges = np.full((2, 2*m), -1, dtype=np.intp)
    for color, a in enumerate(samples):
        left = np.flatnonzero((a >= 0) & ~shared)
        right = m+a[left]
        edges[color, left], edges[color, right] = right, left
    degrees = (edges >= 0).sum(axis=0)
    seen = np.zeros(2*m, dtype=bool)
    seen[:m] = shared
    seen[m+samples[0, shared]] = True
    components = []
    for cycle in (False, True):
        starts = np.flatnonzero(degrees[:m] == 2) if cycle else np.flatnonzero(degrees == 1)
        for i in starts:
            if seen[i]:
                continue
            color = int(edges[0, i] < 0)
            kind = 4 if cycle else 2*int(i >= m)+color
            walk = []
            while i >= 0 and not seen[i]:
                seen[i] = True
                walk.append(int(i))
                i = edges[color, i]
                color = 1-color
            j, rem = divmod(len(walk), 2)
            components.append((j, 2*kind+rem, walk))
    return sorted(components), np.flatnonzero(~seen[:m]), np.flatnonzero(~seen[m:])


def _compact(samples, *, payload=None):
    _, m = samples.shape
    d, h, g = _shape(m)
    shared = (samples[0] >= 0) & (samples[0] == samples[1])
    common = np.flatnonzero(shared if payload is None else payload)
    if len(common) < m-d:
        raise ValueError("too few common pairs")
    components, last_left, last_right = _parts(samples, shared)
    left, right, code = [], [], []
    ordinal = 0
    for j, shape, walk in components:
        if j <= h:
            code.append(d+1+10*(j-1)+shape)
        else:
            code.extend([d+1+10*(h+ordinal)+shape]*j)
            ordinal += 1
        left.extend(i for i in walk if i < m)
        right.extend(i-m for i in walk if i >= m)
    left.extend(last_left)
    right.extend(last_right)
    assert ordinal <= g and len(code) <= len(common)
    assert len(left) == len(right) == m-int(shared.sum())
    route = samples[0].copy()
    route[left] = right
    marks = np.full(m, d, dtype=np.intp)
    marks[left] = np.arange(len(left))
    marks[common[:len(code)]] = code
    return route, marks


def profile_file(left, right, draws, rng):
    """Use the common pairs to describe all alternating components."""
    samples, _ = _input(left, right, draws, rng, None)
    if len(samples) != 2:
        raise ValueError("two draws required")
    route, marks = _compact(samples)
    order = rng.permutation(len(left))
    return Marked(np.asarray(left)[order], np.asarray(right)[route[order]], marks[order])


def _unpack(marks):
    m = len(marks)
    limit = profile_size(m)
    d, h, _ = _shape(m)
    marks = np.asarray(marks)
    if (marks.shape != (m,) or marks.dtype.kind not in "iu"
            or np.any(marks < 0) or np.any(marks >= limit)):
        raise ValueError("invalid profile marks")
    marks = marks.astype(np.intp, copy=False)
    order = np.argsort(marks)
    ranks = order[marks[order] < d]
    if not np.array_equal(marks[ranks], np.arange(len(ranks))):
        raise ValueError("position ranks must be consecutive")
    common = order[len(ranks):]
    out = np.full((2, m), -1, dtype=np.intp)
    out[:, common] = common
    parts = []
    ordinal = 0
    counts = np.bincount(marks[marks > d]-d-1)
    for i in np.flatnonzero(counts):
        k, shape = divmod(int(i), 10)
        count = int(counts[i])
        if k < h:
            parts.extend([(k+1, shape)]*count)
        else:
            if k != h+ordinal or count <= h:
                raise ValueError("invalid long component")
            parts.append((count, shape))
            ordinal += 1
    used = [0, 0]
    for j, shape in parts:
        kind, odd = divmod(shape, 2)
        cycle = kind == 4
        if cycle and (odd or j < 2):
            raise ValueError("invalid alternating cycle")
        side, color = (0, 0) if cycle else divmod(kind, 2)
        walk = []
        for _ in range(2*j+odd):
            if used[side] >= len(ranks):
                raise ValueError("component size exceeds release")
            walk.append(ranks[used[side]])
            used[side] += 1
            side = 1-side
        if cycle:
            walk.append(walk[0])
        side = 0 if cycle else kind//2
        for x, y in zip(walk, walk[1:]):
            row, col = (x, y) if not side else (y, x)
            out[color, row] = col
            side, color = 1-side, 1-color
    # Remaining ranks are isolated on each side.
    return out


def restore_profile(file, rng):
    """Recover both partial matchings up to fresh independent relabelings."""
    return _rename(file, rng, _unpack(file.marks))


# Parameters certified by verify_ratio.py. Each non-rank symbol on the
# dropped positions says whether the first-draw link is real.
CAP = Fraction(901, 2000)
SHRINK = Fraction(9981, 10000)


def _limit(m):
    return min(m//2, ceil(CAP*m))


def _keep_rate(m, disputed):
    if disputed <= _limit(m):
        return Fraction(1)
    return 2*CAP*(m//2)/disputed


def compressed_size(m):
    """Decision only. For exact graph recovery use profile_size."""
    return profile_size(m)-int(m)//2+_limit(int(m))+2


def _block_sample(samples, rng):
    """Keep whole randomly selected blocks in the completed cycle order."""
    a, b = samples
    m = len(a)
    shared = (a >= 0) & (a == b)
    count = m-int(shared.sum())
    if count <= _limit(m):
        return ~shared
    first = _complete(a)
    inverse = np.empty_like(a)
    inverse[first] = np.arange(m)
    cycles = inverse[_complete(b)]
    order = np.array([i for i, _ in _traversal(cycles) if not shared[i]], dtype=np.intp)
    width = isqrt(m-1)+1
    total = count//width
    blocks = order[:total*width].reshape(total, width)
    n = int(_keep_rate(m, count)*total)
    keep = np.zeros(m, dtype=bool)
    keep[blocks[rng.choice(total, size=n, replace=False)]] = True
    return keep


def _compress(samples, rng):
    a, b = samples
    m = len(a)
    shared = (a >= 0) & (a == b)
    keep = _block_sample(samples, rng)
    omit = ~keep & ~shared
    # Keep real second edges only inside the retained rectangle.
    first = _complete(a)
    outside = np.zeros(m, dtype=bool)
    outside[first[omit]] = True
    shown = samples.copy()
    shown[1, (b >= 0) & outside[b]] = -1
    # Temporary placeholders never carry the component description.
    shown[:, omit] = first[omit]
    route, marks = _compact(shown, payload=shared)
    marks[marks >= m//2] -= m//2-_limit(m)
    marks[omit] = compressed_size(m)-2+(a[omit] < 0).astype(np.intp)
    return route, marks


def compressed_file(left, right, draws, rng):
    """Encode both assignments on a random collection of cycle blocks."""
    samples, _ = _input(left, right, draws, rng, None)
    if len(samples) != 2:
        raise ValueError("two draws required")
    route, marks = _compress(samples, rng)
    order = rng.permutation(len(left))
    return Marked(np.asarray(left)[order], np.asarray(right)[route[order]], marks[order])


def _expand(marks):
    m = len(marks)
    limit = compressed_size(m)
    z = np.asarray(marks)
    if (z.shape != (m,) or z.dtype.kind not in "iu"
            or np.any(z < 0) or np.any(z >= limit)):
        raise ValueError("invalid compressed marks")
    z = z.astype(np.intp, copy=True)
    omit = z >= limit-2
    fake = z == limit-1
    z[z >= _limit(m)] += m//2-_limit(m)
    z[omit] = m//2
    draws = _unpack(z)
    draws[0, fake] = -1
    draws[1, omit] = -1
    count = int((omit | (z < m//2)).sum())
    if count > m//2:
        raise ValueError("too few common pairs")
    return draws, _keep_rate(m, count)


def _weight_for_rate(m, rate):
    w = disputed_weight(m, 2)/(1+rate)
    return w if rate == 1 else SHRINK*w


def compressed_vote(file, rng, *, center=True):
    """Attain the direct leading error without reconstructing every graph."""
    m = len(file.left)
    if len(file.marks) != m or type(center) is not bool:
        raise ValueError("inconsistent size or centering choice")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("supply an independent NumPy Generator")
    draws, keep_rate = _expand(file.marks)
    x, y = _vector(file.left, m, True), _vector(file.right, m, True)
    weight = _weight_for_rate(m, keep_rate)
    return _matrix_vote(x, y, draws, center, rng, weight)
