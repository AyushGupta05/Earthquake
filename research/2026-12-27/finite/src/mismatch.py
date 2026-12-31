"""Sign decisions for an inaccurate assignment sampler (Appendix L).

Pass independent draws as a t by m array. Use -1 for a missing endpoint.
Keep all coins private, exposing only the returned file. The discrepancy
is a promise which cannot be validated here. The small-error binary rule
is near_file and near_vote in flagged.py.
"""
from fractions import Fraction
from math import ceil, floor, isqrt

import numpy as np

from directional import _release
from flagged import _input, _parameters, _send
from learning import _below, _fraction, _integer, _vector


def _majorities(samples):
    """Strict majority edges in left position order, with their hit counts."""
    t, m = samples.shape
    leader = np.zeros(m, dtype=np.intp)
    n = np.zeros(m, dtype=np.intp)
    for row in samples:
        leader = np.where(n == 0, row, leader)
        n += np.where(leader == row, 1, -1)
    n.fill(0)
    for row in samples:
        n += leader == row
    return [(i, int(j), int(n[i])) for i, j in enumerate(leader)
            if j >= 0 and n[i] > t//2]


def _boundary(t, radius):
    """Return center, denominator, bandwidth and level count."""
    if isinstance(radius, (bool, np.bool_)):
        raise ValueError("radius must be in [1/4,1]")
    radius = _fraction(radius)
    if not Fraction(1, 4) <= radius <= 1:
        raise ValueError("radius must be in [1/4,1]")
    r = isqrt(t)
    z = 4*(1+isqrt(max(0, (t-1).bit_length()-1)))
    return 1-radius, r, Fraction(z, r), z.bit_length()


def _selection(samples, rule, radius):
    t, m = samples.shape
    edges = _majorities(samples)
    if rule == "fixed":
        k = (m+1)//2
        top = sorted(edges, key=lambda e: -e[2])[:k]
        left, right = {i for i, _, _ in top}, {j for _, j, _ in top}
        if len(top) < k:
            x = [i for i in range(m) if i not in left]
            y = [j for j in range(m) if j not in right]
            top.extend((x[a], y[a], 0) for a in range(k-len(top)))
        return top
    if rule == "small":
        return [e for e in edges if 8*e[2] >= 7*t]
    if rule == "subcritical":
        return [e for e in edges if 4*e[2] >= 3*t]
    if rule == "boundary":
        a, _, h, _ = _boundary(t, radius)
        return [e for e in edges if e[2] >= t*(a-h)]
    raise ValueError("unknown selection rule")


def plain_file(left, right, draws, rng, *, rule, radius=Fraction(1, 4)):
    """Choose fixed, small (7/8), subcritical (3/4), or boundary (uses radius)."""
    samples, _ = _input(left, right, draws, rng, None)
    edges = _selection(samples, rule, radius)
    return _release(left, right, [e[0] for e in edges],
                    [e[1] for e in edges], rng)


def _parts(file, rng, flagged, *, split=True):
    if not isinstance(rng, np.random.Generator):
        raise TypeError("supply an independent NumPy Generator")
    m = len(file.left)
    if m < 2 or not _integer(file.count) or not 0 <= int(file.count) <= m:
        raise ValueError("invalid count")
    n = int(file.count)
    flags = np.asarray(file.secondary) if flagged else np.zeros(n, dtype=bool)
    if (flags.dtype.kind != 'b' or flags.shape != (n,)
            or (split and int(flags.sum()) > (n+1)//2)):
        raise ValueError("invalid flags")
    return (_vector(file.left, m, True), _vector(file.right, m, True),
            flags, n, int(flags.sum()))


def _vote(parts, decrease, rng):
    x, y, flags, n, _ = parts
    h, amount = decrease.denominator, decrease.numerator
    score = sum((h-amount if flags[i] else h)*int(x[i])*int(y[i])
                for i in range(n))
    return 1 if _below(rng, 2*h) < h+score else -1


def plain_vote(file, rng):
    return _vote(_parts(file, rng, False), Fraction(0), rng)


def _half(n, rng):
    return range(n//2) if _below(rng, 2) == 0 else range(n//2, n)


def _decrease(r, j):
    return min(Fraction(1, 2), Fraction(512*4**j, r))


def _encode(n, j, levels):
    """Clear fewer than levels flags, keeping the matched pairs."""
    return max(0, n-(n-j) % levels)


def _flags(edges, t, grid, rng):
    a, r, _, levels = grid
    # A nonzero uniform L-bit ticket's trailing zero count has unconditional
    # mass 2^(-j-1) at j. The all-zero ticket means no level.
    ticket = _below(rng, 1 << levels)
    if not ticket:
        return []
    j = (ticket & -ticket).bit_length()-1
    limit = t*(a-Fraction(1 << j, r))
    target = [edges[k][0] for k in _half(len(edges), rng)
              if edges[k][2] <= limit]
    return target[:_encode(len(target), j, levels)]


def _transmit(left, right, edges, target, rng):
    columns = np.full(len(left), -1, dtype=np.intp)
    flags = np.zeros(len(left), dtype=bool)
    for i, j, _ in edges:
        columns[i] = j
    flags[target] = True
    return _send(left, right, columns, flags, rng)


def boundary_file(left, right, draws, rng, *, radius=Fraction(1, 4)):
    """Binary rule for a maximum edge probability discrepancy bound >=1/4."""
    samples, _ = _input(left, right, draws, rng, None)
    t = len(samples)
    edges = _selection(samples, "boundary", radius)
    flags = _flags(edges, t, _boundary(t, radius), rng)
    return _transmit(left, right, edges, flags, rng)


def boundary_vote(file, t, rng, *, radius=Fraction(1, 4)):
    """Recover the level from the flag count and use independent jitter."""
    _, t, _ = _parameters(len(file.left), t, None)
    a, r, h, levels = _boundary(t, radius)
    parts = _parts(file, rng, True)
    b = parts[-1]
    if not b:
        return _vote(parts, Fraction(0), rng)
    j = b % levels
    lo = max(t//2+1, ceil(t*(a-h)))
    hi = floor(t*(a-Fraction(1 << j, r)))
    if hi < lo:
        raise ValueError("impossible hit count for the encoded level")
    return _vote(parts, _decrease(r, j), rng)


def _joint_targets(edges, samples, cutoff):
    """Maximal matching among incompatible retained links, in row order."""
    t, m = samples.shape
    excess = len(edges)-(m+1)//2
    if excess <= 0:
        return set()
    low = [(i, j) for i, j, n in edges if 100*(t-n) >= 11*t]
    allowed = floor(cutoff*t)
    flags = set()
    for a, (i, j) in enumerate(low):
        if i in flags:
            continue
        missing = samples[:, i] != j
        for u, v in low[a+1:]:
            if u not in flags and np.count_nonzero(
                    missing | (samples[:, u] != v)) > allowed:
                flags.update((i, u))
                break
    pairs = len(flags)//2
    if pairs > excess:  # impossible on the good event
        return set()
    if len(low)-2*pairs <= excess-pairs:
        flags.update(i for i, _ in low)
    return flags


def joint_file(left, right, draws, rng, *, cutoff=Fraction(13, 50)):
    """Use a rational cutoff strictly between the TV bound and delta_c.

    The default 0.26 covers radius 1/4 at all admissible signal strengths.
    The graph test costs O(t |L|^2) time for the ambiguous subset L.
    """
    samples, _ = _input(left, right, draws, rng, None)
    if isinstance(cutoff, (bool, np.bool_)):
        raise ValueError("cutoff must lie in (0,1/2)")
    tau = _fraction(cutoff)
    if not 0 < tau < Fraction(1, 2):
        raise ValueError("cutoff must lie in (0,1/2)")
    t = len(samples)
    edges = [e for e in _majorities(samples) if t-e[2] <= tau*t]
    target = _joint_targets(edges, samples, tau)
    return _transmit(left, right, edges, sorted(target), rng)


def _surd_sign(a, b):
    """Return the sign of a + b sqrt(2) for integer coefficients."""
    if not b or not a or (a > 0) == (b > 0):
        return int(a+b > 0)-int(a+b < 0)
    # The two nonzero magnitudes cannot tie.
    return 1 if (a*a > 2*b*b) == (a > 0) else -1


def _surd_vote(a, b, rng):
    """Return +1 with clipped probability (a+b sqrt(2))/4, using fair bits."""
    scale, prefix = 1, 0
    while True:
        if _surd_sign(scale*a-4*prefix, scale*b) <= 0:
            return -1
        if _surd_sign(scale*a-4*(prefix+1), scale*b) >= 0:
            return 1
        prefix = 256*prefix+_below(rng, 256)
        scale *= 256


def joint_vote(file, rng):
    """Weight flags by 1/sqrt(2) and jitter at the more common weight."""
    x, y, flags, n, count = _parts(file, rng, True, split=False)
    if count > 2*max(0, n-(len(x)+1)//2):
        raise ValueError("too many flags for joint release")
    plain = marked = 0
    for i in range(n):
        if flags[i]:
            marked += int(x[i])*int(y[i])
        else:
            plain += int(x[i])*int(y[i])
    if 2*count > n:
        return _surd_vote(2+2*marked, 2*plain, rng)
    return _surd_vote(2+2*plain, marked, rng)
