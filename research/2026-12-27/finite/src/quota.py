"""Binary release with a moving minimum number of pairs.

At least k=ceil(m/2) unknown certain links are required. The provider
and analyst agree in advance on d extra required pairs and the cutoff
r for pooling. The release count may exceed k+d. The risk comparison
uses an independent uniform jitter and averages over whole samples.
"""
from fractions import Fraction
from math import comb

import numpy as np

from flagged import _input, _parameters, _send
from learning import _below, _fraction, _integer
from mismatch import _parts, _vote


def tail(t, r):
    """Unnormalized binomial upper tail V(t,r), including the endpoint."""
    if not (_integer(r) and _integer(t) and 0 <= r <= t):
        raise ValueError("integer 0 <= r <= t required")
    t, r = int(t), int(r)
    if 2*r <= t:
        return (1 << t)-sum(comb(t, i) for i in range(r))
    return sum(comb(t, i) for i in range(t-r+1))


def count_index(r0, ratio):
    """Compute the asymptotic center t0 given r0 and g/q.

    Use an integer or Fraction for the ratio. This is not a finite
    sufficient draw count. The theorem's additive constant is unknown.
    """
    if not _integer(r0) or r0 < 1:
        raise ValueError("r0 must be a positive integer")
    if _integer(ratio):
        ratio = int(ratio)
    elif not isinstance(ratio, Fraction):
        raise ValueError("use an integer or Fraction for the squared target")
    ratio = _fraction(ratio)
    if ratio < 0:
        raise ValueError("ratio cannot be negative")
    r0 = int(r0)
    lo, hi = r0-1, r0
    while (hi*tail(hi, r0))**2 < ratio:
        lo, hi = hi, 2*hi
    while hi-lo > 1:
        mid = (hi+lo)//2
        if (mid*tail(mid, r0))**2 >= ratio:
            hi = mid
        else:
            lo = mid
    return hi


def _settings(m, t, d, r):
    if not (_integer(d) and _integer(r)
            and 0 <= d <= m//2 and 2 <= r < t):
        raise ValueError("need integer 0 <= d <= floor(m/2) and 2 <= r < t")
    d, r = int(d), int(r)
    if m//2-d < t:
        raise ValueError("not enough spare rows for encoding, use literal_file with complete=True")
    wsum = (t-1)*tail(t-2, r-1)
    if wsum < 1024*t:
        raise ValueError("cutoff does not satisfy 64*t*w <= 1/2")
    return d, r, wsum


def _adjust(free, need, raw, t, i):
    if free < t:
        return 0
    return max(raw-(raw-i) % t, need+(i-need) % t)


def _weight(m, t, r, i, wsum):
    if i == 0:
        return Fraction(0)
    if i > r:
        raise ValueError("flag count has invalid residue")
    h = 384*t*m**3
    n = 8*h//wsum
    for _ in range(r-i):
        n = 64*t*n*n//h
        if not n:
            break
    return Fraction(n, h)


def pooled_file(left, right, draws, rng, *, d, r):
    """Release at least ceil(m/2)+d pairs. Set r and d before sampling.

    Use the pooled vote with identical public m,t,d,r. A flagged pair
    may be padding and need never have occurred in the assignments.
    If fewer than t spare rows are allowed, use the complete literal
    release and its decoder from few.py instead.
    """
    samples, _ = _input(left, right, draws, rng, None)
    t, m = samples.shape
    d, r, _ = _settings(m, t, d, r)
    first = samples[0]
    hits = np.zeros(m, dtype=np.intp)
    for row in samples:
        hits += row == first
    hits[first < 0] = 0
    primary = hits == t
    a = int(primary.sum())
    k = (m+1)//2
    if a < k:
        raise ValueError("too few unanimous pairs")
    i = _below(rng, 1 << r).bit_length()
    if i == r:
        eligible = (hits >= r) & ~primary
    elif i:
        eligible = hits == i
    else:
        eligible = np.zeros(m, dtype=bool)
    selected = np.flatnonzero(eligible)
    n = _adjust(m-a, max(0, k+d-a), len(selected), t, i)
    flags = np.zeros(m, dtype=bool)
    flags[selected[:n]] = True
    columns = np.where(primary | flags, first, -1)
    if n > len(selected):
        pad = np.flatnonzero(columns < 0)[:n-len(selected)]
        free = np.ones(m, dtype=bool)
        free[columns[columns >= 0]] = False
        columns[pad] = np.flatnonzero(free)[:len(pad)]
        flags[pad] = True
    return _send(left, right, columns, flags, rng)


def pooled_vote(file, t, rng, *, d, r):
    """Decode the paired signs and flags with a uniform tie perturbation."""
    m, t, _ = _parameters(len(file.left), t, None)
    d, r, wsum = _settings(m, t, d, r)
    parts = _parts(file, rng, True)
    n, flags = parts[-2:]
    if n-flags < (m+1)//2 or n < (m+1)//2+d:
        raise ValueError("impossible pooled release")
    weight = _weight(m, t, r, flags % t, wsum)
    return _vote(parts, 1-weight, rng)
