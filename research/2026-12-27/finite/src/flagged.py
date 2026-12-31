"""A single anonymous matching, optionally with a cap on secondary flags.

The preprocessor uses draws, independent randomization and list positions.
It never scores the measurements. Its consumer knows m, t and the public
cap, and sees only the two shuffled arrays, count and a bit per paired slot.
Zero denotes a primary edge. flagged_file requires unanimity for primaries.
near_file allows mistakes using a 7/8 cutoff. Neither verifies the link.
shortfall_file uses a fixed secondary weight for conditional shortfalls.
Use the matching decoder and the same public parameters for each rule.
"""
from dataclasses import dataclass
from math import comb

import numpy as np

from directional import _release
from learning import _below, _integer, _vector
from sampling import _samples


@dataclass(frozen=True)
class FlaggedFile:
    count: int
    left: np.ndarray
    right: np.ndarray
    secondary: np.ndarray


def _parameters(m, t, cap):
    if cap is None:
        cap = m
    if not (_integer(m) and _integer(t) and _integer(cap)
            and int(m) >= 2 and int(t) >= 1 and 0 <= int(cap) <= int(m)):
        raise ValueError("integer m >= 2, t >= 1 and 0 <= cap <= m required")
    return int(m), int(t), int(cap)


def _jump(m, t, cap):
    """Return 0 for geometric levels, d > 0 for a sparse rule, t for fallback."""
    if t < 8 or not cap:
        return t
    if cap >= m//2:
        return 0
    for d in range(1, t//2+1):
        if cap*comb(t-1, d) >= 64*m*t*t:
            return d
    return t


def _level(t, d, rng):
    if d == t:
        return 0
    if d:
        return 1+_below(rng, t-d)
    # Ticket 0 contributes to level 0 and 2**(j-1) tickets to level j.
    return _below(rng, 1 << (t-1)).bit_length()


def _weight(t, d, j, h):
    """Integer weight for one decoded secondary level, denominator h."""
    if not 1 <= j <= min(t-d, t-1):
        raise ValueError("invalid secondary level")
    w, factor = (h//(16*t), 8) if d else (h, 2)
    for i in range(t-d-1, j-1, -1):
        w = factor*(t-i)*w*w//(i*h)
        if not w:
            break
    return w


def _trim(n, t, level):
    """Ensure the secondary count carries the level, losing at most t-1 pairs."""
    return 0 if n < t else n-(n-level) % t


def _input(left, right, draws, rng, cap):
    if not isinstance(rng, np.random.Generator):
        raise TypeError("supply an independent NumPy Generator")
    s = np.asarray(draws)
    if s.ndim != 2:
        raise ValueError("need t x m integer posterior draws")
    t, m = s.shape
    m, t, cap = _parameters(m, t, cap)
    if len(left) != m or len(right) != m:
        raise ValueError("lists and matching dimensions must agree")
    return _samples(s[:, None, :], False)[:, 0, :], cap


def _send(left, right, columns, flags, rng):
    """Apply the same secret prefix permutation to the pairs and the flags."""
    m = len(left)
    x = np.flatnonzero(columns >= 0)
    route = _release(np.arange(m), np.arange(m), x, columns[x], rng)
    return FlaggedFile(len(x), np.asarray(left)[route.left],
                       np.asarray(right)[route.right], flags[route.left[:len(x)]])


def flagged_file(left, right, draws, rng, *, cap=None):
    """Preprocess one block. Keep all shuffles, coins and indices private.

    The cap on secondary pairs is public and must be chosen before the draws.
    Below the sufficient sample size for the cap we keep only unanimous pairs.
    """
    s, cap = _input(left, right, draws, rng, cap)
    t, m = s.shape
    first = s[0]
    hits = np.zeros(m, dtype=np.intp)
    for row in s:
        hits += (row == first)
    hits[first < 0] = 0
    primary = np.flatnonzero(hits == t)
    if len(primary) < (m+1)//2:
        raise ValueError("transcript contradicts the assumed number of certain links")
    d = _jump(m, t, cap)
    level = _level(t, d, rng)
    flags = np.zeros(m, dtype=bool)
    if level:
        eligible = hits == level
        if d:
            chosen = rng.permutation(m)[:cap]
            allowed = np.zeros(m, dtype=bool)
            allowed[chosen] = True
            eligible &= allowed
        candidates = np.flatnonzero(eligible)
        flags[candidates[:_trim(len(candidates), t, level)]] = True
    columns = np.where((hits == t) | flags, first, -1)
    return _send(left, right, columns, flags, rng)


def _near_candidates(s):
    """Row-wise majority by cancellation, then verify the actual hit counts."""
    t, m = s.shape
    leader = np.full(m, -1, dtype=np.intp)
    balance = np.zeros(m, dtype=np.intp)
    for row in s:
        leader = np.where(balance == 0, row, leader)
        balance += np.where(row == leader, 1, -1)
    support = np.zeros(m, dtype=np.intp)
    hits = np.zeros(m, dtype=np.intp)
    for row in s:
        support += (row == leader)
        hits += (row == s[0])
    primary = (leader >= 0) & (support >= t-t//8)
    columns = np.where(primary, leader, -1)
    # Discard absent endpoints and both types of primary conflict.
    taken = np.zeros(m, dtype=bool)
    taken[leader[primary]] = True
    hits[(s[0] < 0) | primary | taken[s[0]]] = 0
    return columns, hits


def near_file(left, right, draws, rng):
    """High-probability reference variant. No certainty or flag cap assumed.

    Only primary pairs are emitted below 64 draws. This procedure permits
    an empty prefix and counts primary hits even on links absent from draw 1.
    """
    s, _ = _input(left, right, draws, rng, None)
    t, m = s.shape
    columns, hits = _near_candidates(s)
    level = _level(t-t//8, 0, rng) if t >= 64 else 0
    flags = np.zeros(m, dtype=bool)
    if level:
        ids = np.flatnonzero(hits == level)
        flags[ids[:_trim(len(ids), t, level)]] = True
        columns[flags] = s[0, flags]
    return _send(left, right, columns, flags, rng)


def _near_weight(t, j, h):
    r = t-t//8
    if t < 64 or not 1 <= j < r:
        raise ValueError("invalid secondary level for high-probability rule")
    w = 2*t*(t-r+1)*h//(r*(r-1))
    for i in range(r-2, j-1, -1):
        w = 2*(t-i)*w*w//(i*h)
        if not w:
            break
    return w


def _decode(file, t, rng, cap, near):
    if not isinstance(rng, np.random.Generator):
        raise TypeError("supply an independent NumPy Generator")
    m, t, cap = _parameters(len(file.left), t, cap)
    x = _vector(file.left, m, True)
    y = _vector(file.right, m, True)
    flag = np.asarray(file.secondary)
    n = file.count
    if (not _integer(n) or not 0 <= int(n) <= m or flag.dtype.kind != "b"
            or flag.shape != (int(n),)):
        raise ValueError("need a count and a Boolean flag at each selected pair")
    n = int(n)
    b = int(flag.sum())
    if b > cap or (not near and n-b < (m+1)//2):
        raise ValueError("invalid number of secondary or unanimous links")
    if b and min(cap, m-(n-b)) < t:
        raise ValueError("too few possible candidates to retain a secondary pair")
    h = 384*t*m**3
    w = 0
    if b:
        w = (_near_weight(t, b % t, h) if near else
             _weight(t, _jump(m, t, cap), b % t, h))
    score = sum((w if flag[i] else h)*int(x[i])*int(y[i]) for i in range(n))
    return 1 if _below(rng, 2*h) < h+score else -1


def flagged_vote(file, t, rng, *, cap=None):
    """Classify a flagged_file release using independent jitter, public t and cap."""
    return _decode(file, t, rng, cap, False)


def near_vote(file, t, rng):
    """Classify a near_file release using independent jitter and public t."""
    return _decode(file, t, rng, None, True)


def shortfall_file(left, right, draws, rng, *, cap=None):
    """Release for positive conditional shortfall. No count adjustment.

    Average over the random choice of assignment before charging shortfall.
    Take all unanimous pairs and up to cap secondaries from one uniform draw.
    """
    s, cap = _input(left, right, draws, rng, cap)
    t, m = s.shape
    chosen = s[_below(rng, t)]
    hits = np.zeros(m, dtype=np.intp)
    for row in s:
        hits += (row == chosen)
    hits[chosen < 0] = 0
    unanimous = hits == t
    if int(unanimous.sum()) < (m+1)//2:
        raise ValueError("transcript contradicts the assumed number of certain links")
    # ceil(7*t/16), computed in Python integer arithmetic
    eligible = np.flatnonzero((hits >= (7*t+15)//16) & ~unanimous)
    flags = np.zeros(m, dtype=bool)
    flags[eligible[:cap]] = True
    return _send(left, right, np.where(unanimous | flags, chosen, -1), flags, rng)


def shortfall_vote(file, rng):
    """Use the fixed secondary weight 1/128 with independent integer jitter."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError("supply an independent NumPy Generator")
    m, n = len(file.left), file.count
    flag = np.asarray(file.secondary)
    if (not _integer(n) or not 0 <= int(n) <= m or m < 2
            or flag.dtype.kind != "b" or flag.shape != (int(n),)
            or int(n)-int(flag.sum()) < (m+1)//2):
        raise ValueError("inconsistent shortfall release")
    x, y = _vector(file.left, m, True), _vector(file.right, m, True)
    score = sum((1 if flag[i] else 128)*int(x[i])*int(y[i]) for i in range(int(n)))
    return 1 if _below(rng, 256) < 128+score else -1
