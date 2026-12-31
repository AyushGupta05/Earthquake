"""Two-draw rules with weights derived from the minimax comparisons.

No data enter the weight calculation. Use agreement_file with t=2
for the binary vote. The direct vote takes both original assignments.
For selection with either margin balanced, center only the first
floor(m/14) unanimous pairs. The explicit guarantees need m >= 10000.
"""
from dataclasses import replace
from fractions import Fraction as Q

from choice import disagreement
from directional import _release
from flagged import FlaggedFile, _input, _send
from learning import _below, _integer, _vector
from mismatch import _parts, _vote


def _curve(j, x):
    """Return information, twice its derivative and total disputed weight."""
    if j not in (1, 2):
        raise ValueError("one or two observed partners required")
    n = 4+2*j
    d = Q(1, n)+Q(1, n+1)
    y = d*x-Q(1, n*(n+1))
    q = (1+y)/(1+x)
    u = (x-y)/(1-x)
    value = ((1+x)*q*q+j*(1-x)*u*u)/2
    slope = 2*d*q-q*q+j*(2*(1-d)*u+u*u)
    return value, slope, j*u/q


def _bracket(j, h):
    n = 4+2*j
    lo, hi = Q(1, n+1), Q(1, n)
    while _curve(j, hi)[2]-_curve(j, lo)[2] > Q(1, h):
        mid = (lo+hi)/2
        if _curve(j, mid)[1] < 0:
            lo = mid
        else:
            hi = mid
    return lo, hi


def disputed_weight(m, partners):
    """Rational total weight within 1/m^2 of the optimal limiting value."""
    if not (_integer(m) and m >= 2 and _integer(partners) and partners in (1, 2)):
        raise ValueError("integer m >= 2 and partners in {1, 2} required")
    j = int(partners)
    lo, _ = _bracket(j, int(m)**2)
    return _curve(j, lo)[2]


def binary_vote(file, rng):
    """Decode the same two-draw agreement flag as the one-fifth vote."""
    parts = _parts(file, rng, True)
    m = len(file.left)
    if parts[3]-parts[4] < (m+1)//2:
        raise ValueError("too few unanimous pairs")
    return _vote(parts, 1-disputed_weight(m, 1), rng)


def _direct_score(x, y, samples, center, edge_weight=None, *, allow_misses=False):
    """Rank-one subtraction without forming a dense array."""
    m = len(x)
    both = (samples[0] >= 0) & (samples[0] == samples[1])
    if allow_misses and 4*int(both.sum()) < m:
        center = False  # independent padding replaces the centering block
    if not allow_misses and int(both.sum()) < (m+1)//2:
        raise ValueError("too few unanimous pairs")
    w = disputed_weight(m, 2)/2 if edge_weight is None else edge_weight
    h, z = w.denominator, w.numerator
    score = left = right = 0
    r = reserve = m//14 if center else 0
    for i in range(m):
        for j in ([samples[0, i]] if both[i] else samples[:, i]):
            if j < 0:
                continue
            weight = h if both[i] else z
            a, b = int(x[i]), int(y[j])
            score += weight*a*b
            if both[i] and reserve:
                reserve -= 1
                left += a
                right += b
    if r:
        return Q(r*score-h*left*right, h*r)
    return Q(score, h)


def _padding(m, common, rng):
    """Independent fair signs on the low-agreement branch only."""
    if 4*common >= m:
        return 0
    n = m//10
    return 2*int(rng.integers(2, size=n).sum())-n


def _matrix_vote(x, y, samples, center, rng, w=None, *, allow_misses=False):
    score = _direct_score(x, y, samples, center, w, allow_misses=allow_misses)
    if allow_misses:
        common = int(((samples[0] >= 0) & (samples[0] == samples[1])).sum())
        score += _padding(len(x), common, rng)
    h = score.denominator
    return 1 if _below(rng, 2*h) < h+score.numerator else -1


def direct_vote(left, right, draws, rng, *, center=True, allow_misses=False):
    """Use center=False only for fair signs. In the absence model set
    allow_misses=True to tolerate fewer than ceil(m/2) observed agreements.
    """
    samples, _ = _input(left, right, draws, rng, None)
    t, m = samples.shape
    if t != 2 or type(center) is not bool or type(allow_misses) is not bool:
        raise ValueError("two assignments and Boolean options required")
    x, y = _vector(left, m, True), _vector(right, m, True)
    return _matrix_vote(x, y, samples, center, rng, allow_misses=allow_misses)


def binary_choice(file, plus, minus, rng):
    """For opposite disagreements with one balanced margin, in released order."""
    if len(file.left) != len(plus):
        raise ValueError("need predictions in released order")
    return binary_vote(replace(file, left=disagreement(plus, minus, rng)), rng)


def direct_choice(plus, minus, labels, draws, rng):
    """Balanced selection from both draws, using predictions in original order."""
    return direct_vote(disagreement(plus, minus, rng), labels, draws, rng)


def two_file(left, right, draws, rng, *, binary):
    """Plain unanimity or the first draw marked for disagreement.

    Works with or without certain links. The two-draw absence guarantee
    concerns the law of the assignments. The function cannot verify it.
    """
    samples, _ = _input(left, right, draws, rng, None)
    if len(samples) != 2 or type(binary) is not bool:
        raise ValueError("two draws and a Boolean choice required")
    a, b = samples
    common = (a >= 0) & (a == b)
    if binary:
        return _send(left, right, a, (a >= 0) & ~common, rng)
    rows = common.nonzero()[0]
    return _release(left, right, rows, a[rows], rng)


def two_vote(file, rng):
    """Decode two_file on sign arrays. Pad below m/4 agreements."""
    binary = isinstance(file, FlaggedFile)
    parts = _parts(file, rng, binary, split=False)
    m = len(file.left)
    noise = _padding(m, parts[3]-parts[4], rng)
    w = disputed_weight(m, 1) if binary else Q(1)
    x, y, flags, n, _ = parts
    h = w.denominator
    score = h*noise+sum((w.numerator if flags[i] else h)*int(x[i])*int(y[i])
                        for i in range(n))
    return 1 if _below(rng, 2*h) < h+score else -1
