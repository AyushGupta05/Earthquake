"""Check a fixed vote using fresh iid assignments and no observed task values.

The assignment for truth is independent with the same law as every audit
draw. Neither this nor the population bound can be verified from the check.
Choose the file, nonnegative weights, test and number of audit samples first.
A small p-value certifies against a risk at or above the given threshold.
Do not repeatedly test and keep the first pass.
"""
from fractions import Fraction as Q
from math import lcm
from typing import NamedTuple

import numpy as np

from learning import _below, _fraction, _integer
from sampling import _samples


class Audit(NamedTuple):
    draws: int
    failures: int
    p_value: Q


def _rational(x):
    if not (_integer(x) or isinstance(x, Q)):
        raise ValueError("provide exact integers or fractions")
    return _fraction(x)


def _row(draw):
    row = np.asarray(draw)
    if row.ndim != 1 or row.size < 2:
        raise ValueError("expected one partial matching of length at least two")
    return _samples(row[None, None, :], False)[0, 0]


def _fresh(selected, draws):
    for draw in draws:
        row = _row(draw)
        if len(row) != len(selected):
            raise ValueError("assignment lengths disagree")
        yield row


def binomial_tail(n, k, risk):
    """Exact probability of at most k failures in n iid Bernoulli trials."""
    p = _rational(risk)
    if (not _integer(n) or not _integer(k)
            or not 0 <= k <= n or not 0 < p < 1):
        raise ValueError("invalid binomial parameters")
    a, d = p.numerator, p.denominator
    n, k, b = int(n), int(k), d-a
    mass = total = b**n
    for j in range(1, k+1):
        mass = mass*(n+1-j)*a//(j*b)
        total += mass
    return Q(total, d**n)


def _counts(probabilities):
    d = lcm(*(p.denominator for p in probabilities))
    nums = tuple(int(p*d) for p in probabilities)
    if sum(nums) != d or min(nums) < 0:
        raise ValueError("invalid probability table")
    return nums


def _endpoint(m, gap, max_unrelated):
    eta, bound = _rational(gap), _rational(max_unrelated)
    if not 0 < eta or m*eta**2 > 1 or not 0 <= bound <= 1:
        raise ValueError("require 0 < gap <= 1/sqrt(m) and a bound in [0,1]")
    b = (1-eta)/2
    a = -min(bound, b*b)/b
    joint = _counts([(1+a*x+b*y+eta*x*y)/4
                    for x in (-1, 1) for y in (-1, 1)])
    right = _counts([(1-b)/2, (1+b)/2])
    return joint, right


def _categories(rng, counts, n):
    """Generate cell numbers without rounding probabilities to floating point."""
    d = sum(counts)
    edges = []
    total = 0
    for v in counts[:-1]:
        total += v
        edges.append(total)
    if d <= (1 << 63)-1:
        return np.searchsorted(np.asarray(edges, dtype=np.int64),
                               rng.integers(d, size=n, dtype=np.int64), side="right")
    return np.fromiter((sum(x >= z for z in edges)
                        for x in (_below(rng, d) for _ in range(n))),
                       count=n, dtype=np.intp)


def _simulate(truth, tables, rng):
    """A fresh sign pair on every true link and independent unmatched values."""
    m = len(truth)
    states = _categories(rng, tables[0], m)
    x = 2*(states//2)-1
    y = np.empty(m, dtype=np.intp)
    hit = truth >= 0
    j = truth[hit]
    y[j] = 2*(states[hit] % 2)-1
    if len(j) < m:
        unused = np.ones(m, dtype=bool)
        unused[j] = False
        y[unused] = 2*_categories(rng, tables[1], m-len(j))-1
    return x, y


def audit_vote(selected, draws, gap, rng, *, max_unrelated=1,
               weights=None, jitter=0, target=Q(1, 4)):
    """Exact binomial p-value from independent simulations, one per fresh draw.

    selected is a length-m assignment, with -1 for an unused left row.
    Pass nonnegative integer weights by original left index (zero for unused).
    The vote adds uniform noise in [-jitter, jitter] in the same score units,
    or uses fair ties for jitter=0. E.g. weights 5 and 1 with jitter=5 give
    the two-draw agreement vote. Pass gap, max_unrelated and target as
    fractions or integers. The defaults allow arbitrary population margins.
    """
    if not isinstance(rng, np.random.Generator):
        raise ValueError("need an independent NumPy Generator")
    J = _row(selected).copy()
    if not _integer(jitter) or jitter < 0:
        raise ValueError("jitter width must be a nonnegative integer")
    h = int(jitter)
    tables = _endpoint(len(J), gap, max_unrelated)
    left = np.flatnonzero(J >= 0)
    right = J[left]
    w = None
    if weights is not None:
        if len(weights) != len(J) or any(not _integer(z) or z < 0 or
                (j < 0 and z != 0) for j, z in zip(J, weights)):
            raise ValueError("invalid left-indexed weights")
        w = [int(weights[i]) for i in left]
    n = errors = 0
    for n, truth in enumerate(_fresh(J, draws), 1):
        x, y = _simulate(truth, tables, rng)
        votes = x[left]*y[right]
        score = int(votes.sum()) if w is None else sum(a*int(b) for a, b in zip(w, votes))
        if h:
            errors += int(_below(rng, 2*h) >= h+score)
        else:
            errors += int(score < 0 or (score == 0 and _below(rng, 2)))
    if not n:
        raise ValueError("need fresh draws")
    return Audit(n, errors, binomial_tail(n, errors, target))


def audit_repeats(selected, draws):
    """Shortcut at m=1,000,000, gap=1/1000, target=.25, full unit vote only.

    A failure here counts a different assignment, including partial draws.
    No simulated signs. Use as a prespecified alternative to audit_vote.
    """
    J = _row(selected).copy()
    if len(J) != 10**6 or (J < 0).any():
        raise ValueError("only for a permutation of one million positions")
    n = errors = 0
    for n, truth in enumerate(_fresh(J, draws), 1):
        errors += int(not np.array_equal(truth, J))
    if not n:
        raise ValueError("need fresh draws")
    return Audit(n, errors, binomial_tail(n, errors, Q(913, 8413)))
