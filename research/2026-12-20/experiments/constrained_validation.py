"""Audit a fixed distance-supplemented conditional score on a known finite design.

This only supplies a budget for experiments.constrained_exact.certify. Coverage
needs iid source validation rows independent of the forecast, exact design laws,
stable conditionals, and ordinary (untagged) labels in [-1,1]. It does not apply
to the earthquake or time-split study. See docs/constrained-validation.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import pairwise

from experiments.constrained_exact import Table, probabilities, rational, root_upper


@dataclass(frozen=True)
class Audit:
    size: int
    ratio: F
    sum_squared_ratios: F
    estimate: F
    alpha: F
    upper: F


def _weight(y):
    return 4 if y >= 0 else 1


def _cross(y, row, counts):
    """Sum inner products over *ordered distinct indices*, including repeated values."""
    n = sum(counts.values())
    if n < 2:
        return F(0)
    forecast = dict(zip(y, row, strict=True))
    support = sorted(forecast.keys() | counts.keys())
    seen, cdf, total = 0, F(0), F(0)
    for lo, hi in pairwise(support):
        seen += counts.get(lo, 0)
        cdf += forecast.get(lo, 0)
        diagonal = seen*(1-cdf)**2 + (n-seen)*cdf**2
        total += (hi-lo)*((seen-n*cdf)**2-diagonal)
    mass = sum(p*_weight(t) for t, p in forecast.items())
    r = sum(p*_weight(t)*abs(t) for t, p in forecast.items()) / mass
    first, second = F(0), F(0)
    for t, c in counts.items():
        value = _weight(t)*(abs(t)-r)
        first += c*value
        second += c*value**2
    return total + first**2 - second


def audit(q: Table, source, observations, alpha="1/20"):
    """Return a conservative 1-alpha upper bound for the deployment divergence.

    q.x is the deployment law. source gives the sampling probabilities in the
    same order. Each observation triple is (zero-based input, label, count).
    Count represents multiplicity in an independent validation sample. No
    frequency may be a fitted weight. Unseen validation labels are permitted.
    """
    mu, alpha = probabilities(source), rational(alpha)
    if not 0 < alpha < 1 or len(q.x) != len(mu):
        raise ValueError("Require alpha in (0,1) and one source mass per input")
    if any(v and not u for v, u in zip(q.x, mu, strict=True)):
        raise ValueError("Missing source support at a deployment input")
    groups = [{} for _ in q.x]
    n = 0
    for i, label, count in observations:
        t = rational(label)
        if type(i) is not int or not 0 <= i < len(mu) or not mu[i]:
            raise ValueError("Invalid input index or source mass")
        if abs(t) > 1 or type(count) is not int or count < 1:
            raise ValueError("Require a bounded label and positive integer count")
        groups[i][t] = groups[i].get(t, 0) + count
        n += count
    if n < 2:
        raise ValueError("Require at least two validation observations")
    ratios = [v/u if u else F(0) for v, u in zip(q.x, mu, strict=True)]
    largest = max(ratios)
    squares = sum(r*r for r in ratios)
    cross = sum(v/(u*u)*_cross(q.y, row, group)
                for v, u, row, group in zip(q.x, mu, q.p, groups, strict=True) if v)
    estimate = cross/(n*(n-1))
    # Var <= 72 M theta/n + 648 R/(n(n-1)). Invert Chebyshev
    # after clipping the possibly negative U-statistic to zero.
    point = max(F(0), estimate)
    a, b = 72*largest/(alpha*n), 648*squares/(alpha*n*(n-1))
    upper = min(F(6), point + a/2 + root_upper(a*a/4 + a*point + b))
    return Audit(n, largest, squares, estimate, alpha, upper)
