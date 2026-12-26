"""Exact feasibility for one common or two sign-dependent regression blends.

This is a retrospective calculation. Both losses are sums on the very same
rows, in unscaled units. The optimizer is never a performance estimate.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction as Q
from heapq import merge

import numpy as np

from experiments.direction_floor import _integers
from experiments.direction_floor_prices import exact_sum


ZERO, ONE = Q(0), Q(1)


def loss(y, p):
    """Sum absolute errors of finite binary64 inputs, before rounding differences."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError("Need matched finite vectors")
    positive = p >= y
    return (exact_sum(np.where(positive, p, -p)).exact
            - exact_sum(np.where(positive, y, -y)).exact)


@dataclass(frozen=True, slots=True)
class Segment:
    intercept: tuple[int, int]
    slope: tuple[int, int]


@dataclass(frozen=True)
class Curve:
    """Convex all-row and high loss polygons with common integer scaling."""
    knots: list[Q]
    pieces: list[Segment]
    unit: int

    def value(self, s):
        if not ZERO <= s <= ONE:
            raise ValueError("Fraction outside [0,1]")
        line = self.pieces[max(0, bisect_left(self.knots, s) - 1)]
        return tuple((a + b * Q(s)) / self.unit
                     for a, b in zip(line.intercept, line.slope, strict=True))

    def minima(self, metric):
        """Indices of leftmost and rightmost knots minimizing one endpoint."""
        def slope(piece):
            return piece.slope[metric]
        return (bisect_left(self.pieces, 0, key=slope),
                bisect_right(self.pieces, 0, key=slope))

    def supports(self, s, weight, cost):
        """Is the weighted slope nonpositive to the left and nonnegative to the right?"""
        def grad(j):
            a = self.pieces[j].slope
            return a[1 - cost] + weight * a[cost]
        i = bisect_left(self.knots, s)
        j = bisect_right(self.knots, s) - 1
        return (s == 0 or grad(i - 1) <= 0) and (s == 1 or grad(j) >= 0)


def _polygon(unit, offset, rate, events):
    c, h = offset
    dc, dh = rate
    x, pieces = [ZERO], []
    for t, step, gap, high in events:
        if t != x[-1]:
            pieces.append(Segment((c, h), (dc, dh)))
            x.append(t)
        # At this crossing |gap - step*s| switches sign. Both affine
        # coefficients change. No floating-point integration is needed.
        c -= 2 * gap
        dc += 2 * step
        if high:
            h -= 2 * gap
            dh += 2 * step
    pieces.append(Segment((c, h), (dc, dh)))
    x.append(ONE)
    return Curve(x, pieces, unit)


def paths(y, b, a, high):
    """Build a common path and the two disjoint paths. Tied forecasts go to +."""
    y, b, a = (np.asarray(v, dtype=float) for v in (y, b, a))
    high = np.asarray(high)
    if (y.ndim != 1 or not y.size or high.dtype != bool or high.shape != y.shape
            or not high.any() or any(z.shape != y.shape or not np.isfinite(z).all()
                                     for z in (y, b, a))):
        raise ValueError("Need finite, aligned inputs and at least one high row")
    data, unit = _integers(np.column_stack((y, b, a)).ravel())
    offsets = [[0, 0], [0, 0]]
    rates = [[0, 0], [0, 0]]
    events = [[], []]
    for rare in high:
        target, base, alt = next(data), next(data), next(data)
        gap, step = target - base, alt - base
        side = int(step < 0)
        toward = (gap > 0 and step > 0) or (gap < 0 and step < 0)
        gap, step = abs(gap), abs(step)
        right = -step if toward else step
        offsets[side][0] += gap
        rates[side][0] += right
        if rare:
            offsets[side][1] += gap
            rates[side][1] += right
        if toward and gap < step:
            events[side].append((Q(gap, step), step, gap, bool(rare)))
    for bucket in events:
        bucket.sort(key=lambda e: e[0])
    sign = tuple(_polygon(unit, offsets[k], rates[k], events[k]) for k in range(2))
    joint = _polygon(unit, tuple(map(sum, zip(*offsets))), tuple(map(sum, zip(*rates))),
                     merge(*events, key=lambda e: e[0]))
    return joint, sign


@dataclass(frozen=True)
class Solution:
    actions: tuple[Q, ...]
    overall: Q
    high: Q
    multiplier: Q


def _ends(curve, cost):
    """Orient the efficient chain from least constraint use to least objective."""
    a, b = curve.minima(cost)
    x, y = curve.minima(1 - cost)
    if b < x:
        return b, x
    if y < a:
        return a, y
    return max(a, x), max(a, x)


def _edges(curve, span, index, cost):
    start, end = span
    direction = 1 if start < end else -1
    # When prices tie, lower early coordinates before increasing late ones.
    priority = (direction, index if direction < 0 else -index)
    for i in range(start, end, direction):
        j = i + direction
        rate = curve.pieces[min(i, j)].slope
        price = Q(-rate[cost], rate[1 - cost])
        if price <= 0:
            raise ArithmeticError("Dominated part of the path")
        yield price, priority, index, curve.knots[j]


def solve(curves, cap, *, reverse=False):
    """Minimize high error under the all-record cap, or swap endpoints.

    Walk the disjoint efficient chains by nondecreasing constraint cost per
    unit reduction in the objective. A single segment may be fractionally
    consumed. A feasible dual supporting slope certifies optimality.
    """
    curves = tuple(curves)
    if not curves:
        raise ValueError("No curves")
    cost, cap = int(reverse), Q(cap)
    spans = [_ends(c, cost) for c in curves]
    x = [c.knots[span[0]] for c, span in zip(curves, spans, strict=True)]
    used = sum(c.value(t)[cost] for c, t in zip(curves, x, strict=True))
    if used > cap:
        return None
    chains = [_edges(c, spans[i], i, cost) for i, c in enumerate(curves)]
    weight = ZERO
    for price, _, i, t in merge(*chains, key=lambda e: e[:2]):
        c = curves[i]
        extra = c.value(t)[cost] - c.value(x[i])[cost]
        if extra <= 0:
            raise ArithmeticError("Expected positive marginal cost")
        if used + extra >= cap:
            x[i] += (t - x[i]) * ((cap - used) / extra)
            weight = ONE / price
            break
        x[i] = t
        used += extra

    totals = tuple(map(sum, zip(*(c.value(t) for c, t in zip(curves, x, strict=True)))))
    if (totals[cost] > cap or weight * (cap - totals[cost]) != 0
            or not all(c.supports(t, weight, cost) for c, t in zip(curves, x, strict=True))):
        raise ArithmeticError("Invalid primal or dual certificate")
    return Solution(tuple(x), *totals, weight)
