"""Exact check of the finite decision problem in constrained-regret and constrained-baseline.

All reported bounds use exact rational arithmetic after *upward* rounding of square
roots. They assume a valid bound on excess population score, never a training loss.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from math import isqrt


def rational(value):
    """Make the precision of a probability or budget an explicit caller decision."""
    if type(value) not in (int, str, F):
        raise TypeError("Use an integer, a rational string or a Fraction")
    return F(value)


def vector(values):
    return tuple(map(rational, values))


def probabilities(values):
    p = vector(values)
    if not p or min(p) < 0 or sum(p) != 1:
        raise ValueError("Require nonnegative masses summing to exactly one")
    return p


def root_upper(value):
    """Exact for rational squares. Otherwise use the next dyadic with relative error <= 2^-80."""
    a = rational(value)
    if a < 0:
        raise ValueError("A square root needs a nonnegative value")
    n, d = a.numerator, a.denominator
    x, y = isqrt(n), isqrt(d)
    if x*x == n and y*y == d:
        return F(x, y)
    # n/d > 2**(bitlen(n) - bitlen(d) - 1).
    scale = 1 << max(0, 80-(n.bit_length()-d.bit_length()-1)//2)
    return F(1+isqrt((n*scale*scale)//d), scale)


@dataclass(frozen=True)
class Table:
    """Finite design at deployment. Input weights, sorted labels and conditional distributions."""
    x: tuple
    y: tuple
    p: tuple

    def __post_init__(self):
        object.__setattr__(self, "x", probabilities(self.x))
        object.__setattr__(self, "y", vector(self.y))
        object.__setattr__(self, "p", tuple(map(probabilities, self.p)))
        if (not self.y or self.y[0] < -1 or self.y[-1] > 1
                or any(a >= b for a, b in zip(self.y, self.y[1:]))
                or len(self.x) != len(self.p) or any(len(row) != len(self.y) for row in self.p)):
            raise ValueError("Invalid support or table shape")

    def reports(self, a):
        a = vector(a)
        if len(a) != len(self.x) or max(map(abs, a)) > 1:
            raise ValueError("Expected a bounded report at each design point")
        return a

    def risks(self, a):
        """Ordinary MAE and the unnormalized high contribution."""
        ordinary, high = F(0), F(0)
        for weight, row, value in zip(self.x, self.p, self.reports(a), strict=True):
            for y, p in zip(self.y, row, strict=True):
                loss = weight*p*abs(value-y)
                ordinary += loss
                if y >= 0:
                    high += loss
        return ordinary, high

    def moments(self):
        for row in self.p:
            q = sum((p for y, p in zip(self.y, row) if y >= 0), F(0))
            m = sum(p*abs(y) for y, p in zip(self.y, row))
            yield q, m


@dataclass(frozen=True)
class Optimum:
    action: tuple
    ordinary: F
    high: F
    price: F


def _pieces(q, radii):
    """Begin at the rightmost restricted ordinary median and list valuable rightward moves."""
    initial, moves = [], []
    for i, (mass, row, radius, (total, _)) in enumerate(zip(q.x, q.p, radii, q.moments(), strict=True)):
        start = -radius
        left = -radius
        cum, above = F(0), F(0)
        for y, p in zip((*q.y, F(1)), (*row, F(0)), strict=True):
            right = max(-radius, min(radius, y))
            if right > start:
                cost = 2*cum-1
                saving = total-2*above
                if cost <= 0:
                    left = right
                elif saving > 0 and mass:
                    moves.append((-saving/cost, i, start, right, mass*cost))
                start = right
            cum += p
            if y >= 0:
                above += p
        initial.append(left)
    return initial, sorted(moves)


def validate(q, cap, radii, result):
    """Verify feasibility, complementary slackness and optimality without a slope ordering."""
    cap, radii = rational(cap), q.reports(radii)
    actions = q.reports(result.action)
    price = rational(result.price)
    if (price < 0 or result.ordinary > cap or price*(cap-result.ordinary)
            or q.risks(actions) != (result.ordinary, result.high)):
        raise ArithmeticError("Infeasible or inconsistent optimum")
    for mass, row, a, r in zip(q.x, q.p, actions, radii, strict=True):
        if abs(a) > r:
            raise ArithmeticError("Action outside restricted interval")
        # A minimizer of high + price*ordinary is a clipped weighted median.
        weights = [(price+int(y >= 0))*p*mass for y, p in zip(q.y, row)]
        left = sum(w for y, w in zip(q.y, weights) if y < a)
        right = sum(w for y, w in zip(q.y, weights) if y > a)
        if (a > -r and 2*left > sum(weights)) or (a < r and 2*right > sum(weights)):
            raise ArithmeticError("Invalid dual witness")


def minimize(q, cap, radii=None):
    """Minimize unnormalized high MAE under an absolute ordinary MAE cap. None means infeasible."""
    cap = rational(cap)
    limits = q.reports([1]*len(q.x) if radii is None else radii)
    if min(limits) < 0:
        raise ValueError("Negative action radius")
    a, moves = _pieces(q, limits)
    left = cap-q.risks(a)[0]
    if left < 0:
        return None
    price = F(0)
    for slope, i, start, stop, unit in moves:
        if a[i] != start:
            raise ArithmeticError("Moves must respect the order at each input")
        take = min(left, (stop-start)*unit)
        a[i] += take/unit
        left -= take
        if a[i] < stop:
            price = -slope
            break
    result = Optimum(tuple(a), *q.risks(a), price)
    validate(q, cap, limits, result)
    return result


def _penalty(q, b, a, z):
    """Exact knapsack for the one-sided jump plus an upper bound for the continuous part."""
    length = sum(w*abs(max(0, u)-max(0, v)) for w, u, v in zip(q.x, b, a))
    continuous = 2*root_upper(z*length)
    left, jump, items = 11*root_upper(z), F(0), []
    for w, u, v, (s, m) in zip(q.x, b, a, q.moments(), strict=True):
        d = abs(u)-abs(v)
        capacity = w*(s if d >= 0 else 1-s)
        if m == 0:
            jump += capacity*abs(d)
        elif capacity and d:
            items.append((abs(d)/m, capacity*m))
    for ratio, capacity in sorted(items, reverse=True):
        paid = min(capacity, left)
        jump += paid*ratio
        left -= paid
        if left == 0:
            break
    return continuous, jump


@dataclass(frozen=True)
class Decision:
    issued: tuple
    lower: F
    proposal: Optimum | None
    cap: F
    continuous: F
    jump: F


def certify(q, b, z, upper=1):
    """Distance supplement, no margin. z bounds deployment divergence, upper bounds prevalence.

    For exact rational masses, a *valid* positive z and 0 < true prevalence <= upper,
    every nonzero lower bound applies to the returned point vector. No estimation
    of z or prevalence is performed. The default upper=1 is sufficient for the sign.
    """
    z, upper, b = rational(z), rational(upper), q.reports(b)
    if z <= 0 or not 0 < upper <= 1:
        raise ValueError("Require positive z and a positive prevalence upper bound at most one")
    ordinary, high = q.risks(b)
    cap = ordinary-2*root_upper(2*z)
    tau = root_upper(root_upper(z))
    radii = [min(F(1), 2*tau) if m <= tau else F(1) for _, m in q.moments()]
    answer = minimize(q, cap, radii)
    if answer is None:
        return Decision(b, F(0), None, cap, F(0), F(0))
    smooth, jump = _penalty(q, b, answer.action, z)
    guaranteed = high-answer.high-smooth-jump
    return Decision(answer.action if guaranteed > 0 else b, max(F(0), guaranteed)/upper,
                    answer, cap, smooth, jump)
