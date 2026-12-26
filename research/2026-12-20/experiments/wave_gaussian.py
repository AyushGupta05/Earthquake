"""Outward bounds on the Gaussian training strength needed for both MAEs.

The lower endpoint uses a chord below an optimized Lagrange objective.
The upper endpoint uses an explicit policy based only on the signed bin.
All proof calculations use rational numbers and outward integer intervals.
"""
from __future__ import annotations

import csv
import io
import sys
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path

from experiments.wave_mean import outward
from experiments.wave_mean_math import Bounds, S, cdf, enclose, exp_at
from experiments.wave_mean_risk import A, conditional, cutoff, integral, mixture, overall

LOWER = Q(555, 1000)
UPPER = Q(556, 1000)
LOG_TILT = Q(983, 4000)
ODDS = exp_at(LOG_TILT)/99
PENALTY = (exp_at(LOG_TILT)-1)/100
ROUNDING = Q(1, 10**12)
PIECES = 64
LIMIT = Q(4)
RESULT = Path(__file__).resolve().parents[1] / "results" / "wave" / "gaussian.csv"


@dataclass(frozen=True)
class Bin:
    """A cell of |G| with probability and unnormalized |W| moment."""

    mass: Bounds
    moment: Bounds
    low: Bounds
    high: Bounds

    def weights(self):
        """Integrated barycentric coefficients of the posterior chord."""
        width = self.high-self.low
        left = (self.high*self.mass-self.moment)/width
        right = (self.moment-self.low*self.mass)/width
        if min(left.lo, right.lo) <= 0:
            raise ArithmeticError("Posterior moment outside its cell")
        return left, right

    def action_mean(self):
        """The policy uses this rational prior magnitude on the whole cell."""
        return nearby(self.moment/self.mass)


def nearby(x):
    """Round the interval midpoint and certify the error on the full interval."""
    value = round((x.left()+x.right())/(2*ROUNDING))*ROUNDING
    if not 0 <= value <= 1 or max(value-x.left(), x.right()-value) > ROUNDING:
        raise ArithmeticError("Inconclusive posterior rounding")
    return value


def bins(strength):
    """Partition [0,4] uniformly and keep the entire right tail as one bin."""
    if type(strength) not in (int, Q) or not 0 < strength <= 1:
        raise ValueError("Certificate requires rational strength in (0,1]")

    def edges():
        for k in range(PIECES+1):
            g = LIMIT*k/PIECES
            ratio = exp_at(2*strength*g)
            yield cdf(g-strength), cdf(g+strength), (ratio-1)/(ratio+1)
        yield enclose(1), enclose(1), enclose(1)

    points = edges()
    left, right, lo = next(points)
    cells = []
    total = enclose(0)
    for a, b, hi in points:
        pos, neg = a-left, b-right
        if min(pos.lo, neg.lo) <= 0 or lo.hi >= hi.lo:
            raise ArithmeticError("Invalid Gaussian cell")
        cell = Bin(pos+neg, pos-neg, lo, hi)
        cells.append(cell)
        total += cell.mass
        left, right, lo = a, b, hi
    if not total.lo <= S <= total.hi:
        raise ArithmeticError("Missing Gaussian probability")
    return tuple(cells)


def conditional_risk(signed_mean):
    """Two MAEs under one conditional sign mean times the test context."""
    left, right = cutoff(signed_mean, ODDS)

    def mass(shift):
        return Bounds(mixture(cdf, left-shift, signed_mean).lo,
                      mixture(cdf, right-shift, signed_mean).hi)

    g = integral(signed_mean, ODDS, left, right)
    body = Q(21, 20) - Q(41, 40)*mass(0) + ODDS*g/40
    high = Q(1, 20) + Q(21, 20)*mass(A) - g/20
    return overall(body, high), high


@lru_cache(maxsize=256, typed=True)
def risks(w):
    """Average over both signs of the single test station's context."""
    if type(w) not in (int, Q) or not 0 <= w <= 1:
        raise ValueError("Invalid posterior magnitude")
    r, t = conditional_risk(w)
    if not w:
        return r, t
    rr, tt = conditional_risk(-w)
    return (r+rr)/2, (t+tt)/2


@lru_cache(maxsize=1)
def thresholds():
    ref, tail = conditional(0, reference=True)
    return ref, Q(19, 20)*tail


def dual_lower():
    """Lower bound on the optimized, unnormalized excess at LOWER."""
    ref, target = thresholds()
    if not 0 < PENALTY.lo <= PENALTY.hi < S//2:
        raise ArithmeticError("Weighted loss may exceed the rounding allowance")

    def node(endpoint):
        r, t = risks(nearby(endpoint))
        return r-ref+PENALTY*(t-target)

    total = enclose(0)
    for cell in bins(LOWER):
        a, b = cell.weights()
        total += a*node(cell.low)+b*node(cell.high)
    # The optimized conditional loss is 0.6*(1+penalty)-Lipschitz.
    return total.left()-ROUNDING


def policy_upper():
    """Upper bounds on each sign's actual two risks at UPPER."""
    overall_sum = tail_sum = enclose(0)
    for cell in bins(UPPER):
        r, t = risks(cell.action_mean())
        overall_sum += cell.mass*r
        tail_sum += cell.mass*t
    # Fix the action at the rounded prior. Its true-prior risk moves by
    # at most 0.6 times the prior error, separately for each metric.
    return overall_sum.right()+ROUNDING, tail_sum.right()+ROUNDING


def certificate():
    ref, target = thresholds()
    dual = dual_lower()
    r, t = policy_upper()
    lower_value = dual/(1+PENALTY.right())
    upper_value = max(r-ref.left(), t-target.left())
    if not upper_value < 0 < lower_value or not LOWER < UPPER:
        raise ArithmeticError("The proposed bracket is inconclusive")
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(("quantity", "lower", "upper"))
    for name, lo, hi in (
        ("critical_strength", LOWER, UPPER),
        ("log_odds_tilt", LOG_TILT, LOG_TILT),
        ("penalty", PENALTY.left(), PENALTY.right()),
        ("overall_limit", ref.left(), ref.right()),
        ("high_limit", target.left(), target.right()),
        ("lower_weighted_excess", dual, None),
        ("lower_minimax_excess", lower_value, None),
        ("upper_policy_overall", None, r),
        ("upper_policy_high", None, t),
        ("upper_overall_slack", ref.left()-r, None),
        ("upper_high_slack", target.left()-t, None),
        ("upper_minimax_excess", None, upper_value),
    ):
        writer.writerow((name, "" if lo is None else outward(lo),
                         "" if hi is None else outward(hi, True)))
    return buf.getvalue()


def main():
    if sys.argv[1:] == ["--verify"]:
        if certificate().encode("ascii") != RESULT.read_bytes():
            raise ValueError("Gaussian certificate differs from the public table")
        print("Verified both endpoints of the Gaussian strength bracket")
    elif not sys.argv[1:]:
        sys.stdout.write(certificate())
    else:
        raise SystemExit("Usage: python -m experiments.wave_gaussian [--verify]")


if __name__ == "__main__":
    main()
