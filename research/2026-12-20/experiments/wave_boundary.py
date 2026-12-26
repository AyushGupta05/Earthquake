"""Critical reveal probability for the unchanged expected MAE decision.

Uses the same integer enclosures as the Gaussian calculation. A blank
and a true-sign observation are the only possible posterior magnitudes.
"""
from __future__ import annotations

import csv
import io
from fractions import Fraction as Q
from pathlib import Path
import sys

from experiments.wave_gaussian import thresholds
from experiments.wave_mean import outward
from experiments.wave_mean_math import Bounds, cdf, exp_at
from experiments.wave_mean_risk import A, cutoff, integral, mixture, overall

RESULT = Path(__file__).resolve().parents[1]/"results"/"wave"/"boundary.csv"
TILT = Q(248658, 10**6)
PENALTY = (exp_at(TILT)-1)/100
LOW, HIGH = Q(2043, 10000), Q(2047, 10000)


def conditional(w):
    """Conditional overall and high error for posterior mean times context w."""
    if w not in (-1, 0, 1):
        raise ValueError("Expect a revealed sign or a blank")
    rho = exp_at(TILT)/99
    left, right = cutoff(w, rho)

    def mass(shift):
        return Bounds(mixture(cdf, left-shift, w).lo,
                      mixture(cdf, right-shift, w).hi)

    g = integral(w, rho, left, right)
    body = Q(21, 20) - Q(41, 40)*mass(0) + rho*g/40
    high = Q(1, 20) + Q(21, 20)*mass(A) - g/20
    return overall(body, high), high


def bounds():
    ref, target = thresholds()
    base, left, right = map(conditional, (0, -1, 1))
    known = tuple((a+b)/2 for a, b in zip(left, right, strict=True))

    def risks(reveal):
        return tuple((1-reveal)*a+reveal*b for a, b in zip(base, known, strict=True))

    lower_r, lower_t = risks(LOW)
    lower = lower_r-ref+PENALTY*(lower_t-target)
    upper_r, upper_t = risks(HIGH)
    r_slack, t_slack = ref-upper_r, target-upper_t
    if min(lower.lo, r_slack.lo, t_slack.lo) <= 0:
        raise ArithmeticError("Inconclusive decision")
    lo, hi = Q(-827, 1000), Q(-824, 1000)
    if not cdf(lo).right() < LOW < HIGH < cdf(hi).left():
        raise ArithmeticError("Normal quantiles inconclusive")
    return [
        ("reveal_threshold", LOW, HIGH),
        ("standardized_threshold", lo, hi),
        ("tilt", TILT, TILT),
        ("penalty", PENALTY.left(), PENALTY.right()),
        ("lower_dual_excess", lower.left(), None),
        ("upper_overall", None, upper_r.right()),
        ("upper_high", None, upper_t.right()),
        ("upper_overall_slack", r_slack.left(), None),
        ("upper_high_slack", t_slack.left(), None),
    ]


def certificate():
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(("quantity", "lower", "upper"))
    for key, lo, hi in bounds():
        writer.writerow((key, "" if lo is None else outward(lo),
                         "" if hi is None else outward(hi, True)))
    return buf.getvalue()


if __name__ == "__main__":
    if not sys.argv[1:]:
        sys.stdout.write(certificate())
    elif sys.argv[1:] == ["--verify"]:
        if RESULT.read_bytes() != certificate().encode("ascii"):
            raise ArithmeticError("Changed critical-region calculation")
        print("Verified the critical reveal and standard-normal threshold intervals")
    else:
        raise SystemExit("Usage: python -m experiments.wave_boundary [--verify]")
