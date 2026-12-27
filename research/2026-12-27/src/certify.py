"""Check strict limiting conclusions with exact rational interval arithmetic.

No numerical integration or floating-point decisions. Uses only Python's standard
library. Every comparison that controls a conclusion is an explicit inequality.
"""

import argparse
import csv
from fractions import Fraction as F
from math import isqrt
from pathlib import Path

ZERO, ONE = F(0), F(1)
HALF = F(1, 2)
W, P, GAIN = F(1, 10), F(1, 100), F(1, 20)
GAP = 1 - 2 * W
ARMS = {
    "Global": ((F(1, 2), F(1, 4)),),
    "Split": ((F(1, 4), F(1, 4)), (F(1, 2), F(1, 8))),
}
# Candidate lower ends of log-odds half-threshold brackets. Signs of
# both defining equations at both endpoints are verified below.
BRACKETS = {
    "Global": (66415558117, 65905649544),
    "Split": (61585504067, 62248963714),
}


def require(ok):
    if not ok:
        raise ArithmeticError("an exact certificate inequality failed")


def atan_bounds(q):
    x = F(1, q)
    value = ZERO
    for j in range(22):
        value += (-1)**j * x**(2*j+1) / (2*j+1)
    return value, value + x**45 / 45


a, b = atan_bounds(5)
c, d = atan_bounds(239)
PI = (16*a - 4*d, 16*b - 4*c)
require(3 < PI[0] < PI[1] < F(22, 7))


def floor_scaled_sqrt(x, scale):
    return isqrt(x.numerator * scale**2 // x.denominator)


def cdf(numer, variance):
    """Enclose Phi(numer/sqrt(variance)) by integrating the exponential series."""
    z = numer**2 / (2 * variance)
    require(0 <= z < 3)
    if z == 0:
        return HALF, HALF
    term, series = ONE, ONE
    for j in range(1, 34):
        term *= -z / j
        series += term / (2*j + 1)
    # Terms decrease from j>=3. Odd final index gives the lower endpoint.
    lo, hi = series, series - term / 67
    scale = 10**26
    h = [floor_scaled_sqrt(2 * v * variance, scale) for v in PI]
    lower, upper = F(h[0], scale), F(h[1] + 1, scale)
    require(0 < lower < upper and 0 < lo < hi)
    u, v = abs(numer)*lo/upper, abs(numer)*hi/lower
    return (HALF + u, HALF + v) if numer > 0 else (HALF - v, HALF - u)


def integrals(design, r):
    """Positive-tail mass and first moment above posterior threshold tanh(r)."""
    mass = [ZERO, ZERO]
    first = [ZERO, ZERO]
    for weight, s2 in ARMS[design]:
        plus = cdf(s2 - r, s2)
        minus = cdf(-s2 - r, s2)
        for i in range(2):
            mass[i] += weight*(plus[i] + minus[i])/2
            first[i] += weight*(plus[i] - minus[1-i])/2
    return mass, first


def exact(point, design):
    if point == "Selective":
        D, bias = F(18, 1000), F(7, 10)
    elif point == "Broad":
        D, bias = F(25, 10000), F(24, 100)
    else:
        raise ValueError(point)
    outside = (P - D/2) / (1 - D)
    beta = D / (2 * P)
    tail = 1 - W/2 - beta*W - (1 - beta)*W/(2*(1 - outside))
    rho = GAIN * tail / (beta * GAP)
    require(0 < outside < HALF and 0 < rho < HALF)
    zero_mass, zero_first = integrals(design, ZERO)
    if point == "Broad":
        # A fractional tie at zero is required in both optimizations.
        first = zero_first
        optimum = [(beta*rho + v)/(bias + beta) for v in first]
        require(zero_mass[1] < min(rho, optimum[0]))
        require(max(rho, optimum[1]) < 1 - zero_mass[1])
    else:
        r1, r2 = BRACKETS[design]
        (ml, fl), (mh, fh) = [integrals(design, F(k, 10**11)) for k in (r1, r1+1)]
        require(ml[0] > rho > mh[1])
        first = (fh[0], fl[1])
        (ml, fl), (mh, fh) = [integrals(design, F(k, 10**11)) for k in (r2, r2+1)]
        require((bias + beta)*ml[0] - fl[1] > beta*rho)
        require((bias + beta)*mh[1] - fh[0] < beta*rho)
        optimum = (mh[0], ml[1])
        # Both cuts tanh(r) < r < bias. The overall cost increases with
        # selected mass there and the tail cost strictly decreases.
        require(max(r1+1, r2+1) < bias * 10**11)
    value = [GAP*beta*(rho - x) for x in reversed(optimum)]
    status = "feasible" if first[0] > rho*bias else "infeasible"
    if status == "feasible":
        require(value[1] < 0)
    else:
        require(first[1] < rho*bias and value[0] > 0)
    return {
        "baseline_tail": (tail, tail), "fraction": (rho, rho),
        "top_mean": [u/rho for u in first],
        "constrained": [GAP*(bias*rho - u) for u in reversed(first)],
        "optimal_fraction": optimum, "value": value,
    }, status


def outward(x, digits=9):
    """Round an interval outward, retaining a human-readable decimal enclosure."""
    scale = 10**digits
    lo, hi = x
    require(lo <= hi and hi - lo < F(1, scale))
    def fmt(n):
        sign = "-" if n < 0 else ""
        return f"{sign}{abs(n)//scale}.{abs(n)%scale:0{digits}d}"
    return fmt(int(lo*scale//1)), fmt(-int(-hi*scale//1))


def certify():
    records = []
    for point in ("Selective", "Broad"):
        for design in ARMS:
            data, status = exact(point, design)
            row = dict(point=point, design=design, status=status)
            for key, value in data.items():
                row[key+"_lo"], row[key+"_hi"] = outward(value)
            records.append(row)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = certify()
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / "limit.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["point"], row["design"], row["status"], row["value_lo"], row["value_hi"])


if __name__ == "__main__":
    main()
