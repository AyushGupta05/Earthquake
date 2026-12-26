"""Prospective cluster counts for simple bounded, iid mean tests only.

These are design calculations, with no test error or fitted method as input.
See docs/wave-feasibility.md for the null class, scaling and proofs.
"""
from __future__ import annotations

import csv
import hashlib
import io
import math
from fractions import Fraction as Q
from pathlib import Path

from scipy.stats import binom

ALPHA, TARGET = Q(1, 20), Q(4, 5)
GAINS = Q(1, 100), Q(1, 20), Q(1, 10)
SUPPORT = Path(__file__).resolve().parents[1] / "results" / "wave" / "fixed.csv"
PIN = "7559dfc690b393d2d66813cd5ab69c53de6c09f2936615e6b4b3309f906a5e48"


def support(path=SUPPORT):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Expected the five fixed historical panels")
    counts = {}
    with io.StringIO(raw.decode("utf-8"), newline="") as stream:
        for r in csv.DictReader(stream):
            tag = r["tag"]
            counts[tag] = counts.get(tag, 0) + int(r["high_sequences"])
    return counts


def validate(n, gain):
    if (type(n) is not int or not 1 <= n <= 131072
            or not isinstance(gain, Q) or gain not in GAINS):
        raise ValueError("Use only the fixed scenarios and count range")


def ceiling(n: int, gain: Q):
    validate(n, gain)
    return min(Q(1), ALPHA * (1 + gain)**n)


def guaranteed(n: int, gain: Q):
    """Randomized one-sided binomial power against the specified mean."""
    validate(n, gain)
    alpha = float(ALPHA)
    k = int(binom.isf(alpha, n, 0.5))
    null_tail = binom.sf(k, n, 0.5)
    mass = binom.pmf(k, n, 0.5)
    portion = (alpha - null_tail)/mass
    if not 0 <= portion <= 1:
        raise ArithmeticError("Null tail and randomization disagree")
    p = float((1 + gain)/2)
    power = float(binom.sf(k, n, p) + portion * binom.pmf(k, n, p))
    if not 0 <= power <= 1 + 1e-13:
        raise ArithmeticError("Invalid power")
    return min(power, 1.)


def first(power, gain):
    """The optimal powers are monotone since surplus data can be ignored."""
    low, high = 0, 1
    while power(high, gain) < TARGET:
        low, high = high, high * 2
    while low + 1 < high:
        middle = (low + high)//2
        if power(middle, gain) < TARGET:
            low = middle
        else:
            high = middle
    if (high > 1 and power(low, gain) >= TARGET) or power(high, gain) < TARGET:
        raise ArithmeticError("Invalid boundary")
    return high


def main():
    print("gain,earliest_possible,uniform_count,power_before,power_at")
    for g in GAINS:
        n = first(guaranteed, g)
        print(f"{g},{first(ceiling, g)},{n},{guaranteed(n-1, g):.10f},{guaranteed(n, g):.10f}")
    print("tag,high_sequences,minimum_gain,ceiling_005,guaranteed_005")
    for name, n in support().items():
        floor = math.expm1(math.log(float(TARGET/ALPHA))/n)
        print(f"{name},{n},{floor:.10g},{float(ceiling(n, GAINS[1])):.10g},{guaranteed(n, GAINS[1]):.10g}")


if __name__ == "__main__":
    main()
