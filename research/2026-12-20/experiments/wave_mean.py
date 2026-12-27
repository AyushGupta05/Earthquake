"""Verify the stronger training-average conclusion for the sign example."""
from __future__ import annotations

import csv
import hashlib
import io
import sys
from fractions import Fraction as Q
from pathlib import Path

from experiments.wave_mean_counts import moments, variance_floor
from experiments.wave_mean_risk import conditional, envelope, limiting_floor, paired

ROOT = Path(__file__).resolve().parents[1]
PLAN = "8bd3a66f8149b2b78e777769cf731a1d06154bf5d1acfb858371b6fa94815b23"
RESULT = ROOT / "results" / "wave" / "mean_check.csv"


def outward(x, upper=False):
    """Print at 16 decimal places, rounding outwards."""
    x = Q(x)
    scale = 10**16
    k = (x.numerator*scale)//x.denominator
    if upper and Q(k, scale) < x:
        k += 1
    sign = "-" if k < 0 else ""
    return sign + f"{abs(k)//scale}.{abs(k)%scale:016d}"


def verify():
    if hashlib.sha256((ROOT / "docs" / "wave-mean-plan.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Unexpected proof plan")
    stats = moments()
    finite = variance_floor(stats)
    asym = limiting_floor()
    grid, slack = envelope()
    if grid-slack < Q(598, 10) or finite <= Q(8118, 10000) or asym <= Q(8118, 10000):
        raise ArithmeticError("Proof inequalities inconclusive")
    ref, tail = conditional(0, reference=True)
    e, rp, tp = paired()
    if not (rp.right() < ref.left() and tp.right() < Q(19, 20)*tail.left()):
        raise ArithmeticError("Paired reference comparisons inconclusive")
    lower = Q(598, 10)
    gap = (lower - 305*(1-finite))/10**6
    limit_gap = (lower - 305*(1-asym))/10**6
    if min(gap, limit_gap) <= 0:
        raise ArithmeticError("No separation")
    buf = io.StringIO(newline="")
    out = csv.writer(buf, lineterminator="\n")
    out.writerow(("quantity", "lower", "upper"))
    for k in ("states", "common"):
        out.writerow((k, stats[k], stats[k]))
    x = stats["retained"]
    out.writerow(("retained", outward(x), outward(x, True)))
    for k in ("m0", "m1"):
        out.writerow((k, outward(stats[k+"_lo"]), outward(stats[k+"_hi"], True)))
    for k, v in (("grid_millionths", grid), ("adjusted_millionths", grid-slack),
                 ("finite_variance", finite), ("limiting_variance", asym),
                 ("finite_dual_gap", gap), ("limiting_dual_gap", limit_gap)):
        out.writerow((k, outward(v), ""))
    for k, v in (("reference_overall", ref), ("reference_high", tail),
                 ("paired_sign_error", e), ("paired_overall", rp), ("paired_high", tp)):
        out.writerow((k, outward(v.left()), outward(v.right(), True)))
    return buf.getvalue()


def main():
    text = verify()
    if len(sys.argv) == 2 and sys.argv[1] == "--verify":
        if text.encode("ascii") != RESULT.read_bytes():
            raise ValueError("Certificate differs from the public table")
        print("Verified the training-average inequality at 32 and in the limit")
    elif len(sys.argv) == 1:
        sys.stdout.write(text)
    else:
        raise SystemExit("Usage: python -m experiments.wave_mean [--verify]")


if __name__ == "__main__":
    main()
