"""How much training information does centering discard?

An exact four-way comparison on a synthetic population. This proof script
uses integer intervals. It never reads a recording or a fitted forecast.
See docs/wave-centering.md for experiments, claims and restrictions.
"""
from __future__ import annotations

import csv
from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
import io
from itertools import product
from math import isqrt
from pathlib import Path
import sys

from experiments.wave_gaussian import (
    LOG_TILT, LOWER, ROUNDING, UPPER, bins, nearby, risks, thresholds,
)
from experiments.wave_mean import outward
from experiments.wave_mean_math import S, enclose

RESULT = Path(__file__).resolve().parents[1]/"results"/"wave"/"centering.csv"
KEYS = 8
PER_KEY = 4
PRECISION = 10**9
GROUPS = 100


def lower_bounds():
    """Return separate positive lower bounds on worst-sign weighted excess.

    These use the proved envelope and entropy inequalities. Reproduce
    them separately with wave_mean --verify and wave_uniform.
    """
    v = Q(1, 16)
    chi2 = 1/((1-v)**2*(1-v*v))-1
    # For nonnegative likelihoods x,y use 1.21, above (1+sqrt(2))/2.
    factor = Q(121, 100)
    if (2*factor-1)**2 < 2:
        raise ArithmeticError("Likelihood bound too small")
    anon = factor*chi2
    diff = Q(156, 100)/8

    def excess(g):
        value = (Q(598, 10)-305*g)/10**6
        if value <= 0:
            raise ArithmeticError("Posterior bound insufficient")
        return value

    return anon, diff, excess(anon), excess(diff)


def one_key():
    """Count twice the projected squared length for eight fair signs."""
    counts = Counter()
    for seq in product((-1, 1), repeat=2*PER_KEY):
        # Orthogonal projection onto the four pair differences and the
        # normalized constant vector. A context swap leaves the norm fixed.
        contrasts = sum((x-y)**2 for x, y in zip(seq[::2], seq[1::2], strict=True))
        pooled = Q(sum(seq)**2, PER_KEY)
        if pooled.denominator != 1:
            raise ArithmeticError("Unexpected energy lattice")
        counts[contrasts+int(pooled)] += 1
    return counts


def energies():
    """Exact histogram of twice the squared length for all eight keys."""
    one = one_key()
    counts = Counter({0: 1})
    for _ in range(KEYS):
        more = Counter()
        for e, w in counts.items():
            for j, mult in one.items():
                more[e+j] += mult*w
        counts = more
    total = counts.total()
    if total != 2**(2*KEYS*PER_KEY):
        raise ArithmeticError("Context counts do not sum to the sample space")
    q = (PER_KEY+1)*KEYS
    if sum(i*w for i, w in counts.items()) != 2*q*total:
        raise ArithmeticError("Rank identity failed")
    if sum((i-2*q)**2*w for i, w in counts.items()) != 120*total:
        raise ArithmeticError("Second moment identity failed")
    return counts


def strength(i):
    """Round beta sqrt(i/2) down. The exact statistic can simulate this."""
    if type(i) is not int or not 0 <= i <= 4*KEYS*PER_KEY:
        raise ValueError("Invalid doubled projected squared length")
    s2 = Q(i, 32*KEYS)
    s = Q(isqrt(i*PRECISION**2//(32*KEYS)), PRECISION)
    if not s*s <= s2 < (s+Q(1, PRECISION))**2:
        raise ArithmeticError("Rounding failed")
    return s


@lru_cache(maxsize=1)
def cells():
    """Merge signed Gaussian bins with similar posterior magnitudes.

    M is the probability of an unsigned bin and D is the probability
    difference of its two signs in the positive population. Grouping is
    deterministic and uses the same population probabilities in both worlds.
    """
    hist = energies()
    total = hist.total()
    masses = [enclose(0) for _ in range(GROUPS+1)]
    diffs = [enclose(0) for _ in masses]
    for i, weight in sorted(hist.items()):
        prior = Q(weight, total)
        if i == 0:
            masses[0] += prior
            continue
        for cell in bins(strength(i)):
            index = round(GROUPS*cell.action_mean())
            masses[index] += cell.mass*prior
            diffs[index] += cell.moment*prior
    mass = sum(masses)
    if not mass.lo <= S <= mass.hi:
        raise ArithmeticError("Unnormalized mixture")
    groups = []
    for j, (m, d) in enumerate(zip(masses, diffs, strict=True)):
        if m.hi == 0:
            if m.lo != 0 or d.hi != 0 or d.lo != 0:
                raise ArithmeticError("Empty cell carries information")
            continue
        if not 0 < m.lo or d.lo < 0 or d.hi > m.lo:
            raise ArithmeticError("Ambiguous posterior")
        groups.append((j, m, d, nearby(d/m)))
    return tuple(groups)


def upper_bounds():
    """Per-sign upper bounds for the fixed coarsened rule."""
    overall = tail = enclose(0)
    for _, m, _, w in cells():
        r, t = risks(w)
        overall += m*r
        tail += m*t
    return overall.right()+ROUNDING, tail.right()+ROUNDING


def certificate():
    anon, diff, a_gap, d_gap = lower_bounds()
    ref, target = thresholds()
    r, t = upper_bounds()
    if not r < ref.left() or not t < target.left() or UPPER**2 >= Q(1, 2):
        raise ArithmeticError("Could not separate the observation schemes")
    p = Q(4)*LOWER**2-1
    q = Q(4)*UPPER**2-1
    if not 0 < p < q < Q(1, 4):
        raise ArithmeticError("Critical extra rank not separated")
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(("quantity", "lower", "upper"))
    for name, lo, hi in (
        ("keys", KEYS, KEYS),
        ("rare_events", PER_KEY*KEYS, PER_KEY*KEYS),
        ("rare_records", 2*PER_KEY*KEYS, 2*PER_KEY*KEYS),
        ("training_beta_squared", Q(1, 16*KEYS), Q(1, 16*KEYS)),
        ("anonymous_g", None, anon),
        ("contrasts_g", None, diff),
        ("anonymous_weighted_gap", a_gap, None),
        ("contrasts_weighted_gap", d_gap, None),
        ("projected_rank", 40, 40),
        ("energy_values", len(energies()), len(energies())),
        ("posterior_groups", len(cells()), len(cells())),
        ("log_odds_tilt", LOG_TILT, LOG_TILT),
        ("overall_limit", ref.left(), ref.right()),
        ("high_limit", target.left(), target.right()),
        ("combined_overall", None, r),
        ("combined_high", None, t),
        ("combined_overall_slack", ref.left()-r, None),
        ("combined_high_slack", target.left()-t, None),
        ("asymptotic_extra_rank_per_event", p, q),
    ):
        writer.writerow((name, "" if lo is None else outward(lo),
                         "" if hi is None else outward(hi, True)))
    return out.getvalue()


def main():
    if not sys.argv[1:]:
        sys.stdout.write(certificate())
    elif sys.argv[1:] == ["--verify"]:
        if RESULT.read_bytes() != certificate().encode("ascii"):
            raise ArithmeticError("Changed centering certificate")
        print("Verified the separate obstructions and the combined policy")
    else:
        raise SystemExit("Usage: python -m experiments.wave_centering [--verify]")


if __name__ == "__main__":
    main()
