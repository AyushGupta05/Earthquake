"""P94. Exact finite checks of the common-upper-bound criterion in one cell."""
import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd


# Each map has n inputs with possible discrete movement {0, ..., m}.
GRIDS = ((2, 9), (3, 6), (4, 4), (5, 3), (6, 2))
# Reduced fractions for a/b = 2(1 - contamination).
FACTORS = ((2, 1), (7, 4), (5, 4), (9, 8))


def experiments(n, m, a, b):
    """Numerators of labels on every subset of up to three inputs. Zero means absent."""
    if n < 1 or m < 1 or not 1 <= b < a <= 2*b:
        raise ValueError("Positive dimensions and contamination below half required")
    # y = label / (32*a). All included rows have unit weight.
    labels = [32*b*j+delta for j in range(1, m+1) for delta in (-2, 0, 3)]
    designs, counts = [], []
    for k in range(1, min(n, 3)+1):
        menu = np.array(list(product(labels, repeat=k)), dtype=np.int64)
        for subset in combinations(range(n), k):
            data = np.zeros((len(menu), n), dtype=np.int64)
            data[:, subset] = menu
            designs.append(data)
            counts.extend([k]*len(menu))
    return np.concatenate(designs), np.array(counts)


def encode(condition):
    return int.from_bytes(np.packbits(condition, bitorder="little").tobytes(), "little")


def risks(profile, labels, a, b):
    """Exact excess and its minimum over real-valued increases, in 32*a*b units."""
    d = np.asarray(profile, dtype=np.int64)
    # For upper actions the best choice is max(d,y) separately at each input.
    fixed = a*(32*b*d - np.minimum(32*a*d, labels))
    best = np.where(labels > 32*a*d, (b-a)*labels, fixed)
    return tuple(np.where(labels > 0, cost, 0).sum(1) for cost in (fixed, best))


def check(n, m, a, b):
    if (n, m) not in GRIDS or (a, b) not in FACTORS:
        raise ValueError("Use a prespecified finite check")
    labels, counts = experiments(n, m, a, b)
    profiles = list(product(range(m+1), repeat=n))
    can, violates, impossible = {}, {}, {}
    for p in profiles:
        actual, lower = risks(p, labels, a, b)
        can[p] = encode(actual <= 0)
        violates[p] = encode(actual > 0)
        impossible[p] = encode(lower > 0)
    tally = dict(ordered=0, disjoint=0, conflict=0, two=0, three=0)
    for p, q in combinations(profiles, 2):
        r = tuple(max(x, y) for x, y in zip(p, q))
        if r == p or r == q:
            kind = "ordered"
        elif all(min(x, y) == 0 for x, y in zip(p, q)):
            kind = "disjoint"
        else:
            kind = "conflict"
        tally[kind] += 1
        feasible = can[p] & can[q]
        weak = feasible & violates[r]
        strong = feasible & impossible[r]
        if bool(weak) != (kind == "conflict") or bool(strong) != bool(weak):
            raise AssertionError((n, m, a, b, p, q, kind))
        if strong:
            witness = (strong & -strong).bit_length()-1
            rows = counts[witness]
            if rows not in (2, 3):
                raise AssertionError("Unexpected witness size")
            tally["two" if rows == 2 else "three"] += 1
    return dict(inputs=n, maximum=m, numerator=a, denominator=b, profiles=len(profiles),
                designs=len(labels), pairs=len(profiles)*(len(profiles)-1)//2, **tally)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/scale_pairs.csv"))
    args = parser.parse_args()
    rows = []
    for grid, factor in product(GRIDS, FACTORS):
        row = check(*grid, *factor)
        rows.append(row)
        print(row, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
