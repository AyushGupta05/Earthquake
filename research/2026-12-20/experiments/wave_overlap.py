"""Conservative limits on breaking high-label pairs and triples at fixed margins."""
from __future__ import annotations

import argparse
import csv
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np

from experiments import wave_design as wd, wave_features as wf, wave_support as support


def forced(margins, order):
    """Lower bound on sum_ij choose(x_ij, order) for equal row/column margins.

    At each integer layer k take the strongest rectangular cut. The minima
    across layers need not be achieved by one table. No tightness is assumed.
    """
    m = np.asarray(margins)
    if (m.ndim != 1 or m.dtype.kind not in "iu" or (m < 0).any() or order not in (2, 3)
            or sum(map(int, m)) > 1_000_000):
        raise ValueError("Expected small nonnegative integer margins and order 2 or 3")
    m = np.sort(m[m > 0].astype(np.int64))[::-1]
    if not len(m) or m[0] < order:
        return 0
    n = int(m.sum())
    prefix = m.cumsum()
    # For fixed i, maximize prefix[j]-k*i*j by taking columns larger than k*i.
    q = np.arange(1, len(m)+1, dtype=np.int64)
    pref0 = np.r_[0, prefix]
    minimum = 0
    for k in range(order-1, int(m[0])):
        js = np.searchsorted(-m, -k*q, side="left")
        cut = int(np.max(prefix + pref0[js] - n - k*q*js))
        if cut <= 0:
            break
        minimum += comb(k-1, order-2)*cut
    return minimum


def denominator(m, order):
    # Squared contrasts about a group mean. For triples average the three
    # choices of focal station inside each unordered triple.
    return int(m)**2 if order == 2 else comb(int(m), 3)


def mass(sizes, high, order):
    return sum((Fraction(comb(int(h), order), denominator(m, order))
                for m, h in zip(sizes, high, strict=True) if h >= order), Fraction())


def support_floor(group, data, order):
    """Ignore the distinct-station restriction, yielding an upper limit on mixing."""
    band = np.floor(2.*(data.y[group.rows]-data.threshold)).astype(np.int64)
    g = group.group
    strata = 2*band + (group.counts[g] >= 3)
    bound, shared = 0, Fraction()
    for s in np.unique(strata[band >= 0]):
        take = strata == s
        # Different colors of rows (bands) may contribute to a single
        # intersection. Counting only monochromatic tuples cannot exceed it.
        subset, margins = np.unique(g[take], return_counts=True)
        low = forced(margins, order)
        if low:
            bound += low
            shared += Fraction(low, denominator(group.counts[subset].max(), order))
    return bound, shared


def exposure(group, data, order):
    """Absolute transferred weight of terms supported entirely by high records."""
    audit = support.breakdown(data, group)
    if len(group.counts) and group.counts.min() < order:
        raise ValueError("Ineligible group size")
    count = len(group.counts)
    dest = group.group
    index = np.argsort(group.rows)
    original = dest[index[np.searchsorted(group.rows[index], group.permuted)]]
    high = data.y[group.permuted] >= data.threshold
    margins = np.bincount(dest[high], minlength=count)
    np.testing.assert_array_equal(margins, np.bincount(original[high], minlength=count))
    intersections, sizes = np.unique(original[high]*count+dest[high], return_counts=True)
    total = sum(comb(int(m), order) for m in margins)
    retained = sum(comb(int(m), order) for m in sizes)
    if order == 2 and (total, retained) != (audit["high_pairs"], audit["high_survived"]):
        raise ArithmeticError("Disagreement about high pair counts")
    possible, shared_floor = support_floor(group, data, order)
    all_weight = mass(group.counts, group.counts, order)
    high_weight = mass(group.counts, margins, order)
    bigger = (np.maximum(group.counts[intersections//count], group.counts[intersections % count])
              if count else np.empty(0, dtype=int))
    shared = mass(bigger, sizes, order)
    if not (0 <= possible <= retained <= total and 0 <= shared_floor <= shared <= high_weight <= all_weight):
        raise ArithmeticError("Inconsistent overlap bounds")
    # Each partition is a distinct model fit. Keep its exact normalization
    # before aggregating; the aggregation is a sum across fits.
    return dict(fits=1, groups=count, tuples=total, shared=retained, forced=possible,
                all_weight=all_weight/max(count, 1), high_weight=high_weight/max(count, 1),
                moved_weight=(high_weight-shared)/max(count, 1),
                max_moved_weight=(high_weight-shared_floor)/max(count, 1))


def summarize(data, pair_reference):
    for f in range(5):
        for b in wd.BUDGETS:
            sample = wd.sample(data, f, b)
            plan = wd.plan(data, sample)
            stages = {k: [plan[i, m] for i in range(3)]
                      for k, m in (("center", 2), ("distance", 3))}
            if b == "full":
                stages["temporal"] = [wd.groups(data, sample.e, 2, sample.seed+30)]
            for stage, subset in stages.items():
                ref = pair_reference[data.tag, str(f), b, stage]
                ref_counts = support.audit_plan(data, sample, subset)
                if any(str(v) != ref[k] for k, v in ref_counts.items()):
                    raise ValueError("Different pairing plan")
                order = 3 if stage == "distance" else 2
                values = [exposure(q, data, order) for q in subset]
                result = {k: sum(z[k] for z in values) for k in values[0]}
                result = {k: float(x) if isinstance(x, Fraction) else int(x) for k, x in result.items()}
                yield dict(tag=data.tag, fold=f, budget=b, stage=stage, order=order, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=wf.ROOT)
    parser.add_argument("--public", type=Path, default=support.PUBLIC)
    args = parser.parse_args()
    with (args.public / "pairing.csv").open() as f:
        rows = list(csv.DictReader(f))
    ref = {(r["tag"], r["fold"], r["budget"], r["stage"]): r for r in rows}
    if len(rows) != 225 or len(ref) != 225:
        raise ValueError("Incomplete training assignment ledger")
    records = []
    for tag in wd.SPLITS:
        records.extend(summarize(wd.dataset(args.root, tag), ref))
    if len(records) != len(rows):
        raise ArithmeticError("Training panel coverage mismatch")
    support.write_table(args.public, "overlap", records)


if __name__ == "__main__":
    main()
