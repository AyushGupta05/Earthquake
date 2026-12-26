"""Fixed forecasts only. Threshold crossings and sharp sequence / class weight sensitivity."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from fractions import Fraction
from itertools import groupby
from math import isclose, isfinite
from pathlib import Path
import sys

import numpy as np

from experiments import wave_public as public
from experiments import wave_resample_check as sums


def references(route):
    public.need(route in public.MAIN, "Unknown route")
    names = (public.HIST | {public.RMSE, "A_X_D", "A_center_D" if route == "A" else "A_pair_D"}
             | public.matched(route) | public.representations(route))
    public.need(all((public.MAIN[route], r) in public.panel(route)[1] for r in names),
                "Unknown contrast")
    return sorted(names)


def _line(v, excess):
    return 4*v + excess*max(0, v)


def minimum(low_only, mixed, excess):
    """Return the exact minimum high multiplier or None if the strict high sign fails.

    low_only is the scaled worst sum on sequences containing no high observations.
    mixed contains (lower contribution, high contribution) for all other sequences.
    The scale 4 represents R=1+excess/4 exactly. Start at the right derivative at zero.
    """
    if excess not in (0, 1):
        raise ValueError("Unregistered stress")
    intercept, slope, high = low_only, 0, 0
    knots = []
    for l, h in mixed:
        high += _line(h, excess)
        intercept += _line(l, excess)
        slope += h * (4 + (excess if l > 0 or (not l and h > 0) else 0))
        if excess and l*h < 0:
            knots.append((Fraction(-l, h), l if h > 0 else -l, abs(h)))
    if high >= 0:
        return None
    if intercept <= 0:
        return Fraction(0)
    for point, group in groupby(sorted(knots), key=lambda item: item[0]):
        if intercept*point.denominator + slope*point.numerator <= 0:
            break
        for _, dl, dh in group:
            intercept += dl
            slope += dh
    if slope > high or intercept <= 0:
        raise ArithmeticError("Failure of strict descent")
    root = Fraction(intercept, -slope)
    p, q = root.numerator, root.denominator
    if q*low_only + sum(_line(l*q+h*p, excess) for l, h in mixed):
        raise ArithmeticError("Inexact root")
    return root


def _rounded(q):
    if q is None:
        return ""
    x = float(q)
    if not isfinite(x) or (x == 0 and q):
        raise ArithmeticError("Cannot present a finite nonzero quantity")
    return x


def sensitivity(by_group, by_high, high_counts):
    """Use integer numerators. Collapse low-only groups after applying f_R to each."""
    active = high_counts > 0
    if not active.any() or len(by_high) != np.count_nonzero(active):
        raise ValueError("Missing high groups")
    mixed = [(int(a)-int(b), int(b)) for a, b in zip(by_group[active], by_high, strict=True)]
    rest = by_group[~active]
    total = int(sum(rest))
    increase = int(sum(rest[rest > 0]))
    ans = {}
    previous = Fraction(0)
    for excess, label in ((0, "original"), (1, "stress")):
        base = 4*total + excess*increase
        root = minimum(base, mixed, excess)
        tail = sum(_line(h, excess) for _, h in mixed) < 0
        all_ok = base + sum(_line(l+h, excess) for l, h in mixed) <= 0
        if (tail != (root is not None) or (all_ok and tail) != (root is not None and root <= 1)
                or (root is not None and (previous is None or root < previous))):
            raise ArithmeticError("Inconsistent stress result")
        ans[label+"_high_ok"] = int(tail)
        ans[label+"_overall_ok"] = int(all_ok)
        ans[label+"_both"] = int(tail and all_ok)
        ans[label+"_odds_floor"] = _rounded(root)
        previous = root
    return ans


@dataclass
class Loss:
    full: np.ndarray
    high: np.ndarray
    bias: int
    overshoot: int


def losses(x, y, groups, bits, powers, targets):
    """Compute exact losses and separately signed and positive high residual totals."""
    order, high = groups.order, groups.high
    neg = (x < y)[order]
    full = np.empty((len(groups.size), len(powers)))
    rare = np.empty((np.count_nonzero(groups.high_size), len(powers)))
    signed = over = 0
    for j, (a, b) in enumerate(zip(sums._digits(x, order, powers), targets, strict=True)):
        raw = a - b
        signed = (signed << bits) + int(raw[high].sum())
        over = (over << bits) + int(raw[high & ~neg].sum())
        np.negative(raw, out=raw, where=neg)
        full[:, j] = np.add.reduceat(raw, groups.starts)
        raw[~high] = 0.
        rare[:, j] = np.add.reduceat(raw, groups.starts)[groups.high_size > 0]
    high_loss = sums._integer(rare, bits)
    if over < 0 or 2*over-signed != sum(high_loss):
        raise ArithmeticError("Invalid overshoot decomposition")
    return Loss(sums._integer(full, bits), high_loss, signed, over)


def compare(g, threshold, y, unit, a, b, left, right):
    full, high = left.full-right.full, left.high-right.high
    counts = g.high_size[g.high_size > 0]
    if len(counts) != len(high):
        raise ValueError("Incompatible support")
    nh, n = int(counts.sum()), len(y)
    if not 0 < nh < n:
        raise ValueError("Both target groups must be present")
    all_sum, high_sum = int(sum(full)), int(sum(high))
    hi = y >= threshold
    up, down = (a >= threshold) & (b < threshold), (b >= threshold) & (a < threshold)
    change = sum(Fraction(int(h), int(c)) for h, c in zip(high, counts, strict=True))
    return dict(n=n, high=nh, high_sequences=len(high),
                delta=_rounded(Fraction(all_sum, n*unit)),
                delta_tail=_rounded(Fraction(high_sum, nh*unit)),
                delta_below=_rounded(Fraction(all_sum-high_sum, (n-nh)*unit)),
                allowed_below=_rounded(Fraction(-high_sum, (n-nh)*unit)),
                high_movement=_rounded(Fraction(left.bias-right.bias, nh*unit)),
                high_overshoot_change=_rounded(Fraction(left.overshoot-right.overshoot, nh*unit)),
                repaired_misses=int(np.count_nonzero(up & hi)), new_misses=int(np.count_nonzero(down & hi)),
                repaired_false=int(np.count_nonzero(down & ~hi)), new_false=int(np.count_nonzero(up & ~hi)),
                seq_improved=int((high < 0).sum()), seq_tied=int((high == 0).sum()),
                seq_worse=int((high > 0).sum()), equal_seq_tail=_rounded(change/(len(high)*unit)),
                **sensitivity(full, high, g.high_size))


def audit(result, pair, support, left, right):
    public.same(support, {k: result[k] for k in ("n", "high", "high_sequences")})
    public.same(pair, {"passed": result["original_both"]})
    for key in ("delta", "delta_tail"):
        d = public.number(pair, key)
        ok = result[key] <= 0 if key == "delta" else result[key] < 0
        flag = "overall" if key == "delta" else "high"
        if (d > 0)-(d < 0) != (result[key] > 0)-(result[key] < 0) or ok != result["original_"+flag+"_ok"]:
            raise ArithmeticError("Sign differs from recorded decision")
    def close(x, y):
        if not isclose(x, y, rel_tol=2.e-11, abs_tol=2.e-11):
            raise ArithmeticError("Different recorded change")
    for diff, key in (("delta", "overall"), ("delta_tail", "tail"),
                      ("delta_below", "below"), ("high_movement", "tail_bias")):
        close(result[diff], public.number(left, key)-public.number(right, key))
        if diff in ("delta", "delta_tail"):
            close(result[diff], public.number(pair, diff))
    for field, name in (("miss", "misses"), ("false_alarm", "false")):
        if (public.count(left, field)-public.count(right, field)
                != result["new_"+name]-result["repaired_"+name]):
            raise ArithmeticError("Threshold crossings differ")


def analyze(route, tag, seconds, raw, forecasts, tables):
    y, threshold, fold, _, sequence, _ = raw
    names = references(route)
    main = public.MAIN[route]
    selected = {k: forecasts[k] for k in [main, *names]}
    y = np.asarray(y, float)
    g = sums._groups(y, threshold, np.asarray(fold), np.asarray(sequence))
    bits, powers = sums._layout(g, y, selected)
    unit = 1 << -powers[-1]
    targets = list(sums._digits(y, g.order, powers))
    a = selected[main]
    candidate = losses(a, y, g, bits, powers, targets)
    case = tag, seconds
    for name in names:
        b = selected[name]
        reference = losses(b, y, g, bits, powers, targets)
        result = compare(g, threshold, y, unit, a, b, candidate, reference)
        audit(result, tables["pairs"][case+(main, name)], tables["support"][case],
              tables["scores"][case+(main,)], tables["scores"][case+(name,)])
        yield dict(route=route, tag=tag, seconds=seconds, method=main, reference=name, **result)


def run(route, *, seal_a, aggregate_a, seal_b=None, aggregate_b=None,
        results=Path("results"), root=Path(".cache"), out=Path(".cache/wave-study-26dec")):
    """Read exactly the same authenticated pilot data as the released scoring job."""
    seals = {"A": seal_a}
    digests = {"A": aggregate_a}
    if route == "B":
        seals["B"], digests["B"] = seal_b, aggregate_b
    for pin in (*seals.values(), *digests.values()):
        if not pin:
            raise ValueError("All release digests are required")
        public.digest(pin)
    public.verify(route, results, seal_a=seal_a, seal_b=seal_b,
                  aggregate_a=aggregate_a, aggregate_b=aggregate_b)
    from experiments import wave_score as reader

    directory = results/"wave"
    locks = {r: reader.locks(directory, r, pin) for r, pin in seals.items()}
    tables = {tag: dict(public.load_tag(directory, route, tag)) for tag in public.CUT}
    for r, pin in digests.items():
        public.need(public.fingerprint(public.output_files(r), directory) == pin,
                    "Released files changed during reading")
    rows = []
    for tag in public.CUT:
        raw = reader.raw(root, tag)
        target = reader.seal.target_binding(*raw)
        if raw[1] != public.CUT[tag] or any(table[tag, k, t]["targets"] != target for table in locks.values()
                                           for k in public.FOLD for t in public.TIME):
            raise ValueError("Unexpected label or sequence assignment")
        for sec in public.TIME:
            forecasts = reader.panel(out, route, tag, raw[2], sec, locks)
            public.need(forecasts.keys() == public.panel(route)[0], "Prediction inventory changed")
            rows.extend(analyze(route, tag, sec, raw, forecasts, tables[tag]))
            del forecasts
    public.need(len(rows) == len(public.CELLS)*len(references(route)), "Incomplete shift diagnostics")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("route", choices=("A", "B"))
    for kind in ("seal", "aggregate"):
        for label in ("a", "b"):
            p.add_argument(f"--{kind}-{label}", required=label == "a")
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--out", type=Path, default=Path(".cache/wave-study-26dec"))
    p.add_argument("--results", type=Path, default=Path("results"))
    rows = run(**vars(p.parse_args()))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
