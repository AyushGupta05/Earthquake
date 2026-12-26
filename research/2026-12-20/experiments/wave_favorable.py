"""Post-score failure analysis. Can any one sequence mix satisfy the four inequalities?

Column generation on a 3- or 5-row linear program. No training, no new forecasts.
"""
from __future__ import annotations

import argparse
import csv
from fractions import Fraction
from math import isfinite, lcm
from pathlib import Path
import sys

import numpy as np

from experiments import wave_public as public
from experiments import wave_resample_check as sums
from experiments import wave_stress as stress


def _dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def _require(cond):
    if not cond:
        raise ArithmeticError("Invalid sensitivity certificate")


def _integers(vector):
    unit = lcm(*(v.denominator for v in vector))
    return unit, tuple(int(v*unit) for v in vector)


def _pattern(data, price):
    """Select all groups having negative inner product. Only their sum is needed."""
    _, coeff = _integers(price)
    if len(coeff) == 4:
        a, b, c, d = coeff
        u = v = w = x = 0
        for i, j, k, h in data:
            if a*i+b*j+c*k+d*h < 0:
                u += i
                v += j
                w += k
                x += h
        return u, v, w, x, 1
    a, b = coeff
    u = v = 0
    for i, j in data:
        if a*i+b*j < 0:
            u += i
            v += j
    return u, v, 1


def _certificate(data, total, columns, basis, values, price):
    """Check primal feasibility and equal dual cost over the *entire* box."""
    m = len(basis)
    _require(min(values) >= 0 and min(price) >= 0)
    _require(all(sum(columns[j][k]*x for j, x in zip(basis, values, strict=True)) == int(k == m-1)
                 for k in range(m)))
    h = values[basis.index(m)] if m in basis else Fraction(0)
    den, coef = _integers(price[:-1])
    _require(_dot(total, coef) >= den)
    bound = sum(max(0, -_dot(row, coef)) for row in data)
    _require(Fraction(bound, den) == h == price[-1])
    return None if not h else 1 + 1/h


def minimum_ratio(data):
    """Least max/min of positive weights putting all sums at or below zero.

    None means no finite ratio. Use exact integers for the group contributions.
    Rows are groups, either two (high only) or four (both errors) columns.
    """
    if not data or len(data[0]) not in (2, 4):
        raise ValueError("Need sequence columns for two or four conditions")
    n = len(data[0])
    if any(len(v) != n or any(type(u) is not int for u in v) for v in data):
        raise ValueError("Supply rectangular integer contributions")
    total = tuple(map(sum, zip(*data, strict=True)))
    if max(total) <= 0:
        return Fraction(1)

    # Maximize h with h*S + sum_p alpha_p*V*p <= 0 and sum_p alpha_p <= 1.
    # Slack columns come first, h at index m, then generated box patterns.
    m = n + 1
    columns = [tuple(int(r == j) for r in range(m)) for j in range(m)]
    columns.append(total+(0,))
    basis = list(range(m))
    inverse = [list(map(Fraction, v)) for v in columns[:m]]
    # Exact primal simplex with Bland's rule on the current finite master problem.
    while True:
        values = [v[-1] for v in inverse]
        price = inverse[basis.index(m)] if m in basis else [Fraction(0)]*m
        enter = next((j for j, col in enumerate(columns) if _dot(col, price) < int(j == m)), None)
        if enter is None:
            pattern = _pattern(data, price[:-1])
            if _dot(pattern, price) >= 0:
                return _certificate(data, total, columns, basis, values, price)
            enter = len(columns)
            columns.append(pattern)
        col = [_dot(row, columns[enter]) for row in inverse]
        _, _, i = min((values[k]/v, basis[k], k) for k, v in enumerate(col) if v > 0)
        pivot = [v/col[i] for v in inverse[i]]
        inverse = [pivot if k == i else [x-col[k]*z for x, z in zip(row, pivot, strict=True)]
                   for k, row in enumerate(inverse)]
        basis[i] = enter


def marginal_counts(pairs, draws):
    """An upper bound on intersection size, not an estimate of its frequency."""
    if len(pairs) != 2 or len({q["empty_draws"] for q in pairs}) != 1:
        raise ValueError("Inconsistent resampling counts")
    present = draws-public.count(pairs[0], "empty_draws")
    if not 0 < present <= draws:
        raise ValueError("Undetermined reference fraction")
    counts = []
    for q in pairs:
        rate = public.number(q, "boot_protected_2pct")
        n = round(rate*present)
        if not 0 <= n <= present or n/present != rate:
            raise ValueError("Invalid marginal pass rate")
        counts.append(n)
    return dict(nonempty=present, ordinary_count=counts[0], shuffled_count=counts[1],
                intersection_upper=min(counts))


def summarize(data):
    active = [(x, y) for x, y, _, _ in data if x or y]
    tail = minimum_ratio(active) if active else Fraction(1)
    both = minimum_ratio(data)
    _require(both is None or (tail is not None and tail <= both))
    out = {}
    for key, ratio in (("high", tail), ("both", both)):
        display = float(ratio) if ratio is not None else "inf"
        if ratio is not None and not isfinite(display):
            raise ArithmeticError("Nonfinite display")
        out[key+"_minimum"] = display
        out[key+"_possible_125"] = int(ratio is not None and 4*ratio <= 5)
    return out


def contributions(groups, a, left, right):
    """Two margin constraints and two no-harm constraints on a single set of weights."""
    high = groups.high_size > 0
    rare = []
    full = []
    for b in (left, right):
        _require(sum(b.high) > 0)
        row = np.zeros(len(high), dtype=object)
        row[high] = 50*a.high-49*b.high
        rare.append(row)
        full.append(a.full-b.full)
    return list(zip(*rare, *full, strict=True))


def evaluate(tag, sec, raw, forecasts, tables):
    y, threshold, fold, _, sequence, _ = raw
    y = np.asarray(y, float)
    g = sums._groups(y, threshold, np.asarray(fold), np.asarray(sequence))
    case = tag, sec
    support = tables["support"][case]
    public.same(support, {"sequences": len(g.size), "draws": 2000})
    for track, fmt in public.TRACK.items():
        names = [fmt.format(arm) for arm in public.ARMS]
        main, *refs = names
        selected = {k: forecasts[k] for k in names}
        bits, powers = sums._layout(g, y, selected)
        unit = 1 << -powers[-1]
        targets = list(sums._digits(y, g.order, powers))
        losses = [stress.losses(selected[k], y, g, bits, powers, targets) for k in names]
        pairs = [tables["pairs"][case+(main, ref)] for ref in refs]
        for ref, b, pair in zip(refs, losses[1:], pairs, strict=True):
            result = stress.compare(g, threshold, y, unit, selected[main], selected[ref], losses[0], b)
            stress.audit(result, pair, support, tables["scores"][case+(main,)],
                         tables["scores"][case+(ref,)])
        data = contributions(g, *losses)
        total = tuple(map(sum, zip(*data, strict=True)))
        for j, pair in enumerate(pairs):
            public.same(pair, {"protected_2pct": int(total[j] <= 0 and total[j+2] <= 0)})
        result = summarize(data)
        yield dict(tag=tag, seconds=sec, readout=track, sequences=len(g.size),
                   high_sequences=int(np.count_nonzero(g.high_size)), **result,
                   **marginal_counts(pairs, public.count(support, "draws")))
        del data, targets, losses


def run(*, seal_a, aggregate_a, results=Path("results"), root=Path(".cache"),
        out=Path(".cache/wave-study-26dec")):
    """Only the historical A panel. Check both digests before opening any predictions."""
    public.digest(seal_a)
    public.digest(aggregate_a)
    decision = public.verify("A", results, seal_a=seal_a, aggregate_a=aggregate_a)["A"]
    public.need(decision["decision"] == "switch_to_B", "Unexpected decision for A")
    from experiments import wave_score as reader

    directory = results/"wave"
    lock = reader.locks(directory, "A", seal_a)
    tables = {tag: dict(public.load_tag(directory, "A", tag)) for tag in public.CUT}
    public.need(public.fingerprint(public.output_files("A"), directory) == aggregate_a,
                "Release changed during reading")
    rows = []
    for tag in public.CUT:
        raw = reader.raw(root, tag)
        target = reader.seal.target_binding(*raw)
        if raw[1] != public.CUT[tag] or any(lock[tag, k, t]["targets"] != target
                                            for k in public.FOLD for t in public.TIME):
            raise ValueError("Unexpected label or sequence assignment")
        for sec in public.TIME:
            forecasts = reader.panel(out, "A", tag, raw[2], sec, {"A": lock})
            public.need(forecasts.keys() == public.panel("A")[0], "Changed forecast inventory")
            rows.extend(evaluate(tag, sec, raw, forecasts, tables[tag]))
            del forecasts
    public.need(len(rows) == len(public.CELLS)*len(public.TRACK), "Missing ratios")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seal-a", required=True)
    p.add_argument("--aggregate-a", required=True)
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--out", type=Path, default=Path(".cache/wave-study-26dec"))
    p.add_argument("--results", type=Path, default=Path("results"))
    rows = run(**vars(p.parse_args()))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
