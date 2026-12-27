"""Replay the signed-hinge optimality witnesses without the optimizer.

Every stored float is read as its own integer ratio. We never use integrated
polygons, sorted prices, or the producing program's exact-sum routine.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from fractions import Fraction as Q
from math import lcm
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import decision_diagnostics as data


REFS = ("catExpandedMAE", "mix", "pool")
PRICE = Q(19, 20)
SHIFT = Q(1, 1 << 24)


def scale(values):
    """A power of two divisible by each binary64 denominator, including subnormals."""
    return 1 << max(0, 53 - int(np.frexp(values)[1].min()))


def integer(value, unit):
    num, den = float(value).as_integer_ratio()
    if den > unit:
        raise ArithmeticError("Binary scale too small")
    return num * (unit // den)


def checked(predicate, message):
    if not predicate:
        raise ArithmeticError(message)


@dataclass
class Tally:
    unit: int
    blocks: list
    missed: int
    false: int

    @property
    def sums(self):
        return tuple(Q(sum(col), self.unit) for col in zip(*self.blocks, strict=True))


class Replay:
    def __init__(self, y, group, cut, points):
        b, a = points[REFS[0]], points["P274"]
        arrays = tuple(np.asarray(z, dtype=float) for z in (y, b, a))
        if (not np.isfinite(cut) or not arrays[0].size or arrays[0].ndim != 1
                or any(z.shape != arrays[0].shape or not np.isfinite(z).all() for z in arrays)
                or np.shape(group) != arrays[0].shape):
            raise ValueError("Mismatched observations")
        self.unit = max(map(scale, (*arrays, [cut])))
        self.cut = integer(cut, self.unit)
        self.y, self.b, self.a = ([integer(v, self.unit) for v in z] for z in arrays)
        self.b_float, self.a_float = arrays[1:]
        self.rare = [yi >= self.cut for yi in self.y]
        self.n, self.h = len(self.y), sum(self.rare)
        if not 0 < self.h < self.n:
            raise ValueError("Need high and ordinary labels")
        self.groups, ids = np.unique(group, return_inverse=True)
        self.ids = ids.reshape(-1).tolist()
        self.counts = np.bincount(ids.reshape(-1)).tolist()
        self.high = np.bincount(ids.reshape(-1)[self.rare], minlength=len(self.groups)).tolist()
        self.refs = {k: self.floating(points[k]) for k in REFS}
        self.limits = tuple(min(v) for v in zip(*(r.sums for r in self.refs.values()), strict=True))

    def floating(self, p):
        """Score the actual binary64 values, regardless of how they were computed."""
        p = np.asarray(p, dtype=float)
        if p.shape != (self.n,) or not np.isfinite(p).all():
            raise ValueError("Invalid predictions")
        u = max(self.unit, scale(p))
        m = u // self.unit
        arrays = [[0, 0] for _ in self.groups]
        missed = false = 0
        for v, y, rare, i in zip(p, self.y, self.rare, self.ids, strict=True):
            pred = integer(v, u)
            err = abs(pred - m * y)
            arrays[i][0] += err
            if rare:
                arrays[i][1] += err
                missed += pred < m * self.cut
            else:
                false += pred >= m * self.cut
        return Tally(u, arrays, missed, false)

    def rounded(self, actions):
        b, a = self.b_float, self.a_float
        step = np.where(a >= b, float(actions[0]), float(actions[-1]))
        return self.floating(b + (a - b) * step).sums

    def medians(self, split, high_only=False):
        """Least minimizer on each axis by weighted medians, with endpoints clipped."""
        size = 2 if split else 1
        terms = [[] for _ in range(size)]
        start, weight = [0] * size, [0] * size
        for y, b, a, rare in zip(self.y, self.b, self.a, self.rare, strict=True):
            if a == b or (high_only and not rare):
                continue
            j = int(split and a < b)
            d = abs(a - b)
            g = y - b if a > b else b - y
            weight[j] += d
            if g <= 0:
                start[j] += d
            elif g < d:
                terms[j].append((Q(g, d), d))
        result = []
        for initial, full, crosses in zip(start, weight, terms, strict=True):
            if 2 * initial >= full:
                result.append(Q(0))
                continue
            for ratio, d in sorted(crosses):
                initial += d
                if 2 * initial >= full:
                    result.append(ratio)
                    break
            else:
                result.append(Q(1))
        return tuple(result)

    def direct(self, actions, dual=None, reverse=False):
        """Check KKT conditions using only signs and exact masses at ties."""
        if len(actions) not in (1, 2) or not all(0 <= s <= 1 for s in actions):
            raise ValueError("Bad fraction vector")
        if dual is not None and dual < 0:
            raise ValueError("Negative multiplier")
        den = lcm(*(s.denominator for s in actions))
        coeff = [int(s * den) for s in actions]
        mul = Q(0) if dual is None else dual
        weights = [mul.denominator if reverse else mul.numerator,
                   mul.numerator + mul.denominator]
        scores = [[0, 0] for _ in self.groups]
        split = len(actions) == 2
        slope, kink = [0] * len(actions), [0] * len(actions)
        missed = false = 0
        rows = zip(self.y, self.b, self.a, self.rare, self.ids, strict=True)
        for y, b, a, rare, block in rows:
            i = int(split and a < b)
            delta = a - b
            v = b * den + delta * coeff[i]
            residual = v - y * den
            err = abs(residual)
            if not residual:
                kink[i] += weights[rare] * abs(delta)
            elif residual < 0:
                slope[i] -= weights[rare] * delta
            else:
                slope[i] += weights[rare] * delta
            scores[block][0] += err
            if rare:
                scores[block][1] += err
                missed += v < self.cut * den
            else:
                false += v >= self.cut * den
        tally = Tally(self.unit * den, scores, missed, false)
        if dual is not None:
            for s, center, radius in zip(actions, slope, kink, strict=True):
                checked((s == 0 or center - radius <= 0) and (s == 1 or center + radius >= 0),
                        "Not a minimizer at this price")
            cap = self.limits[1] * PRICE if reverse else self.limits[0]
            slack = cap - tally.sums[int(reverse)]
            checked(slack >= 0 and dual * slack == 0, "Cap or complementary slackness failed")
        return tally

    def deletions(self, tally):
        """Recompute the binding paired inequalities for every nonempty complement."""
        # The remaining denominators are common to all methods for this deletion.
        # Cross-multiply exactly. Record worst differences in original MAE units.
        all_total, tail_total = tally.sums
        refs = [(r, *r.sums) for r in self.refs.values()]
        empty = passed = material = harms = 0
        worst_all = worst_tail = None
        for i, (n0, h0) in enumerate(zip(self.counts, self.high, strict=True)):
            n, h = self.n - n0, self.h - h0
            if n:
                all_left = all_total - Q(tally.blocks[i][0], tally.unit)
                cap = min(u - Q(r.blocks[i][0], r.unit) for r, u, _ in refs)
                da = (all_left - cap) / n
                harms += da > 0
                worst_all = da if worst_all is None else max(da, worst_all)
            if not h:
                empty += 1
                continue
            tail_left = tail_total - Q(tally.blocks[i][1], tally.unit)
            target = min(v - Q(r.blocks[i][1], r.unit) for r, _, v in refs)
            dh = (tail_left - target) / h
            worst_tail = dh if worst_tail is None else max(dh, worst_tail)
            passed += da <= 0 and dh < 0
            material += da <= 0 and dh < 0 and tail_left <= PRICE * target
        return dict(deletions=len(self.groups), missing_high=empty, overall_harms=harms,
                    original_left=passed, material_left=material,
                    worst_all=float(worst_all) if worst_all is not None else None,
                    worst_tail=float(worst_tail) if worst_tail is not None else None)


def read_action(cert, kind, split):
    pair = tuple(Q(cert[kind + "_" + s]) for s in ("plus", "minus"))
    if not split and pair[0] != pair[1]:
        raise ValueError("Common blend has different fractions")
    return pair if split else pair[:1]


def numeric_fields(prefix, x, limits, n, h):
    a, b = x
    cap, target = limits
    return {prefix + "_original": a <= cap and b < target,
            prefix + "_material": a <= cap and b <= PRICE * target and b < target,
            prefix + "_cap_change": float((a - cap) / n),
            prefix + "_mae": float(a / n), prefix + "_high": float(b / h),
            prefix + "_gain_pct": float(100 * (target - b) / target)}


def verify(replay, cert, row):
    split = cert["family"] == "split"
    if cert["family"] not in ("common", "split"):
        raise ValueError("Unknown family")
    cap, target = replay.limits
    checked((cap, target) == (Q(cert["cap"]), Q(cert["tail_ref"])), "References changed")
    checked(cert["best_feasible"] == "True", "The planned panel needs feasible common solutions")
    actions = read_action(cert, "best", split)
    best = replay.direct(actions, Q(cert["best_multiplier"]))
    checked(best.sums == (Q(cert["best_overall"]), Q(cert["best_high"])), "Wrong best losses")
    checked(cert["price_feasible"] in ("True", "False"), "Missing inverse status")
    u, v = best.sums
    n, h = replay.n, replay.h
    for name, reference in replay.refs.items():
        a, b = reference.sums
        expected = (float(a / n), float(b / h), float((u - a) / n), float((v - b) / h))
        actual = tuple(float(row[name + suffix]) for suffix in ("_mae", "_high", "_delta", "_delta_high"))
        checked(actual == expected, "Wrong reference losses or changes for " + name)
    for key, value in dict(plus=actions[0], minus=actions[-1], cap=cap / n,
                           tail_ref=target / h, goal=PRICE * target / h,
                           delta_cap=(u - cap) / n, delta_high=(v - target) / h).items():
        checked(float(row[key]) == float(value), "Wrong field " + key)
    feasible = cert["price_feasible"] == "True"
    if feasible:
        price = replay.direct(read_action(cert, "price", split), Q(cert["price_multiplier"]), True)
        checked(price.sums == (Q(cert["price_overall"]), Q(cert["price_high"])), "Wrong price")
        extra = max(price.sums[0] - cap, Q(0))
        for key, value in dict(required_mae=price.sums[0] / n, extra_mae=extra / n,
                               extra_pct=100 * extra / cap).items():
            checked(float(row[key]) == float(value), "Wrong inverse cost " + key)
    else:
        checked(all(pd.isna(row[k]) for k in ("extra_mae", "required_mae", "extra_pct")),
                "Reported a price for an impossible target")
    least = replay.direct(replay.medians(split, high_only=True)).sums[1]
    checked((least <= PRICE * target) == feasible and float(least / h) == float(row["least_tail"]),
            "Wrong least high loss or feasibility")
    original = numeric_fields("exact", best.sums, replay.limits, replay.n, replay.h)
    naive = numeric_fields("binary64", replay.rounded(actions), replay.limits, replay.n, replay.h)
    cheap = replay.medians(split)
    checked(float(replay.direct(cheap).sums[0] / n) == float(row["least_overall"]),
            "Wrong least ordinary loss")
    checked(naive["binary64_cap_change"] == float(row["binary64_cap_change"]),
            "Wrong binary64 comparison")
    interior = tuple((1 - SHIFT) * s + SHIFT * c for s, c in zip(actions, cheap, strict=True))
    safe = numeric_fields("inside", replay.rounded(interior), replay.limits, replay.n, replay.h)
    for k in ("original", "material"):
        checked(original["exact_" + k] == row[k] and naive["binary64_" + k] == row["binary64_" + k],
                "Reported pass changed")
    checked((float(row["mae"]), float(row["mae_high"]), float(row["gain_pct"]))
            == (original["exact_mae"], original["exact_high"], original["exact_gain_pct"]),
            "Printed losses disagree with direct calculation")
    checked((replay.n, replay.h, len(replay.groups), feasible)
            == (row["n"], row["high"], row["groups"], row["target_reachable"]), "Metadata mismatch")
    return dict(task=cert["task"], seconds=int(cert["seconds"]), family=cert["family"],
                n=replay.n, high=replay.h, high_groups=sum(x > 0 for x in replay.high),
                misses=best.missed, false_positives=best.false,
                tree_misses=replay.refs[REFS[0]].missed, tree_false=replay.refs[REFS[0]].false,
                mix_misses=replay.refs["mix"].missed, mix_false=replay.refs["mix"].false,
                pool_misses=replay.refs["pool"].missed, pool_false=replay.refs["pool"].false,
                inside_plus=float(interior[0]), inside_minus=float(interior[-1]),
                **original, **naive, **safe, **replay.deletions(best))


def run(folder):
    data.dv.check_seals()
    with (folder / "certificates.csv").open(newline="") as f:
        certs = list(csv.DictReader(f))
    keys = ["task", "seconds", "family"]
    ceiling = pd.read_csv(folder / "ceiling.csv", float_precision="round_trip").set_index(
        keys, verify_integrity=True)
    lookup = {(v["task"], int(v["seconds"]), v["family"]): v for v in certs}
    expected = {(tag, sec, k) for tag in data.dv.EARTH for sec in (1, 3, 5)
                for k in ("common", "split")}
    checked(len(certs) == len(expected) and set(lookup) == set(ceiling.index) == expected,
            "Unexpected coverage")
    rows = []
    for task in data.dv.EARTH:
        for sec, y, group, cut, forecasts, _ in data.load("earthquake", task):
            replay = Replay(y, group, cut, forecasts)
            frozen = {"B": replay.floating(replay.a_float).sums,
                      "step": replay.rounded((Q(1, 20),))}
            for family in ("common", "split"):
                key = task, sec, family
                row = ceiling.loc[key]
                checked(row["threshold"] == cut and row["high_groups"] == sum(x > 0 for x in replay.high),
                        "Support changed")
                for name, (u, v) in frozen.items():
                    a, b = replay.refs[REFS[0]].sums
                    checked(float(u / replay.n) == row[name + "_mae"]
                            and float(v / replay.h) == row[name + "_high"]
                            and (u <= a and v < b) == row[name + "_tree"]
                            and (u <= replay.limits[0] and v < replay.limits[1]) == row[name + "_joint"],
                            "Static control changed")
                rows.append(verify(replay, lookup[key], row))
            del replay
            print(task, sec, "verified", flush=True)
    result = pd.DataFrame(rows)
    checked(len(result) == len(expected) and set(result.set_index(keys).index) == expected,
            "Missing output")
    result.to_csv(folder / "verification.csv", index=False, mode="x", float_format="%.17g")
    print(result.groupby("family")[["exact_original", "exact_material", "binary64_original",
                                    "binary64_material", "inside_original", "inside_material"]].sum()
          .to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("results/correction"))
    run(parser.parse_args().folder)
