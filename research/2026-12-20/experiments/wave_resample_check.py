"""Independent, post-release audit of sequence omissions and stratified resampling."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from fractions import Fraction
import math
from pathlib import Path
import sys

import numpy as np

from experiments import wave_public as public


@dataclass
class Groups:
    order: np.ndarray
    starts: np.ndarray
    size: np.ndarray
    high: np.ndarray
    high_size: np.ndarray
    strata: list
    bound: int


def _groups(y, threshold, fold, sequence):
    """Sort records fold first and sequence second. Group by runs, including mixed runs."""
    if (y.ndim != 1 or not y.size or not np.isfinite(y).all() or not np.isfinite(threshold)
            or any(x.shape != y.shape or x.dtype.kind not in "iu" or x.min() < 0
                   for x in (fold, sequence))):
        raise ValueError("Invalid labels, folds or sequence identifiers")
    order = np.lexsort((sequence, fold))
    f, s = fold[order], sequence[order]
    starts = np.r_[0, 1+np.flatnonzero((f[:-1] != f[1:]) | (s[:-1] != s[1:]))]
    if len(np.unique(s[starts])) != len(starts):
        raise ValueError("A sequence crosses test folds")
    size = np.diff(np.r_[starts, len(y)])
    high = y[order] >= threshold
    high_size = np.add.reduceat(high, starts, dtype=np.int64)
    ids, counts = np.unique(f[starts], return_counts=True)
    strata, at, bound = [], 0, 0
    for k, m in zip(ids, counts, strict=True):
        rows = slice(at, at+int(m))
        strata.append((int(k), rows))
        # Even drawing only the largest sequence in each stratum respects this bound.
        bound += int(m)*int(size[rows].max())
        at = rows.stop
    return Groups(order, starts, size, high, high_size, strata, bound)


def _layout(groups, y, predictions):
    """Choose a common binary grid and a safe number of bits per signed digit."""
    bottom, top = 0, 1
    for x in (y, *predictions.values()):
        if x.shape != y.shape or x.dtype != np.float64 or not np.isfinite(x).all():
            raise ValueError("Expected aligned finite binary64 forecasts")
        exponents = np.frexp(x)[1]
        bottom = min(bottom, max(-1074, int(exponents.min())-53))
        top = max(top, int(exponents.max()))
    # A digit of a-b has absolute value below 2**(bits+1). Even the sum
    # of absolute values in any bootstrap draw is strictly below 2**53.
    bits = 52-groups.bound.bit_length()
    if bits < 1:
        raise ArithmeticError("Cannot certify integer sums for this sampling frame")
    return bits, tuple(reversed(range(bottom, top, bits)))


def _digits(x, order, powers):
    """Remove successive leading signed digits exactly, before any subtraction."""
    remainder = x[order]
    for power in powers:
        with np.errstate(under="ignore"):
            digit = np.trunc(np.ldexp(remainder, -power))
        remainder -= np.ldexp(digit, power)
        yield digit
    if remainder.any():
        raise ArithmeticError("Unresolved digits in binary64 inputs")


def _integer(matrix, bits):
    """Join exact integer columns with arbitrary precision, including signed carries."""
    result = matrix[:, 0].astype(np.int64).astype(object)
    for digit in matrix[:, 1:].T:
        result = result*(1 << bits) + digit.astype(np.int64).astype(object)
    if (result < 0).any():
        raise ArithmeticError("Negative reconstructed loss")
    return result


def _draw(groups, all_rows, rare_rows, seed, draws):
    """Stream independent per-fold choices. Both tables use each multiplicity exactly once."""
    total = np.zeros((draws, all_rows.shape[1]))
    rare = np.zeros_like(total)
    pos = 0
    for k, rows in groups.strata:
        rng = np.random.default_rng([seed, k])
        m = rows.stop-rows.start
        selected = np.flatnonzero(groups.high_size[rows])
        high = rare_rows[pos:pos+len(selected)]
        pos += len(selected)
        step = max(1, min(draws, 1_250_000//m))
        for start in range(0, draws, step):
            n = min(step, draws-start)
            weights = np.empty((n, m))
            for w, choices in zip(weights, rng.choice(m, size=(n, m)), strict=True):
                w[:] = np.bincount(choices, minlength=m)
            total[start:start+n] += np.dot(weights, all_rows[rows])
            if len(selected):
                rare[start:start+n] += np.dot(weights[:, selected], high)
    for matrix in (total, rare):
        if not np.isfinite(matrix).all() or not np.array_equal(matrix, np.trunc(matrix)):
            raise ArithmeticError("Nonintegral resampled mass")
    return total, rare


@dataclass
class Totals:
    by_group: np.ndarray
    by_high_group: np.ndarray
    overall: np.ndarray  # First entry is the original sample, followed by draws.
    tail: np.ndarray


def _totals(groups, y, predictions, names, bits, powers, seed, draws):
    """Reconstruct unsigned loss separately for each method and for each denominator."""
    width = 1 + len(names)*len(powers)
    full = np.empty((len(groups.size), width))
    rare = np.empty((np.count_nonzero(groups.high_size), width))
    full[:, 0] = groups.size
    active = groups.high_size > 0
    rare[:, 0] = groups.high_size[active]
    labels = list(_digits(y, groups.order, powers))
    columns = {None: slice(0, 1)}
    i = 1
    for name in names:
        x = predictions[name]
        negative = (x < y)[groups.order]
        columns[name] = slice(i, i+len(powers))
        for a, b in zip(_digits(x, groups.order, powers), labels, strict=True):
            d = a-b
            np.negative(d, out=d, where=negative)
            full[:, i] = np.add.reduceat(d, groups.starts)
            d[~groups.high] = 0.
            rare[:, i] = np.add.reduceat(d, groups.starts)[active]
            i += 1
    del labels
    total, tail = _draw(groups, full, rare, seed, draws)

    def combine(original, replication, region):
        vector = _integer(original[:, region], bits)
        values = _integer(replication[:, region], bits)
        return vector, np.concatenate((np.array([sum(vector)], object), values))

    result = {}
    for name, region in columns.items():
        a, b = combine(full, total, region)
        c, d = combine(rare, tail, region)
        result[name] = Totals(a, c, b, d)
    return result


def _divide(numerator, denominator):
    valid = denominator > 0
    values = np.full(len(denominator), np.nan)
    values[valid] = numerator[valid] / denominator[valid]
    if not np.isfinite(values[valid]).all() or ((values == 0.) & (numerator != 0)).any():
        raise ArithmeticError("Unrepresentable nonzero ratio")
    return values


def _logs(numerator, denominator):
    def compute(x, y):
        if not x or not y:
            return math.nan
        hi, lo = max(x, y), min(x, y)
        magnitude = (math.log(hi)-math.log(lo) if hi.bit_length()-lo.bit_length() > 1022
                     else math.log1p((hi-lo)/lo))
        return magnitude if x >= y else -magnitude
    return np.fromiter((compute(x, y) for x, y in zip(numerator, denominator, strict=True)), float)


def _limits(sample):
    """Linear interpolation of sorted finite values, independent of the quantile routine."""
    x = np.sort(sample[np.isfinite(sample)])
    if not len(x):
        return math.nan, math.nan

    def percentile(p):
        rank = p*(len(x)-1)
        i = int(rank)
        lo, hi = float(x[i]), float(x[min(i+1, len(x)-1)])
        f = rank-i
        return lo+(hi-lo)*f if f < .5 else hi-(hi-lo)*(1.-f)
    return percentile(.025), percentile(.975)


def _check_lower(numerator, denominator, observed):
    """Certify the sign of the scarcity endpoint even at an interpolation boundary."""
    ratios = sorted(Fraction(x, y) for x, y in zip(numerator, denominator, strict=True) if y)
    if not ratios:
        return
    i, r = divmod(len(ratios)-1, 40)
    positive = (40-r)*ratios[i]+r*ratios[min(i+1, len(ratios)-1)] > 0
    if positive != (float(observed) > 0.):
        raise ArithmeticError("Ambiguous or inconsistent lower scarcity endpoint")


class Audit:
    def __init__(self):
        self.results = dict(exact_checks=0, interval_checks=0, max_point_error=0.,
                            max_omission_error=0., max_interval_error=0.)

    def exact(self, row, **expected):
        for key, value in expected.items():
            actual = float(row[key])
            if actual != value and not (math.isnan(actual) and math.isnan(value)):
                raise ArithmeticError("Wrong "+key)
            self.results["exact_checks"] += 1

    def compare(self, row, key, value, kind):
        actual = float(row[key])
        if math.isnan(value) and math.isnan(actual):
            return
        if (not math.isfinite(actual) or not math.isfinite(value)
                or not math.isclose(actual, value, rel_tol=2.e-11, abs_tol=2.e-11)):
            raise ArithmeticError("Inconsistent "+key)
        if kind != "interval" and np.sign(actual) != np.sign(value):
            raise ArithmeticError("Wrong sign of "+key)
        field = "max_"+kind+"_error"
        self.results[field] = max(self.results[field], float(abs(actual-value)))

    def series(self, row, name, vector, shift=False):
        self.compare(row, name, vector[0], "point")
        draws = vector[1:]
        if shift:
            self.exact(row, **{name+"_draws": np.isfinite(draws).sum()})
        lo, hi = _limits(draws)
        self.compare(row, name+"_lo", lo, "interval")
        self.compare(row, name+"_hi", hi, "interval")
        self.results["interval_checks"] += 1
        if name == "gain_shift" and (float(row["gain_shift_lo"]) > 0.) != (lo > 0.):
            raise ArithmeticError("Wrong lower scarcity endpoint sign")


def _omissions(audit, row, groups, a, b, unit):
    ok = np.ones(len(groups.size), bool)
    valid = np.ones_like(ok)
    for suffix, sizes, x, y in (("", groups.size, a.by_group, b.by_group),
                                 ("_tail", groups.high_size, a.by_high_group, b.by_high_group)):
        active = sizes > 0
        n = int(sizes.sum())
        loss = x-y
        total = sum(loss)
        remain = total-loss
        valid &= sizes < n
        ok[active] &= remain < 0 if suffix else remain <= 0
        ok[~active] &= total < 0
        kept = n-sizes[active].astype(object)
        after = _divide(remain, kept*unit)
        finite = after[np.isfinite(after)]
        if n and not active.all():
            finite = np.append(finite, total/(unit*n))
        influence = _divide(abs(n*loss-total*sizes[active].astype(object)), kept*(unit*n))
        peak = (float(np.nanmax(influence)) if np.isfinite(influence).any()
                else 0. if len(finite) else math.nan)
        audit.compare(row, "max_influence"+suffix, peak, "omission")
        audit.compare(row, "worst_delta"+suffix, finite.max() if len(finite) else math.nan, "omission")
        audit.compare(row, "best_delta"+suffix, finite.min() if len(finite) else math.nan, "omission")
    wins = (ok & valid).sum()
    passed = a.overall[0] <= b.overall[0] and a.tail[0] < b.tail[0]
    audit.exact(row, deletion_passes=wins, empty_deletions=(~valid).sum(),
                robust=int(passed and wins == len(valid)))


def _pair(audit, row, groups, a, b, counts, unit):
    _omissions(audit, row, groups, a, b, unit)
    cost = a.overall-b.overall
    benefit = b.tail-a.tail
    valid = counts.tail[1:] > 0
    joint = (cost <= 0) & (benefit > 0)

    def rate(flags):
        return int(flags[1:][valid].sum())/int(valid.sum()) if valid.any() else math.nan

    audit.exact(row, empty_draws=(~valid).sum(), boot_joint=rate(joint), passed=int(joint[0]),
                zero_method_draws=(valid & (a.tail[1:] == 0)).sum(),
                zero_reference_draws=(valid & (b.tail[1:] == 0)).sum())
    for field, multiplier in (("protected_2pct", 50), ("material", 20)):
        passes = joint & (multiplier*benefit >= b.tail)
        audit.exact(row, **{field: int(passes[0]), "boot_"+field: rate(passes)})
    audit.series(row, "delta", _divide(cost, counts.overall*unit))
    audit.series(row, "delta_tail", _divide(-benefit, counts.tail*unit))
    audit.series(row, "gain", _divide(benefit, b.tail))
    audit.series(row, "log_gain", _logs(b.tail, a.tail))
    return cost, a.tail, b.tail


def _shift(audit, row, thin, base, counts, unit):
    cost, a, b = thin
    prior, c, d = base
    benefit, original = b-a, d-c
    num, den = benefit*d-original*b, b*d
    audit.exact(row, nondecreasing=int(den[0] > 0 and num[0] >= 0),
                growth_2pt=int(den[0] > 0 and num[0]*50 >= den[0]))
    _check_lower(num[1:], den[1:], row["gain_shift_lo"])
    audit.series(row, "gain_shift", _divide(num, den), True)
    audit.series(row, "log_gain_shift", _logs(b*c, d*a), True)
    audit.series(row, "abs_gain_shift", _divide(benefit-original, counts.tail*unit), True)
    audit.series(row, "overall_shift", _divide(cost-prior, counts.overall*unit), True)


def _blocks(pairs, capacity):
    block, names = [], set()
    for key in sorted(pairs):
        if len(names.union(key)) > capacity:
            yield block, sorted(names)
            block, names = [], set()
        block.append(key)
        names.update(key)
    if block:
        yield block, sorted(names)


def check_case(y, threshold, fold, sequence, predictions, support, pairs, shifts, *, seed,
               draws=2000, budget=10_000_000):
    """Check a complete comparison map. The budget limits temporary matrix entries."""
    if (not pairs or draws < 1 or any(len(k) != 2 or not set(k) <= predictions.keys() for k in pairs)
            or any(len(k) != 4 or k[:2] not in pairs or k[2:] not in pairs for k in shifts)):
        raise ValueError("Invalid comparison map or draws")
    y = np.asarray(y, float)
    groups = _groups(y, threshold, np.asarray(fold), np.asarray(sequence))
    bits, powers = _layout(groups, y, predictions)
    unit = 1 << -powers[-1]
    audit = Audit()
    n, h = len(groups.size), int(groups.high.sum())
    high_counts = groups.high_size[groups.high_size > 0]
    audit.exact(support, n=len(y), high=h, sequences=n, folds=len(groups.strata),
                high_sequences=len(high_counts), threshold=threshold,
                largest_high_share=int(high_counts.max())/h if h else math.nan,
                effective_high_sequences=h*h/sum(int(v)**2 for v in high_counts) if h else math.nan,
                seed=seed, draws=draws)
    capacity = max(2, budget//((n+2*draws)*len(powers)))
    needed = {part for key in shifts for part in (key[:2], key[2:])}
    keep = {}
    reference = None
    for block, names in _blocks(pairs, capacity):
        data = _totals(groups, y, predictions, names, bits, powers, seed, draws)
        counts = data[None]
        if reference is not None and (not np.array_equal(reference.overall, counts.overall)
                                      or not np.array_equal(reference.tail, counts.tail)):
            raise ArithmeticError("Resampling changed across method blocks")
        reference = counts
        for key in block:
            left, right = key
            try:
                series = _pair(audit, pairs[key], groups, data[left], data[right], counts, unit)
            except ArithmeticError as exc:
                raise ArithmeticError(f"{key} {exc}") from exc
            if key in needed:
                keep[key] = series
        del data
    for key, row in shifts.items():
        try:
            _shift(audit, row, keep[key[:2]], keep[key[2:]], reference, unit)
        except ArithmeticError as exc:
            raise ArithmeticError(f"{key} {exc}") from exc
    return dict(n=len(y), high=h, sequences=n, high_sequences=len(high_counts),
                draws=draws, empty_draws=int((reference.tail[1:] == 0).sum()), pairs=len(pairs),
                shifts=len(shifts), omissions=n*len(pairs), rate_checks=3*len(pairs), **audit.results)


def verify(route, *, seal_a, aggregate_a, seal_b=None, aggregate_b=None, tags=None,
           results=Path("results"), root=Path(".cache"), out=Path(".cache/wave-study-26dec")):
    """Require independently preserved digests for every prerequisite before private replay."""
    tags = list(public.CUT if tags is None else tags)
    if not tags or len(tags) != len(set(tags)) or not set(tags) <= public.CUT.keys():
        raise ValueError("Choose distinct registered catalogues")
    seals = {"A": seal_a}
    aggregates = {"A": aggregate_a}
    if route == "B":
        seals["B"], aggregates["B"] = seal_b, aggregate_b
    for digest in (*seals.values(), *aggregates.values()):
        if not digest:
            raise ValueError("Required forecast seal or aggregate digest missing")
        public.digest(digest)
    public.verify(route, results, seal_a=seal_a, seal_b=seal_b,
                  aggregate_a=aggregate_a, aggregate_b=aggregate_b)
    from experiments import wave_score as reader

    directory = results/"wave"
    locks = {r: reader.locks(directory, r, pin) for r, pin in seals.items()}
    tables = {tag: dict(public.load_tag(directory, route, tag)) for tag in tags}
    for r, pin in aggregates.items():
        if public.fingerprint(public.output_files(r), directory) != pin:
            raise ValueError("Aggregate changed before replay")
    answer = []
    for tag in tags:
        raw = reader.raw(root, tag)
        y, threshold, fold, _, sequence, _ = raw
        target = reader.seal.target_binding(*raw)
        if threshold != public.CUT[tag] or any(table[tag, k, t]["targets"] != target
                                               for table in locks.values() for k in public.FOLD
                                               for t in public.TIME):
            raise ValueError("Target binding differs from the recorded seal")
        for sec in public.TIME:
            predictions = reader.panel(out, route, tag, fold, sec, locks)
            if predictions.keys() != public.panel(route)[0]:
                raise ValueError("Forecast methods differ from released panel")
            pairs, shifts = ({k[2:]: v for k, v in tables[tag][name].items() if k[:2] == (tag, sec)}
                             for name in ("pairs", "scarcity"))
            result = check_case(y, threshold, fold, sequence, predictions,
                                tables[tag]["support"][tag, sec], pairs, shifts,
                                seed=28310+list(public.CUT).index(tag))
            answer.append(dict(route=route, tag=tag, seconds=sec, **result))
            del predictions
    return answer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("route", choices=("A", "B"))
    for kind in ("seal", "aggregate"):
        for label in ("a", "b"):
            p.add_argument(f"--{kind}-{label}", required=label == "a")
    p.add_argument("--tags", nargs="+", choices=list(public.CUT))
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--out", type=Path, default=Path(".cache/wave-study-26dec"))
    p.add_argument("--results", type=Path, default=Path("results"))
    rows = verify(**vars(p.parse_args()))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
