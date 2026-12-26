"""Paired evaluation with whole-sequence inference for fixed waveform predictions."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import log, log1p

import numpy as np


def _mean(x):
    return float(np.mean(x, dtype=float)) if len(x) else np.nan


def _divide(a, b):
    return np.divide(a, b, out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan),
                     where=np.asarray(b) > 0)


@dataclass
class _Groups:
    ids: np.ndarray
    counts: np.ndarray

    @classmethod
    def make(cls, labels):
        _, ids, counts = np.unique(labels, return_inverse=True, return_counts=True)
        return cls(ids.reshape(-1), counts)

    def sums(self, x):
        return np.bincount(self.ids, weights=x, minlength=len(self.counts)).astype(float, copy=False)

    def equal(self, x):
        return _mean(self.sums(x) / self.counts)


class _Cohort:
    def __init__(self, y, threshold, fold, event, sequence, clean):
        self.y = np.asarray(y, float)
        fold, event, seq, self.clean = map(np.asarray, (fold, event, sequence, clean))
        if (not self.y.size or self.y.ndim != 1 or not np.isfinite(self.y).all()
                or not np.isscalar(threshold) or not np.isfinite(threshold)
                or any(x.shape != self.y.shape for x in (fold, event, seq, self.clean))
                or self.clean.dtype != bool
                or any(x.dtype.kind not in "iu" or x.min() < 0 for x in (fold, event, seq))):
            raise ValueError("Expected aligned finite outcomes, nonnegative IDs and a clean mask")
        self.t = float(threshold)
        self.high = high = self.y >= self.t
        self.seq = _Groups.make(seq)
        self.event = _Groups.make(event)
        self.by_fold = np.empty(len(self.seq.counts), dtype=fold.dtype)
        self.by_fold[self.seq.ids] = fold
        seq_for_event = np.empty(len(self.event.counts), dtype=int)
        seq_for_event[self.event.ids] = self.seq.ids
        if (not np.array_equal(self.by_fold[self.seq.ids], fold)
                or not np.array_equal(seq_for_event[self.event.ids], self.seq.ids)):
            raise ValueError("A sequence crosses folds or an event crosses sequences")
        self.tail_event = _Groups.make(event[high])
        self.tail_seq = _Groups.make(self.seq.ids[high])
        self.tail_map = np.unique(self.seq.ids[high])
        self.tail_mass = {}
        self.tail_unit = 1
        self.tail_cache = {}

    def support(self):
        h = self.high
        size = self.tail_seq.counts
        nh = int(h.sum())
        mixed = self.event.sums(h)
        return dict(n=len(self.y), high=nh, threshold=self.t, folds=len(np.unique(self.by_fold)),
                    sequences=len(self.seq.counts), high_sequences=len(size),
                    events=len(self.event.counts), high_events=len(self.tail_event.counts),
                    mixed_events=int(((mixed > 0) & (mixed < self.event.counts)).sum()),
                    clean_n=int(self.clean.sum()), clean_high=int((self.clean & h).sum()),
                    largest_high_share=float(size.max()/nh) if nh else np.nan,
                    effective_high_sequences=nh**2/float(np.square(size.astype(float)).sum())
                    if nh else np.nan)

    def score(self, name, values):
        a = np.asarray(values, float)
        if a.shape != self.y.shape or not np.isfinite(a).all():
            raise ValueError(f"Missing or invalid predictions for {name}")
        loss = np.abs(a-self.y)
        if not np.isfinite(loss).all():
            raise ArithmeticError("Unrepresentable losses")
        h = self.high
        alarm = a >= self.t
        tail = loss[h]
        unit, pieces = _tail_parts(a[h], self.y[h], self.tail_seq)
        mass = self.tail_mass[name] = Fraction(sum(pieces), unit)
        self.tail_unit = max(self.tail_unit, unit)
        if (len(self.tail_cache)+1)*len(pieces) <= 1_000_000:
            self.tail_cache[name] = unit, pieces
        return dict(method=name, overall=_mean(loss), tail=float(mass/len(tail)) if len(tail) else np.nan,
                    below=_mean(loss[~h]),
                    event_overall=self.event.equal(loss), event_tail=self.tail_event.equal(tail),
                    clean_overall=_mean(loss[self.clean]), clean_tail=_mean(tail[self.clean[h]]),
                    miss=int((~alarm & h).sum()), false_alarm=int((alarm & ~h).sum()),
                    hit=int((alarm & h).sum()), tail_bias=_bias(a[h], self.y[h]))


def _bias(a, y):
    if not len(y):
        return np.nan
    unit, encode = _scale(a, y)
    return (sum(map(encode, a)) - sum(map(encode, y))) / (unit*len(y))


def _scale(*arrays):
    unit = 1 << max(0, 53 - min(int(np.frexp(x)[1].min()) for x in arrays))

    def integer(x):
        p, q = float(x).as_integer_ratio()
        return p * (unit // q)

    return unit, integer


def _tail_parts(a, y, groups):
    """Exact high-label totals for each sequence, including all resamples."""
    if not len(y):
        return 1, []
    unit, integer = _scale(a, y)
    pieces = [0] * len(groups.counts)
    for p, z, k in zip(a, y, groups.ids, strict=True):
        pieces[k] += abs(integer(p)-integer(z))
    return unit, pieces


def _signed_parts(a, b, y, groups):
    unit, integer = _scale(a, b, y)
    pieces = [0] * len(groups.counts)
    for p, q, label, k in zip(a, b, y, groups.ids, strict=True):
        z = integer(label)
        pieces[k] += abs(integer(p)-z)-abs(integer(q)-z)
    return unit, pieces


def _exact_changes(a, b, y, groups):
    """Use exact integer differences when summation could affect a deletion."""
    unit, pieces = _signed_parts(a, b, y, groups)

    def mean(value, n):
        if n == 0:
            return np.nan
        v = value / (unit*n)
        if value and v == 0:
            raise ArithmeticError("Exact sign would underflow")
        return v

    size = len(y)
    total = sum(pieces)
    leave = np.fromiter((mean(total-d, size-int(n)) for d, n in zip(pieces, groups.counts)),
                        dtype=float, count=len(pieces))
    sums = np.fromiter((d/unit for d in pieces), dtype=float, count=len(pieces))
    return mean(total, size), leave, sums


def _changes(a, b, y, groups):
    size = len(y)
    if not size:
        return np.nan, np.empty(0), np.empty(0), False
    loss, ref = np.abs(a-y), np.abs(b-y)
    sums = groups.sums(loss-ref)
    total = sums.sum()
    drop = total - sums
    # A conservative forward-error trigger only. No tolerance enters a decision.
    guard = 32*size*np.finfo(float).eps*(loss.sum()+ref.sum())
    # A nonzero numerator can round to a signed zero after division if
    # the usual relative error bound itself underflows on tiny inputs.
    guard = max(guard, size*np.finfo(float).tiny)
    ambiguous = abs(total) <= guard or np.any(np.abs(drop) <= guard)
    if ambiguous and not np.array_equal(a, b):
        return (*_exact_changes(a, b, y, groups), True)
    return total/size, _divide(drop, size-groups.counts), sums, False


def _limits(row, name, values):
    valid = values[np.isfinite(values)]
    q = np.quantile(valid, [.025, .975], method="linear") if len(valid) else (np.nan, np.nan)
    row[name+"_lo"], row[name+"_hi"] = map(float, q)


def _log_ratio(top, bottom):
    if not top or not bottom:
        return np.nan
    p = top.numerator * bottom.denominator
    q = top.denominator * bottom.numerator
    if 2*p >= q and p <= 2*q:
        return log1p((p-q)/q)
    return log(p)-log(q)


def _logs(top, bottom):
    return np.fromiter((_log_ratio(p, q) for p, q in zip(top, bottom, strict=True)),
                       dtype=float, count=len(top))


def _influence(a, b, y, groups, estimate):
    """Recompute near-zero changes using a single exact numerator per deletion."""
    if not np.isfinite(estimate) or len(groups.counts) < 2 or np.array_equal(a, b):
        return estimate
    n = len(y)
    factor = 64 * n * np.finfo(float).eps
    bound = factor * (np.abs(a-y).sum() + np.abs(b-y).sum()) / (n-int(groups.counts.max()))
    if estimate > max(bound, np.finfo(float).tiny):
        return estimate
    unit, pieces = _signed_parts(a, b, y, groups)
    total = sum(pieces)
    return max(abs(total*int(k)-piece*n) / (unit*n*(n-int(k)))
               for k, piece in zip(groups.counts, pieces, strict=True))


def _pair(c, a, b, name, ref):
    h = c.high
    d, leave, sums, exact = _changes(a, b, c.y, c.seq)
    _, tail_leave, _, exact_h = _changes(a[h], b[h], c.y[h], c.tail_seq)
    loss, base = c.tail_mass[name], c.tail_mass[ref]
    dh = float((loss-base)/len(c.tail_seq.ids)) if len(c.tail_seq.ids) else np.nan
    # Removing an ordinary-only sequence leaves the high error unchanged.
    all_tail = np.full(len(leave), dh)
    all_tail[c.tail_map] = tail_leave
    ok = np.isfinite(leave) & np.isfinite(all_tail)
    wins = (leave <= 0.) & (all_tail < 0.)
    passed = bool(d <= 0. and loss < base)
    gain = float((base-loss)/base) if base else np.nan
    log_effect = _log_ratio(base, loss)
    row = dict(method=name, reference=ref, delta=float(d), delta_tail=float(dh),
               gain=float(gain), log_gain=log_effect, passed=int(passed),
               material=int(passed and 20*loss <= 19*base),
               protected_2pct=int(passed and 50*loss <= 49*base),
               robust=int(passed and ok.all() and wins.all()),
               deletion_passes=int(wins.sum()), empty_deletions=int((~ok).sum()),
               exact_recheck=int(exact), exact_recheck_tail=int(exact_h))
    for suffix, change, after in (("", d, leave), ("_tail", dh, all_tail)):
        valid = after[np.isfinite(after)]
        row["worst_delta"+suffix] = float(valid.max()) if len(valid) else np.nan
        row["best_delta"+suffix] = float(valid.min()) if len(valid) else np.nan
        estimate = float(np.max(abs(valid-change))) if len(valid) else np.nan
        row["max_influence"+suffix] = (_influence(a[h], b[h], c.y[h], c.tail_seq, estimate)
                                        if suffix else _influence(a, b, c.y, c.seq, estimate))
    return row, sums


def _tail_table(c, predictions, names):
    """One common power-of-two scale across all methods and batches."""
    table = np.empty((len(c.tail_map), 1+len(names)), dtype=object)
    table[:, 0] = c.tail_seq.counts
    for name, j in names.items():
        if name in c.tail_cache:
            unit, pieces = c.tail_cache[name]
        else:
            a = np.asarray(predictions[name], float)
            unit, pieces = _tail_parts(a[c.high], c.y[c.high], c.tail_seq)
        multiplier = c.tail_unit // unit
        table[:, j] = [p*multiplier for p in pieces]
    return table


class _Draws:
    """Stream the same sequence weights for all pairs, with exact replay on demand."""

    def __init__(self, c, seed, draws):
        self.c, self.seed, self.draws = c, seed, draws
        self.states = {}
        self.peak = 0

    def _blocks(self, fold_id, m, mask=None):
        rng = np.random.default_rng([self.seed, int(fold_id)])
        chunk = max(1, min(256, 2_000_000 // m))
        for start in range(0, self.draws, chunk):
            n = min(chunk, self.draws-start)
            sl = slice(start, start+n)
            if mask is None:
                self.states[fold_id, start] = rng.bit_generator.state
            elif not mask[sl].any():
                continue
            else:
                rng.bit_generator.state = self.states[fold_id, start]
            keys = rng.integers(m, size=(n, m), dtype=np.int64)
            keys += m * np.arange(n)[:, None]
            counts = np.bincount(keys.ravel(), minlength=keys.size).reshape(keys.shape)
            yield sl, counts

    def sample(self, ordinary, high):
        out = np.zeros((self.draws, ordinary.shape[1]))
        rare = np.zeros((self.draws, high.shape[1]), dtype=object)
        by_fold, tail_map = self.c.by_fold, self.c.tail_map
        for k in np.unique(by_fold):
            idx = np.flatnonzero(by_fold == k)
            hit = np.flatnonzero(by_fold[tail_map] == k)
            sel = np.searchsorted(idx, tail_map[hit])
            block, hblock = ordinary[idx], high[hit]
            for sl, counts in self._blocks(k, len(idx)):
                self.peak = max(self.peak, int(counts.max()))
                out[sl] += np.dot(counts.astype(float), block)
                if len(hit):
                    # Keep the rare matrix as Python integers, including the counts.
                    rare[sl] += np.dot(counts[:, sel], hblock)
        if (out[:, 0] <= 0).any() or (rare[:, 0] < 0).any() or not np.isfinite(out).all():
            raise ArithmeticError("Nonfinite or empty ordinary bootstrap")
        self.count = out[:, 0].astype(np.int64).astype(object)
        return out, rare

    def _replay(self, mask, pieces):
        sums = np.asarray(pieces, dtype=object)
        total = np.zeros(self.draws, dtype=object)
        for k in np.unique(self.c.by_fold):
            values = sums[self.c.by_fold == k]
            active = np.flatnonzero(values)
            if not len(active):
                continue
            for sl, counts in self._blocks(k, len(values), mask):
                take = mask[sl]
                local = total[sl]
                local[take] += np.dot(counts[take][:, active], values[active])
        return total[mask]

    def ordinary(self, numerator, count, a, b, scale):
        delta = numerator/count
        protected = numerator <= 0.
        n = len(self.c.y)
        # A draw's absolute losses are bounded by the full sum times the largest
        # multiplicity. Cover rounding in row subtraction, group sums and dots.
        guard = 32*np.finfo(float).eps*n*self.peak*(scale*n)
        near = np.abs(numerator) <= max(guard, n*self.peak*np.finfo(float).tiny)
        if near.any() and not np.array_equal(a, b):
            unit, pieces = _signed_parts(a, b, self.c.y, self.c.seq)
            exact = self._replay(near, pieces)
            protected[near] = exact <= 0
            delta[near] = exact / (self.count[near]*unit)
        return delta, protected

    def shift(self, delta, samples, names, predictions, scores):
        """Resolve a possible cancellation between two overall changes."""
        n = len(self.c.y)
        scale = sum(scores[k]["overall"] for k in names)
        guard = max(64*np.finfo(float).eps*n*scale, np.finfo(float).tiny)
        near = np.abs(samples)*self.count.astype(float) <= guard*self.peak*n
        if abs(delta) > guard and not near.any():
            return delta, samples
        a, b, f, g = (np.asarray(predictions[k], float) for k in names)
        if np.array_equal(a, f) and np.array_equal(b, g):
            return 0., np.zeros_like(samples)
        unit, pieces = _signed_parts(a, b, self.c.y, self.c.seq)
        other, full = _signed_parts(f, g, self.c.y, self.c.seq)
        common = max(unit, other)
        left, right = common//unit, common//other
        for k, value in enumerate(full):
            pieces[k] = left*pieces[k] - right*value
        if near.any():
            samples[near] = self._replay(near, pieces) / (self.count[near]*common)
        return sum(pieces)/(common*n), samples


def _ratios(num, den):
    """Integer vector division with missing values for undefined endpoints."""
    valid = den > 0
    out = np.full(len(den), np.nan)
    out[valid] = num[valid]/den[valid]
    return out


def _summarize(row, d, protected, den, loss, base):
    dh = _ratios(loss-base, den)
    gain = _ratios(base-loss, base)
    log_effect = _logs(base, loss)
    valid = den > 0
    joint = protected & (loss < base)
    row.update(empty_draws=int((~valid).sum()), boot_joint=_mean(joint[valid]),
               boot_material=_mean((joint & (20*loss <= 19*base))[valid]),
               boot_protected_2pct=_mean((joint & (50*loss <= 49*base))[valid]),
               zero_reference_draws=int((valid & (base == 0)).sum()),
               zero_method_draws=int((valid & (loss == 0)).sum()))
    stats = dict(delta=d, delta_tail=dh, gain=gain, log_gain=log_effect)
    for key, vals in stats.items():
        _limits(row, key, vals)
    stats.update(loss=loss, base=base, den=den)
    return stats


def _batch(c, predictions, scores, pairs, weights):
    ordinary = np.empty((len(c.seq.counts), 1+len(pairs)))
    ordinary[:, 0] = c.seq.counts
    names = {k: j for j, k in enumerate(dict.fromkeys(k for pair in pairs for k in pair), 1)}
    high = _tail_table(c, predictions, names)
    rows = {}
    for i, key in enumerate(pairs):
        a, b = (np.asarray(predictions[name], float) for name in key)
        rows[key], ordinary[:, 1+i] = _pair(c, a, b, *key)
    full, tail = weights.sample(ordinary, high)
    den = tail[:, 0]*c.tail_unit
    for i, (key, row) in enumerate(rows.items()):
        a, b = (np.asarray(predictions[name], float) for name in key)
        scale = sum(scores[k]["overall"] for k in key)
        d, protected = weights.ordinary(full[:, 1+i], full[:, 0], a, b, scale)
        loss, base = (tail[:, names[k]] for k in key)
        yield key, row, _summarize(row, d, protected, den, loss, base)


def _contrast(thin, full, rows, stats, weights, predictions, scores):
    row = dict(thin_method=thin[0], thin_reference=thin[1],
               full_method=full[0], full_reference=full[1])
    thin_draw, full_draw = stats[thin], stats[full]
    ta, tb = thin_draw["loss"], thin_draw["base"]
    fa, fb = full_draw["loss"], full_draw["base"]
    overall, resampled = weights.shift(rows[thin]["delta"]-rows[full]["delta"],
                                       thin_draw["delta"]-full_draw["delta"],
                                       thin+full, predictions, scores)
    # Use integer numerators through the subtraction in each paired draw.
    samples = dict(abs_gain_shift=_ratios(tb-ta-fb+fa, thin_draw["den"]),
                   gain_shift=_ratios(fa*tb-ta*fb, tb*fb),
                   log_gain_shift=_logs(tb*fa, ta*fb),
                   overall_shift=resampled)
    for name, values in samples.items():
        _limits(row, name, values)
        row[name+"_draws"] = int(np.isfinite(values).sum())
    row.update(overall_shift=overall, abs_gain_shift=np.nan, gain_shift=np.nan)
    # Compute the thresholded contrasts before converting to binary64.
    nh = len(weights.c.tail_seq.ids)
    a, b, c, d = (weights.c.tail_mass[k] for k in (*thin, *full))
    row["log_gain_shift"] = _log_ratio(b*c, a*d)
    if nh:
        row["abs_gain_shift"] = float(((b-a)-(d-c))/nh)
    if b and d:
        gap = c/d-a/b
        row.update(gain_shift=float(gap), nondecreasing=int(gap >= 0),
                   growth_2pt=int(50*gap >= 1))
    else:
        row.update(nondecreasing=0, growth_2pt=0)
    return row


def evaluate(y, threshold, fold, event, sequence, clean, predictions, pairs, *,
             seed, draws=2000, scarcity=()):
    """Evaluate one catalogue and deadline. Reuse the catalogue seed across calls.

    Predictions map method names to full row-order vectors. Each pair names a
    candidate and a reference. A scarcity entry concatenates a thinned pair
    and a full-data pair, in that order. All predictions share the same rows.
    """
    c = _Cohort(y, threshold, fold, event, sequence, clean)
    pairs = [tuple(p) for p in pairs]
    scarcity = [tuple(k) for k in scarcity]
    if (not predictions or not all(isinstance(k, str) and k for k in predictions)
            or len(set(pairs)) != len(pairs) or len(set(scarcity)) != len(scarcity)
            or any(len(p) != 2 or any(k not in predictions for k in p) for p in pairs)
            or any(len(k) != 4 or k[:2] not in pairs or k[2:] not in pairs for k in scarcity)
            or not isinstance(seed, (int, np.integer)) or seed < 0
            or not isinstance(draws, (int, np.integer)) or draws <= 0):
        raise ValueError("Invalid model, contrast, seed or number of resamples")
    scores = {name: c.score(name, a) for name, a in predictions.items()}
    rows, stats = {}, {}
    weights = _Draws(c, seed, draws)
    # Bound aggregate matrices, allowing extra space for exact high totals.
    g, h = len(c.seq.counts), len(c.tail_seq.counts)
    step = max(1, (29_000_000-g-h)//(g+12*h))
    for start in range(0, len(pairs), step):
        for key, row, samples in _batch(c, predictions, scores, pairs[start:start+step], weights):
            rows[key], stats[key] = row, samples
    shifts = [_contrast(k[:2], k[2:], rows, stats, weights, predictions, scores) for k in scarcity]
    return dict(support=[dict(**c.support(), seed=int(seed), draws=int(draws))],
                scores=list(scores.values()), pairs=list(rows.values()), scarcity=shifts)
