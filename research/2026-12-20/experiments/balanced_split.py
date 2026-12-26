"""P117. Equal and tiered designs on a fixed pool, one random coin per event."""
import argparse
from dataclasses import dataclass
import json
from math import log
from pathlib import Path

import numpy as np

from experiments.balanced_design import prescribe
from experiments.metrics import metadata
from experiments.ray_bounds import thresholds
from experiments.ray_policy import act, direction, high_count, slope, transfer
from experiments.ray_split import TAGS, membership, pack
from experiments.replay import DURATIONS


SCORES = (.30, .16, .10)
CAP = .25
POOLED = ("P117", "raw", "one_tier", "uniform", "within", "unlocked",
          "fixed_raw", "fixed_design")
OTHER = ("by_fold", "sequence_raw", "sequence_design")


@dataclass(frozen=True)
class Allocation:
    distance: np.ndarray
    tilt: float = 0.
    margin: float = 0.


def draw(root, dest):
    """Create a new assignment for an independent experiment, never overwrite."""
    panels = {}
    for tag in TAGS:
        src = tag.split("_")[0]
        _, _, event, _ = metadata(root/src, src, full=src != "ceed")
        panels[tag] = event
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x", encoding="utf-8") as f:
        data = {tag: pack(g) for tag, g in panels.items()}
        for tag, events in panels.items():
            membership(events, data[tag])
        json.dump(data, f, indent=2)
        f.write("\n")


def locks(t):
    return (3.95, 4., t-.05, t)


def proposed(d, g, score, prob, single=False):
    if single:
        tier, scores = np.zeros_like(score, dtype=int), (.12,)
    else:
        tier, scores = score, SCORES
    z, law = prescribe(d, g, tier, scores, prob)
    return Allocation(z, law.tilt, law.margin)


def plans(r, v, g, t, prob, kind):
    """Only unlabelled, pre-split quantities are arguments to this function."""
    d = direction(r, v, t, CAP, locks(t))
    score = np.where(v >= t-.5, 0, np.where(v >= t-1.5, 1, 2))
    chosen = proposed(d, g, score, prob)
    if kind == "sequence":
        return d, {"sequence_raw": Allocation(d), "sequence_design": chosen}
    if kind == "fold":
        return d, {"by_fold": chosen}
    if kind != "pooled":
        raise ValueError("Unknown audit")
    target = chosen.distance
    factor = float(target.sum()/d.sum()) if d.sum() else 0.
    before = np.bincount(g, weights=d)
    after = np.bincount(g, weights=target)
    ratio = np.divide(after, before, out=np.zeros_like(before), where=before > 0.)
    raw = Allocation(d)
    free = direction(r, v, t, CAP)
    return d, dict(P117=chosen, raw=raw, one_tier=proposed(d, g, score, prob, True),
                   uniform=Allocation(d*factor), within=Allocation(d*ratio[g], chosen.tilt),
                   unlocked=proposed(free, g, score, prob), fixed_raw=raw, fixed_design=chosen)


def cutoff(d, g, tilt, prob):
    vol = np.bincount(g, weights=d)
    limits = thresholds(vol, prob)
    extra = np.inf
    if tilt > 0.:
        z = tilt*vol
        # logaddexp avoids overflow even if a new design makes a very large group.
        extra = (-log(prob)+float((np.logaddexp(z, -z)-log(2.)).sum()))/tilt
        extra += 1.e-10*(limits.total+len(vol)/tilt)
    cut = min(limits.threshold, extra)
    if cut+1.e-10*limits.total < limits.necessary:
        raise ArithmeticError("Sufficient bound contradicts necessary threshold")
    return cut, limits, extra


def decision(r, d, gap_seen, seen, t, cuts, bound, fixed=False):
    """A target forecast may only depend on labels via the observed residuals."""
    fit = d[seen]
    step = 1. if fixed else transfer(fit, gap_seen, bound)
    rate = float(slope(fit, gap_seen, step).sum())
    if step and not fixed and rate <= bound:
        raise AssertionError("Approval with insufficient observed gain rate")
    q = act(r[~seen], d[~seen], step, t, cuts)
    for c in cuts:
        np.testing.assert_array_equal(q >= c, r[~seen] >= c)
    return q, step, rate


def panel(r, v, y, group, bits, t, prob, kind, fold, seconds):
    _, first, g = np.unique(group, return_inverse=True, return_index=True)
    if not np.array_equal(bits[first][g], bits):
        raise ValueError("A group received conflicting coins")
    raw, alternatives = plans(r, v, g, t, prob, kind)
    for name, x in alternatives.items():
        fixed = name.startswith("fixed_")
        cuts = () if name == "unlocked" else locks(t)
        cap = raw if cuts else direction(r, v, t, CAP)
        d = x.distance
        if (d < 0.).any() or (d > cap+1.e-12).any() or not np.isfinite(d).all():
            raise AssertionError("Assignment outside the box")
        b, info, extra = cutoff(d, g, x.tilt, prob)
        u = np.empty_like(r)
        rows = []
        for arm in (0, 1):
            seen = bits == arm
            gap = y[seen]-r[seen]
            q, step, rate = decision(r, d, gap, seen, t, cuts, b, fixed)
            target = ~seen
            u[target] = q
            # Use withheld labels only after this direction's forecasts are fixed.
            saved = abs(y[target]-r[target])-abs(y[target]-q)
            high = y[target] >= t
            np.testing.assert_allclose(saved[high], step*d[target][high], atol=2.e-13, rtol=0.)
            count = len(np.unique(g[seen & (y >= t) & (d > 0.)]))
            row = dict(method=name, seconds=seconds, fold=fold, observed_arm=arm,
                       prob=prob, observed_count=int(seen.sum()), target_count=int(target.sum()),
                       groups=len(first), moving_groups=info.active, effective=info.effective,
                       available=cap.sum(), allocated=info.total, nominal_margin=x.margin,
                       tilt=x.tilt, tilt_bound=extra if x.tilt else np.nan,
                       necessary=info.necessary, bound=b if not fixed else np.nan,
                       observed_volume=d[seen].sum(), target_volume=d[target].sum(),
                       observed_initial=slope(d[seen], gap, 0.).sum(), observed_rate=rate,
                       step=step, evaluated=bool((q > r[target]).any()),
                       target_gain=saved.sum(), unsafe=saved.sum() < 0.,
                       target_high=int(high.sum()), high_gain=saved[high].sum(),
                       strict=saved[high].sum() > 0., observed_movables=count,
                       count_pass=(step > 0. and count >= high_count(prob)))
            rows.append(row)
        yield name, u, rows


def audit(ctx, r, v, bits, seqbits, t, prob):
    y, event, seq, fold = (np.asarray(ctx[k]) for k in ("y", "ev", "seq", "fold"))
    bits, seqbits = np.asarray(bits), np.asarray(seqbits)
    if (not len(y) or y.ndim != 1 or r.shape != (len(y), len(DURATIONS)) or v.shape != r.shape
            or not np.isfinite(y).all() or not np.isfinite(t) or not np.isfinite(fold).all()
            or any(a.shape != y.shape or a.dtype.kind not in "iu"
                   for a in (event, seq, fold, bits, seqbits))
            or not np.isin(bits, (0, 1)).all() or not np.isin(seqbits, (0, 1)).all()):
        raise ValueError("Invalid event panels")
    vals = np.unique(fold)
    _, first, inverse = np.unique(seq, return_index=True, return_inverse=True)
    if not np.array_equal(fold[first][inverse], fold):
        raise ValueError("Sequence present in multiple folds")
    _, first, inverse = np.unique(event, return_index=True, return_inverse=True)
    if not np.array_equal(seq[first][inverse], seq):
        raise ValueError("Event present in multiple sequences")
    actions = {name: np.full(r.shape, np.nan) for name in (*POOLED, *OTHER)}
    reports = []
    whole = np.arange(len(y))
    methods = [("pooled", whole, event, bits, -1, prob),
               ("sequence", whole, seq, seqbits, -1, prob)]
    for k in vals:
        methods.append(("fold", np.flatnonzero(fold == k), event, bits, k, prob/len(vals)))
    for kind, ids, group, coins, k, p in methods:
        for j, sec in enumerate(DURATIONS):
            for name, prediction, rows in panel(r[ids, j].astype(float), v[ids, j].astype(float),
                                                y[ids], group[ids], coins[ids], t, p, kind, k, sec):
                actions[name][ids, j] = prediction
                reports.extend(rows)
    for name, a in actions.items():
        if not np.isfinite(a).all() or (a < r).any() or (a > np.maximum(r, t)).any():
            raise AssertionError("Invalid or missing predictions")
        for j, sec in enumerate(DURATIONS):
            rows = [x for x in reports if x["method"] == name and x["seconds"] == sec]
            gain = abs(y-r[:, j].astype(float))-abs(y-a[:, j])
            if (gain[y >= t] < 0.).any() or sum(x["target_count"] for x in rows) != len(y):
                raise AssertionError("Missed rows or high-label harm")
            np.testing.assert_allclose(gain.sum(), sum(x["target_gain"] for x in rows),
                                       rtol=1.e-11, atol=1.e-9)
    return actions, reports


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--root", type=Path, default=Path(".cache"))
    args.add_argument("--out", type=Path, required=True)
    a = args.parse_args()
    draw(a.root, a.out)
