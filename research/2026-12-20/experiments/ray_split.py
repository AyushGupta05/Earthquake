"""P114. A single recorded sequence split and disjoint step selection."""
import argparse
import base64
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from experiments.metrics import metadata
from experiments.ray_bounds import thresholds
from experiments.ray_policy import act, direction, high_count, sequential, slope, transfer
from experiments.replay import DURATIONS, THRESHOLDS


TAGS = (*THRESHOLDS, "ceed_local")
NAMES = ("P114", "common", "nominal", "empirical", "bet", "half", "full")
CAPS = {"P114": .25, "small": .05, "large": 1., "locked": .25}


def signature(group):
    v = np.asarray(group, dtype="<i8")
    if v.ndim != 1 or not len(v) or (v < 0).any():
        raise ValueError("Missing or negative group identifiers")
    return sha256(v.tobytes()).hexdigest()


def pack(group):
    n = len(np.unique(group))
    return dict(n=n, digest=signature(group), bits=base64.b64encode(os.urandom((n+7)//8)).decode())


def membership(group, entry):
    unique, index = np.unique(group, return_inverse=True)
    n = len(unique)
    data = base64.b64decode(entry["bits"], validate=True)
    if n != entry["n"] or entry["digest"] != signature(group) or len(data) != (n+7)//8:
        raise ValueError("Unrecognized sequence split")
    return np.unpackbits(np.frombuffer(data, dtype="u1"))[index]


def draw(root, path):
    groups = {}
    for tag in TAGS:
        src = tag.split("_")[0]
        _, _, _, seq = metadata(root/src, src, full=src != "ceed")
        groups[tag] = seq
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        entries = {tag: pack(g) for tag, g in groups.items()}
        for tag, seq in groups.items():
            membership(seq, entries[tag])
        json.dump(entries, f, indent=2)
        f.write("\n")


def plan(r, v, t, mode):
    cuts = (3.95, 4., t-.05, t) if mode == "locked" else ()
    return direction(r, v, t, CAPS[mode], cuts), cuts


def select(d, observed_gap, g, seen, prob, mode):
    """Only the observed labels may be supplied. Exposure may use both sides."""
    x = np.bincount(g, weights=d)
    bounds = thresholds(x, prob)
    fit = d[seen]
    value = transfer(fit, observed_gap, bounds.threshold)
    steps = {mode: value}
    marginal = None
    if mode == "P114":
        marginal = thresholds(x, .05)
        steps.update(nominal=transfer(fit, observed_gap, marginal.threshold),
                     empirical=transfer(fit, observed_gap, 0.), half=.5, full=1.,
                     bet=sequential(fit, observed_gap, g[seen], CAPS[mode], .05))
    return steps, bounds, marginal


def count(a, g):
    return int(len(np.unique(g[a])))


def one_side(r, v, labels, group, seen, t, prob):
    """Forecast all withheld rows before looking at any of their labels."""
    _, g = np.unique(group, return_inverse=True)
    y = labels[seen]
    out, records = {}, []
    for mode, cap in CAPS.items():
        info = []
        for j, sec in enumerate(DURATIONS):
            x = r[:, j]
            d, locks = plan(x, v[:, j], t, mode)
            gap = y-x[seen]
            steps, limits, marginal = select(d, gap, g, seen, prob, mode)
            info.append((sec, d, locks, steps, limits, marginal))
        if mode == "P114":
            common = min(z[3]["P114"] for z in info)
            for item in info:
                item[3]["common"] = common
        for j, (sec, d, locks, steps, limits, marginal) in enumerate(info):
            x = r[:, j]
            gap = y-x[seen]
            observed = d[seen]
            high = count((y >= t) & (observed > 0.), g[seen])
            for name, step in steps.items():
                if name not in out:
                    out[name] = np.empty((np.count_nonzero(~seen), len(DURATIONS)))
                out[name][:, j] = act(x[~seen], d[~seen], step, t, locks)
                limit, level = limits, prob
                if name == "nominal":
                    limit, level = marginal, .05
                is_cut = name not in ("half", "full", "empirical", "bet")
                observed_rate = slope(observed, gap, step).sum()
                if is_cut and step and observed_rate <= limit.threshold:
                    raise AssertionError("Accepted without strictly sufficient evidence")
                records.append(dict(method=name, seconds=sec, cap=cap,
                    step=step, accepted=step > 0., seen_rows=int(seen.sum()),
                    target_rows=int((~seen).sum()), seen_sequences=len(np.unique(g[seen])),
                    target_sequences=len(np.unique(g[~seen])), seen_movables=high,
                    enough_high=high >= high_count(prob), high_level=prob,
                    high_certified=(step > 0. and high >= high_count(prob)),
                    bound=limit.threshold if is_cut else np.nan,
                    bound_level=level if is_cut else np.nan,
                    observed_volume=float(observed.sum()), observed_rate=observed_rate,
                    initial_rate=slope(observed, gap, 0.).sum(),
                    seen_gain=step*observed_rate, **vars(limit)))
    return out, records


def run_steps(ctx, r, v, t, bits, prob):
    """Return the out-of-side predictions and the corresponding transfer audits."""
    y, group, fold = (np.asarray(ctx[k]) for k in ("y", "seq", "fold"))
    bits = np.asarray(bits)
    if (r.shape != v.shape or r.shape != (len(y), len(DURATIONS)) or y.ndim != 1
            or any(x.shape != y.shape for x in (bits, group, fold))
            or not np.isfinite(y).all() or not np.isin(bits, [0, 1]).all()
            or not len(y) or not np.isfinite(fold).all()):
        raise ValueError("Invalid two-sided sample")
    _, i, reverse = np.unique(group, return_index=True, return_inverse=True)
    for x in (bits, fold):
        if not np.array_equal(x[i][reverse], x):
            raise ValueError("Sequence appears in more than one fold or side")
    points = {k: np.full(r.shape, np.nan) for k in (*NAMES, "small", "large", "locked")}
    records = []
    for k in np.unique(fold):
        ix = np.flatnonzero(fold == k)
        for arm in (0, 1):
            seen = bits[ix] == arm
            test = ix[~seen]
            pred, audit = one_side(r[ix], v[ix], y[ix], group[ix], seen, t, prob)
            for name, p in pred.items():
                points[name][test] = p
            for row in audit:
                j = DURATIONS.index(row["seconds"])
                name = row["method"]
                mode = name if name in CAPS else "P114"
                d, _ = plan(r[test, j], v[test, j], t, mode)
                saved = abs(r[test, j]-y[test])-abs(pred[name][:, j]-y[test])
                high = y[test] >= t
                np.testing.assert_allclose(saved[high], row["step"]*d[high], rtol=0., atol=2.e-13)
                row.update(fold=k, observed_arm=arm, target_high=high.sum(),
                           target_movables=count(high & (d > 0.), group[test]),
                           target_volume=d.sum(), target_gain=saved.sum(),
                           target_high_gain=saved[high].sum(),
                           evaluated=(len(test) > 0 and row["accepted"] and d.sum() > 0.),
                           unsafe=saved.sum() < 0.,
                           saved_strict=saved[high].sum() > 0.)
                records.append(row)
    for name, q in points.items():
        if not np.isfinite(q).all() or (q < r).any() or (q > np.maximum(r, t)).any():
            raise AssertionError("Invalid held-out forecast")
        if name == "locked":
            for cut in (3.95, 4., t-.05, t):
                np.testing.assert_array_equal(q >= cut, r >= cut)
    return points, records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--split", type=Path, default=Path("results/rays/split.json"))
    args = p.parse_args()
    draw(args.root, args.split)
