"""P256. Measure sensitivity to a shared magnitude per recording, never per model."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.interval_tail import paired, solve
from experiments.label_panels import read_panel, TAGS, SCALES


LO, HI = .01, .05


def weighted_tail(x, w, p):
    """Recompute a fractional tail directly on the uncompressed rows."""
    if np.ptp(w) == 0.:
        k = int(np.ceil(len(x)*p))
        highest = np.partition(x, -k)[-k:]
        return (highest.sum()-(k-len(x)*p)*highest.min())/(len(x)*p)
    idx = np.argsort(-x, kind="stable")
    cum = np.cumsum(w[idx])
    mass = p*cum[-1]
    i = int(np.searchsorted(cum, mass))
    cap = x[idx[i]]
    return cap+np.sum((x[idx[:i]]-cap)*w[idx[:i]])/mass


def mixtures(group):
    _, ids, n = np.unique(group, return_inverse=True, return_counts=True)
    recording = np.ones(len(group))/len(group)
    sequence = (1./n[ids])/len(n)
    yield "record", recording[None, :]
    yield "both", np.vstack([recording, sequence])


def check(a, b, y, radius, w):
    l, u = y-radius, y+radius
    started = perf_counter()
    z = solve(a, b, l, u, w, LO, HI)
    elapsed = perf_counter()-started
    p = z.peak.fraction
    pi = z.peak.weights(len(w))
    q = np.einsum("i,ij->j", pi, w)
    worst = z.labels
    first = weighted_tail(abs(a-worst), q, p)
    second = weighted_tail(abs(b-worst), q, p)
    independent = paired(np.maximum(abs(a-l), abs(a-u)), abs(b-np.clip(b, l, u)), w, LO, HI)
    error = max(abs(first-second-z.value), abs(z.value-z.peak.value))
    if error > 1.e-8 or independent.value < z.value-1.e-8:
        raise ArithmeticError("Inconsistent value or label witness")
    if radius == 0. and abs(z.value-independent.value) > 1.e-8:
        raise ArithmeticError("Incorrect collapsed interval")
    return dict(delta=z.value, independent=independent.value, fraction=p,
                sequence_weight=float(pi[1]) if len(w) == 2 else 0.,
                reference_strike=z.strike, candidate=first, baseline=second,
                retained=z.rows, knots=z.knots, replay_error=error, elapsed=elapsed)


def rows(panel):
    k = panel.precision
    half = .5/k if k else 0.
    populations = list(mixtures(panel.group))
    for key, a, b in panel.rows(("mix", "pool")):
        prior = {}
        last_radius = 0.
        for radius in sorted({0., .005, .05, half}):
            smaller = -np.inf
            for setting, weights in populations:
                out = check(a, b, panel.y, radius, weights)
                score = out["delta"]
                if score < max(smaller, prior.get(setting, -np.inf))-1.e-8:
                    raise ArithmeticError("An enlarged uncertainty set cannot lower the supremum")
                if radius == 0.:
                    prior[setting] = score
                gain = score-prior[setting]
                if gain > 2.*(radius-last_radius)+1.e-8:
                    raise ArithmeticError("Failed Lipschitz bound")
                prior[setting] = smaller = score
                yield dict(**key, weights=setting, radius=radius, half_grid=radius == half,
                           precision=k, **out)
            last_radius = radius


def run(tag, scale, root, dest):
    panel = read_panel(tag, scale, root)
    out = dest/scale
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for row in rows(panel):
        results.append(row)
        if row["weights"] == "both" and row["radius"] == .05:
            print(tag, scale, row["reference"], row["seconds"], row["delta"], flush=True)
    df = pd.DataFrame(results)
    if (df.duplicated(subset=["reference", "seconds", "weights", "radius"]).any()
            or df.half_grid.sum() != 12 or df.replay_error.max() > 1.e-8):
        raise ArithmeticError("Incomplete radius sweep")
    df.to_csv(out/(tag+".csv"), index=False, float_format="%.17g")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scale", choices=SCALES, required=True)
    p.add_argument("tags", nargs="+", choices=TAGS)
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--dest", type=Path, default=Path("results/interval_tail"))
    args = p.parse_args()
    for name in args.tags:
        run(name, args.scale, args.root, args.dest)
