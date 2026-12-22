"""P236. Audit directional reversals without using any test outcomes to score them."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from experiments.fresh_score import BUDGETS, check, masses, prepare
from experiments.ordered_regret import scan, segment, RULES
from experiments.regret_checks import breakpoints, table
from experiments.regret_replay import K
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.screen import HEADS


CUTS = np.arange(1., 7.01, .5)
INDICES = np.rint(10*CUTS+5).astype(int)
SOURCES = ("heads", "line")


def ordered(loss, k):
    return np.sort(loss)[-k:].sum()


def direct(p, cut, price, alpha, k, issued):
    y = np.arange(p.shape[-1], dtype=float)
    w = np.where(y >= cut, price, 1.)
    r = 2.*table(y, p, w, .5, alpha, np.ones(len(p)))
    left, right = breakpoints(y, r, lambda a: ordered(a, k))
    def objective(point):
        return ordered([np.interp(point, y, line) for line in r], k)
    excess = objective(issued)-objective(left)
    distance = max(left-issued, issued-right, 0.)
    return excess, distance


def records(probability, scale, tag, fold, seconds):
    if probability.shape[1:] != (5, 101):
        raise ValueError("Need the P67 magnitude bins and five heads")
    for source in SOURCES:
        p = probability if source == "heads" else segment(probability[:, 0], probability[:, -1])
        x = scan(p, INDICES, K)
        decrease = -.1*np.diff(x, axis=2)
        for j, t in enumerate(CUTS):
            for a in (0, 1):
                for r, name in enumerate(RULES):
                    k = (5, 1, 2)[r]
                    d = decrease[:, j, :, a, r]
                    big = d > .01
                    small = d > 1.e-7
                    row, z = np.unravel_index(np.argmax(d), d.shape)
                    v = x[row, j, z:z+2, a, r]
                    # Independently solve both queries for the largest observed
                    # decrease in each cell, including those below tolerance.
                    checks = np.array([direct(p[row], INDICES[j], K[z+h], a, k, v[h])
                                       for h in (0, 1)])
                    if checks[:, 0].max() > 1.e-7:
                        raise ArithmeticError("Failed direct order-statistic comparison")
                    yield dict(scale=scale, catalogue=tag, fold=fold, seconds=seconds,
                               source=source, cutoff=t, primary=t == THRESHOLDS[tag],
                               normalized=a, method=name, signals=len(d), pairs=d.size,
                               count=int(small.sum()), affected=int(small.any(axis=1).sum()),
                               material=int(big.sum()), affected_material=int(big.any(axis=1).sum()),
                               drop_sum=np.maximum(0., d).sum(),
                               maximum=max(0., d.max()), first=K[z], second=K[z+1],
                               before=v[0]*.1-.5, after=v[1]*.1-.5,
                               direct_excess=checks[:, 0].max(), direct_distance=.1*checks[:, 1].max())


def selected(tag, scale, fold, seconds, n):
    seed = [236, sorted(THRESHOLDS).index(tag), ("pilot", "full").index(scale), fold, seconds]
    return np.sort(np.random.default_rng(seed).choice(n, size=min(n, 2048), replace=False))


def run(root, fits, dest, tag, scale):
    if HEADS != ("mix", "mixgr", "eqgr", "mixdgr", "eqdgr"):
        raise ValueError("Changed endpoint heads")
    roles = prepare(root, tag, scale)[0]
    folder = fits/scale/tag
    uid = check(folder, tag, scale, roles, root/tag)
    start = monotonic()
    rows = []
    for role in roles:
        f = role.testfold
        bank, _ = masses(folder/f"fold{f}", uid, BUDGETS[scale], role, False)
        for j, seconds in enumerate(DURATIONS):
            pos = selected(tag, scale, f, seconds, len(role.test))+len(role.panel)
            p = np.stack([bank[h][pos, j] for h in HEADS], axis=1).astype(float)
            rows.extend(records(p, scale, tag, f, seconds))
            print(tag, scale, f, seconds, round(monotonic()-start, 2), flush=True)
    ledger = pd.DataFrame(rows)
    out = dest/scale
    out.mkdir(exist_ok=True, parents=True)
    ledger.to_csv(out/f"{tag}.csv", index=False, float_format="%.17g")
    print(ledger.query("primary").groupby(["source", "method", "normalized"]).agg(
        dict(signals="sum", pairs="sum", count="sum", material="sum", maximum="max")),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=tuple(THRESHOLDS))
    parser.add_argument("--scale", choices=("pilot", "full"), required=True)
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--fits", type=Path, default=Path(".cache/fresh"))
    parser.add_argument("--dest", type=Path, default=Path("results/ordered_regret"))
    args = parser.parse_args()
    for tag in args.tags:
        run(args.root, args.fits, args.dest, tag, args.scale)
