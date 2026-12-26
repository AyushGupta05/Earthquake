"""P237. Cost of restoring order in P236's forecast menus, without outcomes."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from experiments.fresh_score import BUDGETS, check, masses, prepare
from experiments.ordered_regret import scan
from experiments.ordered_regret_audit import CUTS, INDICES, selected
from experiments.regret_repair import factor, solve_envelope, top
from experiments.regret_replay import K
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.screen import HEADS


GROUPS = top(5, 2)
GRID = np.arange(101, dtype=float)
PRICES = np.where(GRID[None, None, :] >= INDICES[:, None, None], K[None, :, None], 1.)


def audit(p, cut, normalized, prior):
    """Build the ten pair sums from integrated histogram slopes."""
    w = p[None, :, :]/p.sum(axis=1)[None, :, None]*PRICES[cut, :, None, :]
    z = w.sum(axis=2, keepdims=True)
    d = 2.*np.cumsum(w, axis=2)[:, :, :-1]-z
    d[abs(d) <= 16.*np.finfo(float).eps*z] = 0.
    if normalized:
        d = d/z
    risk = np.zeros_like(w)
    risk[:, :, 1:] = np.cumsum(np.maximum(0., d), axis=2)
    risk[:, :, :-1] += np.cumsum(np.maximum(0., -d[:, :, ::-1]), axis=2)[:, :, ::-1]
    group = np.einsum("gn,tnm->tgm", GROUPS, risk)
    s = solve_envelope(GRID, group)
    discrepancy = np.max(np.abs(s.price(prior)-1.))
    opt = s.independent
    simple = np.sort(opt)
    running = np.maximum.accumulate(opt)
    ratio, sorted_cost, running_cost = s.ratio, s.price(simple).max(), s.price(running).max()
    if (discrepancy > 1.e-6 or ratio > factor(5, 2)+1.e-8
            or ratio > min(sorted_cost, running_cost)+1.e-8
            or np.any(np.diff(s.ordered) < 0.)):
        raise ArithmeticError(f"Unresolved audit: {ratio, discrepancy, sorted_cost, running_cost}")
    return dict(ratio=ratio, sorted_ratio=sorted_cost, running_ratio=running_cost,
                movement=.1*abs(s.ordered-opt).max(), discrepancy=discrepancy,
                drop=-.1*np.diff(prior).min())


def records(p, tag, fold, seconds):
    answers = scan(p, INDICES, K)[:, :, :, :, 2]
    drops = -.1*np.diff(answers, axis=2).min(axis=2)
    for i, j, norm in zip(*np.nonzero(drops > 1.e-7), strict=True):
        yield dict(catalogue=tag, fold=fold, seconds=seconds, cutoff=CUTS[j],
                   primary=CUTS[j] == THRESHOLDS[tag], normalized=norm,
                   **audit(p[i], j, norm, answers[i, j, :, norm]))


def run(root, fits, panels, dest, tag, scale):
    if HEADS != ("mix", "mixgr", "eqgr", "mixdgr", "eqdgr"):
        raise ValueError("Need the five P236 laws")
    original = pd.read_csv(panels/scale/(tag+".csv"))
    original = original.query("method == 'two' and source == 'heads'")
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
            rows.extend(records(p, tag, f, seconds))
            print(tag, scale, f, seconds, len(rows), round(monotonic()-start, 2), flush=True)
    data = pd.DataFrame(rows)
    keys = ["fold", "seconds", "cutoff", "normalized"]
    expected = original.set_index(keys).affected.sort_index()
    observed = data.groupby(keys).size().sort_index() if rows else expected*0
    if not expected[expected > 0].equals(observed[observed > 0]):
        raise ArithmeticError("Unexpected change in P236 affected counts")
    if not rows:
        raise ValueError("No decreases to repair")
    dest = dest/scale
    dest.mkdir(parents=True, exist_ok=True)
    data.to_csv(dest/(tag+".csv"), index=False, float_format="%.17g")
    print(data.groupby(["primary", "normalized"])[["ratio", "sorted_ratio",
                                                    "running_ratio"]].max(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=tuple(THRESHOLDS))
    parser.add_argument("--scale", choices=("pilot", "full"), required=True)
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--fits", type=Path, default=Path(".cache/fresh"))
    parser.add_argument("--panels", type=Path, default=Path("results/ordered_regret"))
    parser.add_argument("--dest", type=Path, default=Path("results/regret_repair"))
    args = parser.parse_args()
    for tag in args.tags:
        run(args.root, args.fits, args.panels, args.dest, tag, args.scale)
