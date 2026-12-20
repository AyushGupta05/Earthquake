"""Simulate independent unit selection, evaluate only the unselected units."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.active import Grid
from experiments.metrics import metadata
from experiments.replay import THRESHOLDS, DURATIONS
from experiments.unseen import margins, probabilities


def matvec(a, b):
    # Use rowwise sums for small panels and optimized products for big panels.
    # Check finiteness explicitly because Accelerate can set spurious FPE flags.
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        out = a @ b
    if not np.isfinite(out).all():
        raise ArithmeticError("Invalid panel product")
    return out


def audit(grid, prob, delta, trials, seed):
    penalty = margins(grid.mass, prob, delta)
    h = np.zeros((trials, len(grid.steps)))
    u, tail = np.zeros_like(h), np.zeros_like(h)
    n, n_tail, units = np.zeros((3, trials), int)
    rng = np.random.default_rng(seed)
    for start in range(0, len(prob), 10000):
        sl = slice(start, start+10000)
        p = prob[sl]
        audit = rng.random((trials,len(p))) < p
        z = grid.mass[sl]*grid.score[:,sl]
        # Only selected terms contribute to the statistic used for the choice.
        h += matvec(audit*((1-p)/p), z.T)
        rest = (~audit).astype(float)
        u += matvec(rest, z.T)
        tail += matvec(rest, grid.high[:,sl].T)
        n += (audit*grid.n[sl]).sum(1)
        n_tail += (audit*grid.nh[sl]).sum(1)
        units += audit.sum(1)
    passed = h < -penalty.total
    k = np.max(np.where(passed, np.arange(h.shape[1]), 0), axis=1)
    idx = np.arange(trials)
    s = grid.steps[k]
    remain, high = grid.N-n, grid.Nh-n_tail
    def avg(v, denom):
        good = denom>0
        return (v[good]/denom[good]).mean() if good.any() else np.nan
    return dict(trials=trials, expected_units=prob.sum(), units=units.mean(),
                seen_fraction=n.mean()/grid.N, seen_tail_fraction=n_tail.mean()/grid.Nh,
                reserve=penalty.total/grid.N, step=s.mean(), full_step=(s==1.).mean(),
                no_move=(s==0.).mean(), harmful=(s*u[idx,k]>1.e-10).mean(),
                d_MAE=avg(s*u[idx,k], remain), d_tail=avg(tail[idx,k], high),
                unguarded_MAE=avg(u[:,-1], remain), unguarded_tail=avg(tail[:,-1], high),
                unguarded_harm=(u[:,-1]>1.e-10).mean(),
                fraction_with_unseen_tail=(high>0).mean(),
                retained_move=np.sum(grid.mass*(1-prob))/grid.mass.sum())


def run(folder, cat, dest, trials):
    y, _, ev, group = metadata(folder, cat)
    with np.load(folder/"actions2.npz") as z:
        r = z["mix"]
    a = np.load(folder/"P3.npy")
    records = []
    for j, sec in enumerate(DURATIONS):
        for unit, ids in (("sequence",group), ("event",ev)):
            grid = Grid.from_population(y,r[:,j],a[:,j],ids,THRESHOLDS[cat],np.linspace(0.,1.,51))
            if not len(grid.mass):
                continue
            for design in ("move","uniform"):
                for fraction in (.05,.1,.25,.5):
                    prob = probabilities(grid.mass, fraction, design)
                    score = audit(grid,prob,.05/15,trials,30143+j)
                    records.append(dict(catalogue=cat, seconds=sec, unit=unit,
                                        design=design, fraction=fraction, **score))
    out = pd.DataFrame(records)
    out.to_csv(dest/f"unseen_{cat}.csv", index=False, float_format="%.11g")
    print(cat, out[(out.fraction==.25)&(out.design=="move")][
        ["seconds","unit","seen_fraction","step","d_MAE","d_tail","unguarded_MAE"]].round(6).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("catalogues", choices=THRESHOLDS, nargs="+")
    ap.add_argument("--root", type=Path, default=Path(".cache"))
    ap.add_argument("--dest", type=Path, default=Path("results"))
    ap.add_argument("--trials", type=int, default=128)
    args = ap.parse_args()
    for cat in args.catalogues:
        run(args.root/cat, cat, args.dest, args.trials)
