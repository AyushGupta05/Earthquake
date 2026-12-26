"""Replay fixed-population label sampling with untouched P3 proposals."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from experiments.active import Grid
from experiments.metrics import metadata
from experiments.replay import THRESHOLDS, DURATIONS


def simulation(y, group, r, a, threshold, delta, seed, trials=128, budgets=(16,64,256,1024)):
    steps = np.linspace(0., 1., 51)
    grid = Grid.from_population(y,r,a,group,threshold,steps)
    rows = []
    if not len(grid.mass):
        return pd.DataFrame()
    for label in ("move", "uniform"):
        weighted = label=="move"
        choices = grid.draw(max(budgets), trials, seed, weighted)
        for n in budgets:
            sample = choices[:,:n]
            k = grid.select(sample, delta, weighted)
            scores = pd.DataFrame(grid.results(sample, k))
            rows.append(dict(design=label, draws=n, trials=trials,
                             study_groups=len(np.unique(group)), active_groups=len(grid.mass),
                             unique_groups=scores.unique_groups.mean(),
                             seen_fraction=scores.seen_records.mean()/len(y),
                             seen_tail_fraction=scores.seen_high.mean()/grid.Nh,
                             average_step=scores.step.mean(), median_step=scores.step.median(),
                             full_step=(k==len(steps)-1).mean(), no_move=(k==0).mean(),
                             full_delta=scores.full_delta.mean(), full_high=scores.full_high.mean(),
                             full_harm=(scores.full_delta>1.e-12).mean(),
                             unseen_delta=scores.unseen_delta.mean(), unseen_high=scores.unseen_high.mean(),
                             unseen_positive=(scores.unseen_delta.dropna()>1.e-12).mean(),
                             unseen_evaluable=scores.unseen_delta.notna().mean(),
                             unseen_high_evaluable=scores.unseen_high.notna().mean()))
    return pd.DataFrame(rows)


def run(folder, cat, dest):
    y, _, _, group = metadata(folder, cat)
    with np.load(folder/"actions2.npz") as z:
        r = z["mix"]
    target = np.load(folder/"P3.npy")
    tables = []
    for j, sec in enumerate(DURATIONS):
        result = simulation(y, group, r[:, j], target[:, j], THRESHOLDS[cat],
                            .05/15, 67103+j)
        tables.append(result.assign(catalogue=cat, seconds=sec))
    out = pd.concat(tables)
    out.to_csv(dest/f"active_{cat}.csv", index=False, float_format="%.10g")
    print(cat, out.loc[out.draws==1024, ["seconds","design","seen_fraction","average_step",
                                          "full_delta","full_high","unseen_delta"]].round(6).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogues", choices=THRESHOLDS, nargs="+")
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--dest", type=Path, default=Path("results"))
    args = p.parse_args()
    for cat in args.catalogues:
        run(args.root/cat, cat, args.dest)
