"""Fit P3 on training panels and assess actual CVaR at all levels from 95% to 99%."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.confirm import RHO
from experiments.dominance import Dominance
from experiments.guarded import apply, solve
from experiments.metrics import metadata, table_for
from experiments.projection import UniformBins
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.screen import read


def cvar_band(loss, initial, alpha=.95, beta=.99):
    """Exact continuous empirical CVaR maximum difference via tail-integral knots."""
    if not (len(loss) and len(loss)==len(initial) and 0 < alpha <= beta < 1):
        raise ValueError("Invalid loss arrays or confidence levels")
    n = len(loss)
    b, e = (1-beta)*n, (1-alpha)*n
    nmax = int(np.ceil(e))
    u = np.unique(np.r_[b, np.arange(np.ceil(b), np.floor(e)+1), e])
    x = np.arange(nmax+1)
    def largest(z):
        return np.sort(np.partition(z, -nmax)[-nmax:])[::-1]
    signed = largest(loss)-largest(initial)
    values = np.interp(u, x, np.r_[0., np.cumsum(signed)])/u
    j = int(np.argmax(values))
    return dict(d_CVaR95_exact=values[-1], d_CVaR99_exact=values[0],
                worst_d_CVaR=values[j], alpha_at_worst=1-u[j]/n)


def train(folder, cat, dest, fold):
    k = pd.read_csv(dest/f"prices_{cat}.csv").pivot(index="fold", columns="seconds", values="price")
    solutions, rows = {}, []
    for f in range(5):
        with np.load(folder/"pricing"/f"panel{f}.npz") as z:
            p, r, w, ix = [z[j] for j in ("p", "r", "weight", "ix")]
        if (fold[ix] == f).any():
            raise ValueError("Outer fold leaked into price training")
        for j, sec in enumerate(DURATIONS):
            rule = Dominance(UniformBins(p[:, j]), r[:, j], THRESHOLDS[cat], RHO)
            sol = solve(rule, w, k.loc[f, sec])
            solutions[f, j] = sol
            if max(sol.cost, sol.worst) > 1.e-12 or not np.isfinite(sol.gap):
                raise ValueError("Unverified numerical solution")
            print(cat, f, sec, "cuts", len(sol.knots), "scale", sol.scale, "gap", sol.gap, flush=True)
            rows.append(dict(catalogue=cat, fold=f, seconds=sec, **sol.to_dict()))
    (dest/f"guard_prices_{cat}.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")
    return solutions


def run(folder, cat, dest):
    y, fold, event, group = metadata(folder, cat)
    sols = train(folder, cat, dest, fold)
    with np.load(folder/"actions2.npz") as z:
        r, a = z["mix"], z["P2"]
    with np.load(folder/"actions.npz") as z:
        pool, p1 = z["pool"], z["P1"]
    p = read(folder)
    new = a.copy()
    for (f, j), sol in sols.items():
        if sol.scale==1 and not any(sol.multipliers):
            continue
        ii = np.flatnonzero(fold==f)
        for i in range(0, len(ii), 8192):
            ix = ii[i:i+8192]
            cdf = UniformBins(np.mean([x[ix,j] for x in p.values()], axis=0, dtype=float))
            rule = Dominance(cdf, r[ix,j], THRESHOLDS[cat], RHO)
            new[ix,j] = apply(rule, sol)
    points = dict(mix=r, pool=pool, P1=p1, P2=a, P3=new)
    scored = table_for(cat, points, y, event, group)
    for i, row in scored.iterrows():
        j = DURATIONS.index(row.seconds)
        stats = cvar_band(abs(points[row.method][:, j]-y), abs(r[:, j]-y))
        for key, val in stats.items():
            scored.loc[i, key] = val
    scores = scored[scored.method == "P3"]
    if scores.tail_harmed.any() or scores.alert_flips.any():
        raise ArithmeticError("Protection failure")
    scored.to_csv(dest/f"guard_{cat}.csv", index=False, float_format="%.12g")
    np.save(folder/"P3.npy", new)
    print(scored[["method","seconds","d_MAE","d_tail","d_CVaR95_exact","d_CVaR99_exact",
                  "worst_d_CVaR"]].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("catalogues", choices=THRESHOLDS, nargs="+")
    ap.add_argument("--root", type=Path, default=Path(".cache"))
    ap.add_argument("--dest", type=Path, default=Path("results"))
    args = ap.parse_args()
    for cat in args.catalogues:
        run(args.root/cat, cat, args.dest)
