"""Fit one dual price per training fold and deadline, then freeze it at inference."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.dominance import Dominance
from experiments.metrics import metadata, table_for
from experiments.projection import UniformBins
from experiments.replay import THRESHOLDS, DURATIONS, median
from experiments.screen import read


def guarded_cap(ref, limit=3.95):
    """Keep current alerts. Raise sub-alert forecasts at most halfway to the boundary."""
    return np.where(ref < limit, (ref+limit)*.5, np.inf)


def choose(rule, multiplier):
    return np.minimum(rule.action(multiplier), guarded_cap(rule.r))


def price(rule, weight, spend, max_price=256., iterations=23):
    """Largest price whose *model-based* mean cost is affordable on a training panel."""
    if not 0 <= spend <= 1 or not np.isfinite(max_price) or max_price <= 0:
        raise ValueError("Invalid spending parameters")
    w = np.asarray(weight, float)
    if w.shape != rule.r.shape or not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError("Bad panel weights")
    w = w/w.sum()
    def cost(k):
        c, _ = rule.costs(choose(rule, k))
        return np.sum(w*c)
    minimum = cost(0)
    if minimum > 1e-10:
        raise ValueError("Reference is feasible")
    if minimum > -1.e-12 or spend == 0:
        return 0., minimum, minimum
    limit = minimum*(1-spend)
    hi = 1.
    while hi < max_price and cost(hi) <= limit:
        hi *= 2
    hi = min(hi, max_price)
    if cost(hi) <= limit:
        return hi, minimum, cost(hi)
    lo = 0.
    for _ in range(iterations):
        mid = .5*(lo+hi)
        if cost(mid) <= limit:
            lo = mid
        else:
            hi = mid
    return lo, minimum, cost(lo)


def fit(folder, threshold, folds, rho, fractions):
    prices = np.empty((len(fractions), 5, 3))
    report = []
    for f in range(5):
        with np.load(folder / "pricing" / f"panel{f}.npz") as panel:
            p, r, w, ix = (panel[k] for k in ("p", "r", "weight", "ix"))
        if (folds[ix] == f).any() or not np.isclose(w.sum(), np.sum(folds != f)):
            raise ValueError("Training panel must exclude the outer fold")
        for j, sec in enumerate(DURATIONS):
            rule = Dominance(UniformBins(p[:, j]), r[:, j], threshold, rho)
            for i, share in enumerate(fractions):
                k, m, c = price(rule, w, share)
                prices[i, f, j] = k
                report.append(dict(fold=f, seconds=sec, rho=rho, fraction=share, price=k,
                                   training_min_cost=m, training_cost=c, n_panel=len(w)))
        print("priced fold", f, prices[:, f, :].round(3).tolist(), flush=True)
    return prices, pd.DataFrame(report)


def predict(p, t, rho, ks):
    cdf = UniformBins(np.mean([v.reshape(-1, 101) for v in p.values()], axis=0, dtype=float))
    ref = median(p["mix"]).ravel().astype(float)
    rule = Dominance(cdf, ref, t, rho)
    actions = [choose(rule, k.ravel()) for k in ks]
    bounds = [rule.costs(a)[0] for a in actions]
    return np.stack(actions).reshape(len(ks), -1, 3), np.stack(bounds).reshape(len(ks), -1, 3)


def development(folder, cat, dest, rho, fractions):
    if cat not in ("geofon", "chile"):
        raise ValueError("Development data only")
    y, fold, ev, group = metadata(folder, cat)
    t = THRESHOLDS[cat]
    prices, details = fit(folder, t, fold, rho, fractions)
    details.to_csv(dest / f"duals_dev_{cat}.csv", index=False)
    p = read(folder)
    actions = np.empty((len(prices), len(y), 3))
    costs = np.empty_like(actions)
    for a in range(0, len(y), 8192):
        sl = slice(a, a+8192)
        actions[:, sl], costs[:, sl] = predict({h: v[sl] for h, v in p.items()}, t, rho, prices[:, fold[sl]])
    outputs = {"mix": median(p["mix"]).astype(float)}
    for i, share in enumerate(fractions):
        outputs[f"spend{share}"] = actions[i]
    scores = table_for(cat, outputs, y, ev, group)
    for i, share in enumerate(fractions):
        scores.loc[scores.method == f"spend{share}", "model_cost"] = costs[i].mean(0)
    print(scores[["method", "seconds", "d_MAE", "d_tail", "model_cost", "CVaR95", "tail_harmed"]].round(6).to_string(index=False))
    scores.to_csv(dest / f"pricing_dev_{cat}.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("catalogues", choices=["geofon", "chile"], nargs="+")
    ap.add_argument("--root", type=Path, default=Path(".cache"))
    ap.add_argument("--dest", type=Path, default=Path("results"))
    args = ap.parse_args()
    for cat in args.catalogues:
        development(args.root/cat, cat, args.dest, 1/.88, [0., .10, .25, .50, .75])
