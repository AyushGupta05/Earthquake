"""Apply protocol-02 using the saved folds and the training panels."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.dominance import Dominance
from experiments.metrics import metadata, table_for
from experiments.pricing import choose, fit, guarded_cap
from experiments.projection import UniformBins
from experiments.replay import DURATIONS, THRESHOLDS, median
from experiments.screen import read

RHO = 1/.88
SPEND = .25


def variants(p, t, prices):
    """Return P2 and matched mechanisms at exactly the same price where applicable."""
    center = UniformBins(np.mean([v.reshape(-1, 101) for v in p.values()], axis=0, dtype=float))
    ref = median(p["mix"]).ravel().astype(float)
    k = prices.ravel()
    rule = Dominance(center, ref, t, RHO)
    ordinary = Dominance(center, ref, t, 1.)
    cap = np.minimum(rule.cap, guarded_cap(ref))
    half = .5*(1+rule.mass*k)
    level = np.where(half <= rule.cut, half, rule.cut+(half-rule.cut)/(1+k))
    u = .5*(1+ordinary.mass*k)
    quant = np.where(u <= ordinary.cut, u, ordinary.cut+(u-ordinary.cut)/(1+k))
    full = choose(rule, k)
    outputs = dict(mix=ref, P2=full, P2_no_alert_guard=rule.action(k),
                   P2_cap_at_T=np.minimum(full, np.maximum(t, ref)),
                   P2_zero_price=choose(rule, 0), P2_no_ambiguity=choose(ordinary, k),
                   weighted_pool=center.quantile(quant),
                   robust_unprojected=rule.quantile(level),
                   pool_median_guarded=np.clip(center.quantile(.5), ref, cap),
                   mix_only=choose(Dominance(UniformBins(p["mix"].reshape(-1, 101)), ref, t, RHO), k))
    if np.any((ref >= 3.95) != (full >= 3.95)) or np.any(full < ref) or np.any(full > rule.cap):
        raise ValueError("Protection condition violated")
    model_cost, high = rule.costs(full)
    if np.any(high > 1.e-7):
        raise ValueError("Tail protection predicted to fail")
    return {k: v.reshape(-1, 3) for k, v in outputs.items()}, model_cost.reshape(-1, 3)


def check_costs(y, ref, action, cost, threshold, cat):
    """Conditional calibration diagnostic, no test-time decisions."""
    changes = action-ref
    rows = []
    for j, sec in enumerate(DURATIONS):
        d = (np.abs(action[:, j]-y) - np.abs(ref[:, j]-y))
        masks = {"all": np.ones(len(y), bool), "changed": changes[:, j] > 1.e-7,
                 "above_reference_alert": ref[:, j] >= 3.95,
                 "move_0_to_0.05": (changes[:, j] > 1.e-7) & (changes[:, j] <= .05),
                 "move_0.05_to_0.2": (changes[:, j] > .05) & (changes[:, j] <= .2),
                 "move_above_0.2": changes[:, j] > .2,
                 "reference_within_one_below_T": (ref[:, j] >= threshold-1) & (ref[:, j] < threshold),
                 "label_within_one_below_T": (y >= threshold-1) & (y < threshold),
                 "label_below_T": y < threshold}
        for key, m in masks.items():
            if not m.any():
                continue
            rows.append(dict(catalogue=cat, seconds=sec, stratum=key, n=m.sum(),
                             actual=d[m].mean(), model=cost[m, j].mean(),
                             gap=(d[m]-cost[m, j]).mean(), mean_move=changes[m, j].mean(),
                             harmed=(d[m] > 1.e-7).sum(), helped=(d[m] < -1.e-7).sum()))
    return pd.DataFrame(rows)


def execute(folder, cat, dest, label=None):
    """No inference on training rows. Prices come only from their own training fold."""
    y, fold, ev, group = metadata(folder, cat)
    tag = label or cat
    t = THRESHOLDS[cat]
    ks, details = fit(folder, t, fold, RHO, [SPEND])
    p = read(folder)
    details.to_csv(dest / f"prices_{tag}.csv", index=False, float_format="%.12g")
    outputs = {}
    bound = np.empty((len(y), 3))
    for start in range(0, len(y), 8192):
        sl = slice(start, start+8192)
        pts, bound[sl] = variants({h: a[sl] for h, a in p.items()}, t, ks[0, fold[sl]])
        for k, a in pts.items():
            if k not in outputs:
                outputs[k] = np.empty((len(y), 3))
            outputs[k][sl] = a
    r = outputs["mix"]
    a = outputs["P2"]
    scores = table_for(cat, outputs, y, ev, group)
    if (scores[scores.method == "P2"].tail_harmed != 0).any():
        raise ValueError("Tail dominance failed")
    if cat in ("chile", "geofon") and not label:
        pilot = pd.read_csv(dest / f"pricing_dev_{cat}.csv")
        prior = pilot[pilot.method == "spend0.25"][["d_MAE", "d_tail"]].to_numpy()
        actual = scores[scores.method == "P2"][["d_MAE", "d_tail"]].to_numpy()
        if not np.allclose(actual, prior, atol=1.e-9, rtol=0):
            raise ValueError("Development decision changed")
    for name, vec in outputs.items():
        mask = scores.method == name
        scores.loc[mask, "new_true_crossings"] = ((vec >= t) & (r < t) & (y[:, None] >= t)).sum(0)
        scores.loc[mask, "new_false_crossings"] = ((vec >= t) & (r < t) & (y[:, None] < t)).sum(0)
        scores.loc[mask, "MAE_near_below"] = np.abs(vec-y[:, None])[(y >= t-1) & (y < t)].mean(0)
    scores.loc[scores.method == "P2", "model_cost"] = bound.mean(0)
    scores.to_csv(dest / f"confirm_{tag}.csv", index=False, float_format="%.12g")
    check_costs(y, r, a, bound, t, cat).to_csv(dest / f"cost_audit_{tag}.csv", index=False,
                                              float_format="%.12g")
    np.savez(folder / "actions2.npz", P2=a, mix=r, model_cost=bound)
    print(cat, scores.loc[scores.method == "P2", ["seconds", "d_MAE", "d_tail", "CVaR95",
                                                   "new_false_crossings", "model_cost"]].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("catalogues", choices=THRESHOLDS, nargs="+")
    ap.add_argument("--root", type=Path, default=Path(".cache"))
    ap.add_argument("--dest", type=Path, default=Path("results"))
    args = ap.parse_args()
    for cat in args.catalogues:
        execute(args.root / cat, cat, args.dest)
