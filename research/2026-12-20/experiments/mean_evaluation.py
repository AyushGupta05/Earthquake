"""P269. Fit price choices on calibration blocks, store exact decisions, verify and score."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import mean_intervals as iv, mean_stack as ms, mean_benchmark as mb
from experiments.mean_profile import DEST, read
from experiments.replay import DURATIONS, THRESHOLDS


SELECT = {"inverse":"P269", "forward":"P269_forward", "direct":"P269_direct",
          "survival":"P269_survival"}
PRICES = tuple("price_"+str(j) for j in range(len(iv.RATIO)))
FIXED = (0, 4, 8, 12)
POINTS = (*ms.REPORTS, *ms.CONTROL)
REFS = (*mb.REFERENCES, "P268")


def choices(mode):
    main = SELECT[mode]
    shares = ({k.replace("P268", "P269"):v for k, v in ms.SHARES.items()}
              if mode == "inverse" else {main:.5})
    return [(POINTS, shares), (ms.REPORTS, {main+"_only":.5})]


def fixed(mode):
    return {SELECT[mode]+"_fixed"+str(int(iv.RATIO[j])):j for j in FIXED}


def methods(mode):
    return (*[k for _, d in choices(mode) for k in d], *fixed(mode))


def mapping(values):
    if values.ndim != 2 or values.shape[1] != len(PRICES) or not np.isfinite(values).all():
        raise ValueError("Bad price reports")
    return {key:values[:, j] for j, key in enumerate(PRICES)}


def select(cal, pred, mode, y, t, w):
    menu = mapping(pred)
    rows, plans = [], {}
    for keys, settings in choices(mode):
        fits, logs = ms.select({**{k:cal[k] for k in keys}, **menu}, y, t, w, settings)
        for entry in logs:
            plan = fits[entry["method"]]
            share = ((1.-plan.beta)*(plan.first in menu)+plan.beta*(plan.second in menu))
            rows.append(dict(variant=mode, price_share=share, **entry))
        plans.update(fits)
    return plans, rows


def issue(held, pred, mode, plans):
    options = {**{k:held[k] for k in POINTS}, **mapping(pred)}
    out = {name:plan.issue(options) for name, plan in plans.items()}
    out.update({key:pred[:, j] for key, j in fixed(mode).items()})
    if tuple(out) != methods(mode):
        raise ValueError("Incomplete issued menu")
    return out


def diagnostics(curve, points, y, w, t):
    """Prediction diagnostics evaluated after issuing the price reports."""
    if (len(y) != len(curve.x) or w.shape != y.shape or not np.isfinite([y, w]).all()
            or not np.all(w > 0.)):
        raise ValueError("Invalid labels for diagnostics")
    def average(v):
        return float(np.average(v, weights=w))
    ordinary, rare = curve.losses()
    z = y-curve.anchor
    observed = np.maximum(z[:, None]-curve.x, 0.)
    high = y >= t
    values = dict(n=len(z), high=int(high.sum()), prevalence=average(high),
                  uncovered=int(np.sum(abs(z) > iv.OFFSETS[-1])),
                  probability=average(curve.high), brier=average((curve.high-high)**2),
                  call_mse=average(np.mean((curve.calls-observed)**2, axis=1)),
                  risk_mse=average(np.mean((ordinary-abs(curve.x-z[:, None]))**2, axis=1)),
                  negative_high=average(np.any(rare < -1.e-9, axis=1)))
    for j in FIXED:
        ratio = int(iv.RATIO[j])
        pred = (ordinary+(ratio-1.)*rare).min(axis=1)
        real = np.where(high, ratio, 1.)*abs(points[:, j]-y)
        values.update({f"pred_{ratio}":average(pred), f"real_{ratio}":average(real)})
    return values


def blocks(root, tag):
    target, stream = mb.panels(root, tag)
    df = pd.read_csv(DEST/f"{tag}_forecasts.csv")
    pins = df.set_index(["fold", "seconds"], verify_integrity=True)
    def iterate():
        for k, j, ix, te, w, _, train, held, c, h in stream:
            before, after = read(root, tag, k, j, ix, te, w, train, held, pins)
            yield k, j, ix, te, w, c, h, before, after
    return target, iterate()


def plan_all(root, tag):
    target, data = blocks(root, tag)
    t = target.threshold
    logs, stats = [], []
    for k, j, ix, _, w, c, _, before, _ in data:
        cal = iv.curves(c, before, t)
        meta = dict(catalogue=tag, fold=k, seconds=DURATIONS[j])
        for mode in iv.MODES:
            preds = cal[mode].menu()
            _, rows = select(c, preds, mode, target.y[ix], t, w)
            logs.extend(dict(**meta, **r) for r in rows)
            stats.append(dict(**meta, variant=mode, **diagnostics(cal[mode], preds,
                                                                   target.y[ix], w, t)))
    if len(logs) != 15*sum(len(d) for m in iv.MODES for _, d in choices(m)):
        raise ArithmeticError("Missing price choices")
    for key, values in (("decisions", logs), ("calibration", stats)):
        pd.DataFrame(values).to_csv(DEST/f"{tag}_{key}.csv", index=False, float_format="%.17g")
    print(tag, len(logs), "decisions", flush=True)


def replay(table, tag, k, sec, mode):
    plans = {}
    for _, settings in choices(mode):
        for name in settings:
            row = table.loc[k, sec, name]
            if row["catalogue"] != tag or row["variant"] != mode:
                raise ValueError("Inconsistent forecast source")
            plans[name] = ms.Mix(row["first"], row["second"], row["beta"])
    return plans


def forecast(root, tag):
    target, data = blocks(root, tag)
    t = target.threshold
    names = [v for m in iv.MODES for v in methods(m)]
    results = {v:np.full((len(target.y), 3), np.nan) for v in (*names, "P268")}
    seen = np.zeros_like(results["P268"], dtype=int)
    table = pd.read_csv(DEST/f"{tag}_decisions.csv", float_precision="round_trip")
    table = table.set_index(["fold", "seconds", "method"], verify_integrity=True)
    stats = []
    for k, j, ix, te, w, c, h, before, after in data:
        np.add.at(seen[:, j], te, 1)
        results["P268"][te, j] = h["P268"]
        sec = DURATIONS[j]
        cal = iv.curves(c, before, t)
        plans = {}
        for mode in iv.MODES:
            plans[mode] = replay(table, tag, k, sec, mode)
            refit, _ = select(c, cal[mode].menu(), mode, target.y[ix], t, w)
            if plans[mode] != refit:
                raise ArithmeticError("Decision table failed to reproduce the calibration fit")
        for start in range(0, len(te), 16384):
            sl = slice(start, start+16384)
            batch = {key:val[sl] for key, val in h.items()}
            curves = iv.curves(batch, {key:val[sl] for key, val in after.items()}, t)
            for mode in iv.MODES:
                pred = curves[mode].menu()
                actions = issue(batch, pred, mode, plans[mode])
                for name, values in actions.items():
                    results[name][te[sl], j] = values
                obs = target.y[te[sl]]
                row = diagnostics(curves[mode], pred, obs, np.ones(len(obs)), t)
                stats.append(dict(catalogue=tag, seconds=sec, fold=k, variant=mode, **row))
        print(tag, k, sec, "issued", flush=True)
    if np.any(seen != 1) or any(not np.isfinite(v).all() for v in results.values()):
        raise ArithmeticError("Missing test forecast")
    return results, pd.DataFrame(stats), names


def pool(data):
    output = []
    for (tag, sec, fold, mode), part in data.groupby(["catalogue", "seconds", "fold", "variant"]):
        row = dict(catalogue=tag, seconds=sec, fold=fold, variant=mode)
        for key in part.columns:
            if key not in row:
                row[key] = (int(part[key].sum()) if key in ("n", "high", "uncovered")
                            else np.average(part[key], weights=part["n"]))
        output.append(row)
    return pd.DataFrame(output)


def score(root, tag):
    start = monotonic()
    results, stats, names = forecast(root, tag)
    df = mb.evaluate(root, tag, results, names, REFS)
    for key, table in (("paired", df), ("test", pool(stats))):
        table.to_csv(DEST/f"{tag}_{key}.csv", index=False, float_format="%.17g")
    print(tag, round(monotonic()-start, 2), "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=tuple(THRESHOLDS))
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--mode", choices=("plan", "score", "all"), default="all")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for name in args.tags:
            if args.mode != "score":
                plan_all(args.root, name)
            if args.mode != "plan":
                score(args.root, name)
