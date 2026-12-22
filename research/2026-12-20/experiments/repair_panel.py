"""P272. Measure the effect of coherent loss curves on the same calibration and test rows."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import mean_benchmark as mb, mean_evaluation as ev, mean_profile as mp
from experiments import mean_repair as mr, mean_stack as ms, mean_intervals as iv
from experiments.replay import THRESHOLDS, DURATIONS
from experiments.transport_inputs import studies, discrepancy


DEST = Path("results/mean_repair")
MODES = {"inverse": {"P272":.5, "P272_low":0., "P272_high":1.},
         **{v:{"P272_"+v:.5} for v in ("forward", "direct", "survival")}}
MAIN = "P272"
ONLY = "P272_only"
FIXED = {key.replace("P269", MAIN):j for key, j in ev.fixed("inverse").items()}
METHODS = (*[v for group in MODES.values() for v in group], ONLY, *FIXED)
REFS = (*ev.REFS, "P269", "ordinary")


def forecasts(curves):
    """Reuse each repair for its low, midpoint and high decision rules."""
    for variant, modes in MODES.items():
        source = curves[variant]
        interval = mr.from_curve(source)
        for name, blend in modes.items():
            curve = interval.decision(source.anchor, blend)
            yield name, curve, curve.menu(), interval


def select(c, curves, y, t, w):
    rows, plans = [], {}
    for name, _, pred, _ in forecasts(curves):
        chosen = [(name, ev.POINTS)]
        if name == MAIN:
            chosen.append((ONLY, ms.REPORTS))
        price = ev.mapping(pred)
        for rule, keys in chosen:
            menu = {**{k:c[k] for k in keys}, **price}
            fit, log = ms.select(menu, y, t, w, {rule:.5})
            plan = fit[rule]
            weight = (1.-plan.beta)*(plan.first in price)+plan.beta*(plan.second in price)
            rows.append(dict(price_share=weight, **log[0]))
            plans[rule] = plan
    return plans, rows


def fit(root, tag):
    target, data = ev.blocks(root, tag)
    rows = []
    for k, j, ix, _, w, c, _, before, _ in data:
        curves = iv.curves(c, before, target.threshold)
        _, logs = select(c, curves, target.y[ix], target.threshold, w)
        rows.extend(dict(catalogue=tag, seconds=DURATIONS[j], fold=k, **v) for v in logs)
    if len(rows) != 105:
        raise ArithmeticError("Incomplete coherent choices")
    DEST.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(DEST/f"{tag}_decisions.csv", index=False, float_format="%.17g")


def issued(held, plans, curves, previous):
    opts = {v:held[v] for v in ev.POINTS}
    origin = {**opts, **ev.mapping(curves["inverse"].menu())}
    out = {"P269":previous.issue(origin), "P268":held["P268"]}
    for name, curve, pred, interval in forecasts(curves):
        new = {**opts, **ev.mapping(pred)}
        out[name] = plans[name].issue(new)
        if name == MAIN:
            out[ONLY] = plans[ONLY].issue(new)
            out.update({v:pred[:, j] for v, j in FIXED.items()})
        yield name, curve, pred, interval, out


def read_plan(root, tag):
    return pd.read_csv(root/f"{tag}_decisions.csv", float_precision="round_trip").set_index(
        ["fold", "seconds", "method"], verify_integrity=True)


def load(table, k, sec, tag):
    plans = {}
    for key in METHODS:
        if key not in FIXED:
            row = table.loc[k, sec, key]
            if row["catalogue"] != tag:
                raise ValueError("Wrong source catalogue")
            plans[key] = ms.Mix(row["first"], row["second"], row["beta"])
    return plans


def predict(root, tag):
    prev, current = read_plan(mp.DEST, tag), read_plan(DEST, tag)
    target, data = ev.blocks(root, tag)
    t, y = target.threshold, target.y
    out = {v:np.full((len(y), len(DURATIONS)), np.nan) for v in (*METHODS, "P269", "P268", "ordinary")}
    _, prior = studies(root, tag, "pilot")
    stats = []
    seen = np.zeros_like(out["P269"], dtype=int)
    for block, original in zip(data, prior, strict=True):
        k, j, ix, te, w, c, h, before, after = block
        if (original[:2] != (k, j) or not np.array_equal(ix, original[2])
                or not np.array_equal(te, original[3]) or not np.array_equal(w, original[4])):
            raise ValueError("Different roles for prior controls")
        out["ordinary"][te, j] = original[-1]["ordinary"]
        np.add.at(seen[:, j], te, 1)
        sec = DURATIONS[j]
        plans = load(current, k, sec, tag)
        cal = iv.curves(c, before, t)
        if plans != select(c, cal, y[ix], t, w)[0]:
            raise ArithmeticError("Coherent menu replay failed")
        old = ev.replay(prev, tag, k, sec, "inverse")
        check, _ = ev.select(c, cal["inverse"].menu(), "inverse", y[ix], t, w)
        if old != check:
            raise ArithmeticError("P269 calibration changed")
        for start in range(0, len(te), 16384):
            sl = slice(start, start+16384)
            idx = te[sl]
            base = {key:v[sl] for key, v in h.items()}
            curves = iv.curves(base, {key:v[sl] for key, v in after.items()}, t)
            for name, curve, pred, repair, batch in issued(base, plans, curves, old["P269"]):
                low = min(float(v.min()) for v in curve.losses())
                if low < -1.e-9:
                    raise ArithmeticError("Impossible forecast loss after adjustment")
                row = ev.diagnostics(curve, pred, y[idx], np.ones(len(idx)), t)
                stats.append(dict(catalogue=tag, seconds=sec, fold=k, variant=name,
                                  radius=repair.radius.mean(),
                                  adjusted=np.mean(repair.radius > 1.e-9), **row))
            for key in (*METHODS, "P268", "P269"):
                out[key][idx, j] = batch[key]
        print(tag, k, sec, "coherent", flush=True)
    if np.any(seen != 1):
        raise ArithmeticError("Missing test forecasts")
    return out, ev.pool(pd.DataFrame(stats))


def score(root, tag):
    out, diagnostics = predict(root, tag)
    df = mb.evaluate(root, tag, out, METHODS, REFS)
    # Verify the reproduced P269 and P268 reference losses before reporting.
    for method, folder in (("P269", mp.DEST), ("P268", mb.DEST)):
        original = pd.read_csv(folder/f"{tag}_paired.csv", float_precision="round_trip")
        a = original[(original.method == method) & (original.reference == "mix")]
        b = df[(df.method == MAIN) & (df.reference == method)]
        if len(a) != 3 or len(b) != 3:
            raise ValueError("Missing reference checks")
        discrepancy(a.sort_values("seconds")[["mae", "high_mae"]],
                    b.sort_values("seconds")[["base", "high_base"]])
    for key, table in (("test", diagnostics), ("paired", df)):
        table.to_csv(DEST/f"{tag}_{key}.csv", index=False, float_format="%.17g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=tuple(THRESHOLDS))
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for name in args.tags:
            fit(args.root, name)
            score(args.root, name)
