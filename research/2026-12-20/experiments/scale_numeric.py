"""P96. Transfer to the existing 28-task forest benchmark with disjoint calibration."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from threadpoolctl import threadpool_limits

from experiments.ird_fit import selected, signature
from experiments.ird_split import REPEATS, indices, read, split
from experiments.prox_numeric import RANGE, inputs
from experiments.prox_risk import constant, premium
from experiments.proximal import train
from experiments.scale_fit import CONFIG
from experiments.scale_risk import diagnostics
from experiments.scale_rule import fit


BANKS = ("reference", "pool", "homogeneous")
VARIATIONS = tuple(k for k in CONFIG if k != "charge10")
GRID = np.linspace(-1., 10., 23)


def restrict(r, v, t, locked=False):
    edge = np.nextafter(t, -np.inf) if locked else t
    return np.maximum(r, np.minimum(edge, np.minimum(v, r+1.)))


def decisions(a, b, y, group, t, r, v):
    """Learn with (a,b,y) and apply using only the two held-out point forecasts."""
    if not 0. < t < 10.:
        raise ValueError("Training threshold must lie inside the scaled range")
    w = np.ones_like(y)
    u = restrict(r, v, t)
    p, beta, _ = premium(a, b, y, w, group, t)
    prox = train(a, b, y, p, .5, beta).predict(r, v)
    iso = IsotonicRegression(out_of_bounds="clip").fit(.5*(a+b), y)
    share = constant(a, restrict(a, b, t), y, w, .5, 0.)
    out = dict(quarter=r+.25*(u-r), half=.5*(r+u), full=u, fitted=np.clip(r+share*(u-r), r, u),
               projected=np.clip(prox, r, u), isotonic=np.clip(iso.predict(.5*(r+v)), r, u))
    for method in VARIATIONS:
        cfg = CONFIG[method]
        knots = cfg.knots(t)
        target = restrict(a, b, t, cfg.locked)
        rule, _ = fit(a, target, y, w, knots, 1., cfg.sensitivity, cfg.contamination)
        out[method] = rule.predict(r, restrict(r, v, t, cfg.locked))
    if (any(not np.isfinite(x).all() or (x < r).any() or (x > u).any() for x in out.values())
            or not np.array_equal(out["locked"] >= t, r >= t)):
        raise ArithmeticError("Invalid one-sided correction")
    return out


def cvar(err, percent):
    """Worst percent, including a fraction of the boundary observation."""
    units = len(err)*percent
    k, remainder = divmod(units, 100)
    order = np.partition(err, len(err)-k-1)
    return (100.*order[len(err)-k:].sum()+remainder*order[len(err)-k-1])/units


def metrics(r, x, y, t):
    high = y >= t
    err = abs(x-y)/RANGE
    reference = abs(r-y)/RANGE
    change = (abs(x-y)-abs(r-y))/RANGE
    crossings = (x >= t) & (r < t)
    stats, _ = diagnostics(r, x, y, GRID)
    all_delta = float(change.mean())
    tail = float(change[high].mean()) if high.any() else np.nan
    old = reference[high].mean() if high.any() else np.nan
    joint = all_delta <= 0. and tail < 0.
    return dict(n=len(y), high=int(high.sum()), MAE=float(err.mean()),
                tail_MAE=float(err[high].mean()) if high.any() else np.nan,
                d_MAE=all_delta, d_tail=tail, passed=joint, material=joint and tail <= -.001*old,
                harmful=int((change[high] > 0.).sum()), beneficial=int((change[high] < 0.).sum()),
                added_false=int((crossings & ~high).sum()), added_true=int((crossings & high).sum()),
                removed=int(((x < t) & (r >= t)).sum()),
                CVaR95=cvar(err, 5), CVaR99=cvar(err, 1),
                cost=stats["positive"]/RANGE, adverse=stats["worse"],
                double=stats["double"]/RANGE, five=stats["five"]/RANGE)


def fold(root, name, x, y, seed, k, folds, group):
    tr, va, te = indices(folds, k)
    with np.load(root/"forecasts"/name/f"r{seed}_f{k}.npz") as z:
        if z["digest"].item() != signature(x, y, tr, va, te, seed, k):
            raise ValueError("Different rows or forest training")
        low, high = float(z["low"]), float(z["high"])
        if low != y[tr].min() or high != y[tr].max() or low >= high:
            raise ValueError("Different normalization")
        bank = {key: z[key] for key in BANKS}
    for sign, side in ((1, "high"), (-1, "low")):
        labels = sign*y
        origin = low if sign == 1 else -high
        quantile = np.quantile(labels[tr], .95)
        cut = (quantile-origin)/(high-low)*RANGE+5./101.
        yn = (labels-origin)/(high-low)*RANGE+5./101.
        if not np.array_equal(yn >= cut, labels >= quantile):
            raise ArithmeticError("Numerical drift at the cutoff")
        pred = inputs(bank, sign, cut)
        for name_ref in BANKS:
            r, u = pred[name_ref], pred["tilt"]
            outputs = decisions(r[va], u[va], yn[va], group[va], cut, r[te], u[te])
            outputs.update({key: val[te] for key, val in pred.items()})
            z = pd.DataFrame(dict(ix=te, seed=seed, y=yn[te], t=cut, **outputs))
            yield name_ref, side, z, tuple(outputs)


def summarize(frame, key, name):
    return metrics(*(frame[field].to_numpy() for field in (key, name, "y", "t")))


def run(root, dest):
    rows, parts = [], []
    for task in selected(root):
        name = task.dataset
        table = read(root, name)
        x, y = table.iloc[:, 1:].to_numpy("f4"), table.iloc[:, 0].to_numpy(float)
        data = {}
        for seed in REPEATS:
            fold_id, groups = split(x, seed)
            for k in range(5):
                for key, side, z, names in fold(root, name, x, y, seed, k, fold_id, groups):
                    data.setdefault((key, side), []).append(z)
                    for method in names:
                        parts.append(dict(dataset=name, family=task.family, incumbent=key,
                            direction=side, method=method, seed=seed, fold=k,
                            **summarize(z, key, method)))
        for (key, side), snapshots in data.items():
            z = pd.concat(snapshots, ignore_index=True)
            groups = [z[z.seed == seed] for seed in REPEATS]
            for repeat in groups:
                np.testing.assert_array_equal(np.sort(repeat.ix), np.arange(len(y)))
            for method in names:
                line = summarize(z, key, method)
                repeated = [summarize(d, key, method) for d in groups]
                rows.append(dict(dataset=name, family=task.family, incumbent=key, direction=side,
                                 method=method, **line, both=all(a["passed"] for a in repeated)))
        print(name, "complete", flush=True)
    dest.mkdir(exist_ok=True, parents=True)
    summary, detail = pd.DataFrame(rows), pd.DataFrame(parts)
    for key in BANKS:
        for side in ("high", "low"):
            out = summary[(summary.incumbent == key) & (summary.direction == side)]
            out.to_csv(dest/f"{key}_{side}.csv", index=False, float_format="%.14g")
    group = summary.groupby(["incumbent", "family", "method"], as_index=False)
    total = group.agg(directions=("dataset", "count"), passed=("passed", "sum"),
                      material=("material", "sum"), both=("both", "sum"),
                      d_MAE=("d_MAE", "mean"), d_tail=("d_tail", "mean"))
    total.to_csv(dest/"families.csv", index=False, float_format="%.14g")
    detail.to_csv(dest/"folds.csv", index=False, float_format="%.16g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".cache/ird"))
    parser.add_argument("--dest", type=Path, default=Path("results/scale_numeric"))
    args = parser.parse_args()
    with threadpool_limits(1):
        run(args.root, args.dest)
