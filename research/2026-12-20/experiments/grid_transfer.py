"""P250. Do the constrained updates transfer to earlier forest forecasts?"""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from experiments import ctr_sources, exchange_numeric as old, grid_projection as recipe
from experiments import refit_grid, shortfall_replay
from experiments.frontier import wmed
from experiments.guard_audit import cvar_band
from experiments.ird_fit import selected, signature
from experiments.ird_split import indices, read, split, REPEATS
from experiments.lattice_rule import RATIOS
from experiments.ordered_pool import readout
from experiments.predictable_gains import Design
from experiments.projection import UniformBins
from experiments.signs import features


ORIGINAL = (*old.FIXED, "P153", "P145_observed", "posterior")
METHODS = (*ORIGINAL, *recipe.METHODS, "ordinary")
TESTS = ("reference", "pool", "homogeneous", "P153", "P248_quarter", "P248_plain",
         "P248_continuous", "ordinary")
KEY = ["dataset", "family", "direction", "cut"]


def feed(prob, sign, t, idx):
    f = UniformBins(prob[1][idx, ::sign], lower=-.05)
    r, h = [UniformBins(prob[i][idx, ::sign], lower=-.05).quantile(.5) for i in (0, 2)]
    p = f.quantile(.5)
    q = np.column_stack((r, p, h, (p+h)*.5, wmed(f, t, RATIOS)))
    return f, q, {"P15": features(f, r, t)[0]}


def predict(prob, sign, t, y, group, cal, test, seed, fold):
    """Only calibration labels and calibration group identifiers enter this call."""
    if (sign not in (1, -1) or np.shape(y) != cal.shape or np.shape(group) != cal.shape
            or np.intersect1d(cal, test).size or not len(test)):
        raise ValueError("Separate prediction and calibration roles required")
    f, q, x = feed(prob, sign, t, cal)
    b, forecasts, z = feed(prob, sign, t, test)
    w = np.ones(len(y))
    fit = recipe.fit(f, q[:, 0], q[:, 1], y, t, w, group, x)
    out = fit.apply(b, forecasts[:, 0], forecasts[:, 1], z)
    one, row, single = feed(prob, sign, t, test[:1])
    individual = fit.apply(one, row[:, 0], row[:, 1], single)
    for k, v in out.items():
        np.testing.assert_allclose(v[:1], individual[k], atol=1.e-9, rtol=0.)
    h = refit_grid.infer(fit.tree, z["P15"])
    _, menu = shortfall_replay.menu(b, forecasts[:, 0], forecasts[:, 1], t, h, "plain")
    out["ordinary"] = menu[:, 2]
    count = len(np.unique(group))
    design = Design.from_bins(f, q, y, t)
    table, _ = design.apply(q, y, t, group, w, [154, seed, fold, count, 0])
    for k, v in (("P153", "main"), ("P145_observed", "direct"), ("posterior", "model")):
        out[k] = readout(forecasts, forecasts[:, 0], old.select(table[v]))
    out.update({k:forecasts[:, j] for j, k in enumerate(old.FIXED)})
    if (set(out) != set(METHODS) or not all(a.shape == test.shape and np.isfinite(a).all()
                                           for a in out.values())):
        raise ValueError("Missing or invalid prediction")
    info = next(z for z in fit.checks if z["method"] == recipe.PRIMARY)
    meta = dict(groups=count, calibration=len(cal), cal_high=int((y >= t).sum()),
                grid=fit.scale, fallback=info["fallback"], fraction=info["fraction"],
                gap=info["achieved"], excess=info["upper"]-info["objective"],
                any_fallback=sum(z["fallback"] for z in fit.checks))
    return out, meta


def trial(prob, sign, cut, y, train, cal, test, group, seed, fold):
    if np.intersect1d(group[cal], group[test]).size or np.intersect1d(
            group[train], group[np.r_[cal, test]]).size:
        raise ValueError("Repeated input across roles")
    oriented = sign*y
    lo, hi = oriented[train].min(), oriented[train].max()
    cutoff = np.quantile(oriented[train], cut)
    scale = (hi-lo)/10.
    t = (cutoff-lo)/scale
    preds, diag = predict(prob, sign, t, (oriented[cal]-lo)/scale, group[cal],
                          cal, test, seed, fold)
    target = (oriented[test]-lo)/scale
    high = target >= t
    np.testing.assert_array_equal(high, oriented[test] >= cutoff)
    losses = {name:abs(v-target)/10. for name, v in preds.items()}
    flags = {name:v >= t for name, v in preds.items()}
    return (seed, high, losses, flags), dict(seed=seed, fold=fold, rows=len(high),
                                            high=int(high.sum()), **diag)


def summarize(runs):
    """Concatenate repeated held-out predictions only after scaling their errors."""
    if len(runs) != 5*len(REPEATS) or any(sum(a[0] == s for a in runs) != 5 for s in REPEATS):
        raise ValueError("Missing repeat or fold")
    seeds = np.concatenate([np.full(len(v[1]), v[0]) for v in runs])
    hi = np.concatenate([v[1] for v in runs])
    errors = {k:np.concatenate([v[2][k] for v in runs]) for k in METHODS}
    flags = {k:np.concatenate([v[3][k] for v in runs]) for k in METHODS}
    def avg(v, mask):
        return float(v[mask].mean()) if np.any(mask) else np.nan
    for k, e in errors.items():
        row = dict(method=k, n=len(e), n_high=hi.sum(), mae=e.mean(), tail_mae=avg(e, hi),
                   below=avg(e, ~hi), true=int((flags[k] & hi).sum()),
                   false=int((flags[k] & ~hi).sum()))
        for seed in REPEATS:
            row[f"mean_{seed}"] = avg(e, seeds == seed)
            row[f"tail_{seed}"] = avg(e, hi & (seeds == seed))
        for base in ("reference", "pool"):
            row["residual_"+base] = cvar_band(e, errors[base])["worst_d_CVaR"]
        yield row


def dataset(row, root):
    f = read(root, row.dataset)
    x, y = f.iloc[:, 1:].to_numpy("f4"), f.iloc[:, 0].to_numpy(float)
    if len(x) != row.rows:
        raise ValueError("Changed number of rows")
    runs = {k:[] for k in product((1, -1), old.TARGETS)}
    def key(sign, cut):
        return dict(dataset=row.dataset, family=row.family, direction="high" if sign == 1
                    else "low", cut=cut)
    checks = []
    for seed in REPEATS:
        folds, group = split(x, seed)
        seen = np.zeros(len(x), dtype=int)
        for j in range(5):
            tr, va, te = indices(folds, j)
            np.add.at(seen, te, 1)
            path = root/"forecasts"/row.dataset/f"r{seed}_f{j}.npz"
            with np.load(path) as z:
                if (z["digest"].item() != signature(x, y, tr, va, te, seed, j)
                        or float(z["low"]) != y[tr].min() or float(z["high"]) != y[tr].max()):
                    raise ValueError("Incompatible forest inputs")
                prob = [z[k] for k in old.FIXED]
            if any(a.shape != (len(x), 101) for a in prob):
                raise ValueError("Unexpected forest grid")
            for (sign, cut), entries in runs.items():
                item, info = trial(prob, sign, cut, y, tr, va, te, group, seed, j)
                entries.append(item)
                checks.append(dict(**key(sign, cut), **info))
        if not np.all(seen == 1):
            raise ValueError("Incomplete test coverage")
    scores = [dict(**key(sign, cut), **a) for (sign, cut), records in runs.items()
              for a in summarize(records)]
    return pd.DataFrame(scores), pd.DataFrame(checks)


def verify(frame, study):
    prev = Path("results/bridge_numeric")/study
    orig = pd.concat([pd.read_csv(prev/f"tasks_{round(c*100)}_full_{d}.csv",
                                  float_precision="round_trip")
                      for c, d in product(old.TARGETS, ("high", "low"))])
    a = orig[(orig.calibration == "all") & orig.method.isin(ORIGINAL)]
    b = frame[frame.method.isin(ORIGINAL)]
    if set(a.method) != set(ORIGINAL):
        raise ValueError("Missing published comparator")
    q = a.merge(b, on=KEY+["method"], validate="1:1")
    if len(a) != len(b) or len(q) != len(a):
        raise ValueError("Historical scores do not align")
    for metric in ["n", "n_high", "mae", "tail_mae", *[k+str(s) for s in REPEATS
                                                       for k in ("mean_", "tail_")]]:
        np.testing.assert_allclose(q[metric+"_x"], q[metric+"_y"], rtol=0., atol=1.e-10)
    return len(q)


def compare(frame):
    def win(x, b, a="mae", h="tail_mae"):
        return (x[a] <= b[a]) & (x[h] < b[h])

    if set(frame.method) != set(METHODS) or frame.duplicated(KEY+["method"]).any():
        raise ValueError("Incomplete or duplicate methods")
    out = []
    for name, sub in frame.groupby("method"):
        z = sub.set_index(KEY).sort_index()
        for k in TESTS:
            b = frame[frame.method == k].set_index(KEY).sort_index()
            pd.testing.assert_index_equal(z.index, b.index)
            z["pass_"+k] = win(z, b)
            z["loss_"+k] = win(b, z)
            z["repeat_"+k] = np.logical_and.reduce(
                [win(z, b, f"mean_{s}", f"tail_{s}") for s in REPEATS])
            z["d_mae_"+k] = z.mae-b.mae
            z["d_tail_"+k] = z.tail_mae-b.tail_mae
        z["both"] = z.pass_reference & z.pass_pool
        z["both_repeat"] = z.repeat_reference & z.repeat_pool
        z["band"] = z.both & (z.residual_pool <= 0.) & (z.residual_reference <= 0.)
        out.append(z.reset_index())
    return pd.concat(out, ignore_index=True)


def tables(results):
    main, differences, deletion = [], [], []
    for (method, cut), z in results.groupby(["method", "cut"]):
        ident = dict(method=method, cut=cut)
        row = dict(**ident, directions=len(z), valid=z.tail_mae.count(), ordinary=z.mae.mean(),
                   high=z.tail_mae.mean(), below=z.below.mean(), family=z.groupby("family").mae.mean().mean(),
                   family_high=z.groupby("family").tail_mae.mean().mean(), both=z.both.sum(),
                   both_repeat=z.both_repeat.sum(), band=z.band.sum(),
                   true=z["true"].sum(), false=z["false"].sum())
        main.append(row)
        for k in TESTS:
            differences.append(dict(**ident, reference=k, passes=z["pass_"+k].sum(),
                                    losses=z["loss_"+k].sum(), repeat=z["repeat_"+k].sum(),
                                    d_mae=z["d_mae_"+k].mean(), d_high=z["d_tail_"+k].mean()))
            if method != recipe.PRIMARY or k not in ("P153", "P248_quarter"):
                continue
            for d in z.dataset.unique():
                r = z[z.dataset != d]
                deletion.append(dict(**ident, reference=k, dropped=d,
                                     d_mae=r["d_mae_"+k].mean(), d_high=r["d_tail_"+k].mean()))
    return dict(means=pd.DataFrame(main), comparisons=pd.DataFrame(differences),
                deletion=pd.DataFrame(deletion))


def run(study, root, dest):
    tasks = list(selected(root) if study == "ird" else ctr_sources.roster(root))
    if len(tasks) != (28 if study == "ird" else 25):
        raise ValueError("Incomplete task roster")
    start = monotonic()
    scores, diagnostics = [], []
    for task in tasks:
        a, b = dataset(task, root)
        scores.append(a)
        diagnostics.append(b)
        print(task.dataset, len(a), round(monotonic()-start, 2), flush=True)
    frame = pd.concat(scores, ignore_index=True)
    if len(frame) != len(tasks)*4*len(METHODS):
        raise ValueError("Incomplete scores")
    print("matched", verify(frame, study), flush=True)
    results = compare(frame)
    dest.mkdir(parents=True, exist_ok=True)
    checks = pd.concat(diagnostics, ignore_index=True)
    for name, data in dict(tasks=results, checks=checks, **tables(results)).items():
        data.to_csv(dest/f"{name}.csv", index=False, float_format="%.17g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("ird", "ctr"))
    parser.add_argument("--dest", default=Path("results/grid_transfer"), type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        run(args.study, Path(".cache/ird") if args.study == "ird" else ctr_sources.ROOT,
            args.dest/args.study)
