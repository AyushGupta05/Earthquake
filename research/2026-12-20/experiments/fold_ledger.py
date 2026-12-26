"""P125. Do the learned adjustments justify a curve within each fold?"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.decision import CUTOFF
from experiments.fold_fraction import Frontier
from experiments.fraction_audit import SOURCES, oracle
from experiments.ird_fit import selected
from experiments.ird_split import REPEATS, read
from experiments.miss_numeric import panels
from experiments.prox_numeric import RANGE
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.retained_numeric import decisions
from experiments.scale_audit import forecasts
from experiments.scale_fit import upper
from experiments.scale_numeric import BANKS, restrict


def evidence(r, u, y, t, group, candidates, previous, unit=1.):
    f = Frontier(r, u, y, y >= t, group)
    for case in oracle(r, u, y, t, candidates):
        name = case["method"]
        x = candidates[name]
        if name in previous:
            line = previous[name]
            np.testing.assert_allclose([case[k] for k in ("capacity", "saving", "signed_gap", "high_gap")],
                                       [line[k] for k in ("capacity", "saving", "signed_gap", "high_gap")],
                                       rtol=0., atol=1.e-11)
        elif name not in ("half", "full"):
            raise ValueError("Missing previous comparison")
        ans = f.best(x)
        loss = np.mean(abs(x-y))
        lower = (ans.lower-loss)/unit
        upper_gap = (ans.mae-loss)/unit
        common = -case["signed_gap"]/unit
        if upper_gap > common+1.e-10:
            raise ArithmeticError("Fold-specific hindsight was worse")
        if name in ("flat", "flat_accuracy", "half", "full", "quarter") and upper_gap > 1.e-10:
            raise ArithmeticError("A feasible solution was missed")
        yield dict(method=name, n=len(r), high=int(f.high.sum()), groups=len(ans.alpha),
                   empty=int((f.capacity == 0.).sum()), common=common, fold_lower=lower,
                   fold_upper=upper_gap, improved=common-upper_gap,
                   single_adv=common > 1.e-12, fold_adv=lower > 1.e-12,
                   unclear=lower <= 1.e-12 < upper_gap, separated=lower > 1.e-7,
                   material=lower > .0001, mean=loss/unit, saving=ans.required/unit,
                   matched=ans.saving/unit, price=ans.price,
                   **{f"alpha_{g}": a for g, a in zip(f.groups, ans.alpha)})


def lookup(data):
    if not data.method.is_unique or data.empty:
        raise ValueError("Empty or duplicated comparison")
    return data.set_index("method").to_dict("index")


def dataset(root, results, tag, scale, n):
    ctx, _, r, v = forecasts(root, tag, scale, n)
    r, v = r.astype(float), v.astype(float)
    t, y = CUTOFF[tag], ctx["y"]
    np.testing.assert_array_equal(ctx["high"], y >= t)
    choices = {True: {}, False: {}}
    base = Path(str(n))/scale
    for method, stem in SOURCES.items():
        with np.load(root/tag/f"{stem}_{n}_{scale}"/"predictions.npz") as z:
            choices[False][method] = ("fractions", method, z[method])
            choices[True][method+"_locked"] = ("fractions", method+"_locked", z["locked"])
    with np.load(root/tag/f"retained_{n}_{scale}"/"predictions.npz") as z:
        for name in ("P122", "flat"):
            choices[True][name] = ("retained", name, z[name])
    with np.load(root/tag/f"movement_{n}_{scale}"/"predictions.npz") as z:
        for name in ("P108", "adaptive", "unrestricted", "locked"):
            label = "P108_locked" if name == "locked" else name
            choices[name == "locked"][label] = ("movement", name, z[name])
    tables = {stem: pd.read_csv(results/stem/base/f"{tag}_oracle.csv")
              for stem in ("fractions", "retained", "movement")}
    if any(not ((x.models == n) & (x.catalogue == tag) & (x.scale == scale)).all()
           for x in tables.values()):
        raise ValueError("Mismatched earthquake tables")
    if (y.shape != (len(r),) or r.shape != (len(y), 3) or v.shape != r.shape
            or not np.array_equal(np.unique(ctx["fold"]), np.arange(5))):
        raise ValueError("Inconsistent earthquake panels")
    rows = []
    for j, d in enumerate(DURATIONS):
        index = {k: lookup(z[z.seconds == d]) for k, z in tables.items()}
        for locked, methods in choices.items():
            a = r[:, j]
            b = upper(a, v[:, j], t, locked)
            ref = {k: index[stem][name] for k, (stem, name, _) in methods.items()}
            out = {k: x[:, j] for k, (_, _, x) in methods.items()}
            out.update(half=.5*(a+b), full=b)
            checks = evidence(a, b, y, t, ctx["fold"], out, ref)
            rows.extend(dict(catalogue=tag, scale=scale, models=n, seconds=d,
                             locked=locked, **row) for row in checks)
    dest = results/"fold_fractions"/base
    dest.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(dest/f"{tag}.csv", index=False, float_format="%.17g")
    print(tag, scale, n, len(rows), flush=True)


def numeric(root, results):
    old = {(key, side): pd.read_csv(results/"retained_numeric"/f"{key}_{side}.csv")
           for key in BANKS for side in ("high", "low")}
    rows = []
    for task in selected(root):
        table = read(root, task.dataset)
        x, y = table.iloc[:, 1:].to_numpy("f4"), table.iloc[:, 0].to_numpy(float)
        frames = {}
        for meta, p in panels(root, task.dataset, x, y):
            out, _ = decisions(*(p[k] for k in ("a", "b", "y", "t", "r", "v")))
            uid = 5*REPEATS.index(meta["seed"])+meta["fold"]
            frame = pd.DataFrame(dict(group=uid, ix=p["ix"], y=p["test_y"], t=p["t"],
                                      r=p["r"], v=p["v"], **out))
            frames.setdefault((meta["incumbent"], meta["direction"]), []).append(frame)
        for (key, side), parts in frames.items():
            z = pd.concat(parts, ignore_index=True)
            prev = old[key, side]
            ref = lookup(prev[prev.dataset == task.dataset])
            r, v, y0, t, group = (z[k].to_numpy() for k in ("r", "v", "y", "t", "group"))
            np.testing.assert_array_equal(np.unique(group), np.arange(10))
            for k in range(2):
                np.testing.assert_array_equal(np.sort(z.ix[group//5 == k]), np.arange(len(y)))
            output = {name: z[name].to_numpy()-t for name in out}
            for name in out:
                row = ref[name]
                np.testing.assert_allclose(np.mean(abs(z[name].to_numpy()-y0))/RANGE,
                                           row["MAE"], rtol=0., atol=1.e-12)
            checks = evidence(r-t, restrict(r, v, t)-t, y0-t, 0., group, output, ref, RANGE)
            rows.extend(dict(dataset=task.dataset, family=task.family, incumbent=key,
                             direction=side, **row) for row in checks)
        print(task.dataset, len(rows), flush=True)
    if len(rows) != 1344:
        raise ValueError("Incomplete numeric results")
    dest = results/"fold_fractions"/"numeric"
    dest.mkdir(exist_ok=True, parents=True)
    data = pd.DataFrame(rows)
    for key in BANKS:
        data[data.incumbent == key].to_csv(dest/f"{key}.csv", index=False, float_format="%.17g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=(*THRESHOLDS, "ceed_local", "numeric"))
    parser.add_argument("--scale", choices=("archive", "pilot", "full"), default="archive")
    parser.add_argument("--models", type=int, choices=(5, 15), default=15)
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    with threadpool_limits(1):
        for tag in args.tags:
            if tag == "numeric":
                numeric(args.root/"ird", args.results)
            else:
                dataset(args.root, args.results, tag, args.scale, args.models)
