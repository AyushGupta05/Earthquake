"""P105. Continuous protection and its price outside seismology."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.continuum import train as sweep
from experiments.continuum_check import diagnose
from experiments.fraction_audit import oracle
from experiments.ird_fit import selected, signature
from experiments.ird_split import REPEATS, indices, read, split
from experiments.miss_budget import train
from experiments.miss_policy import GRID, choose, direct, measure
from experiments.prox_numeric import RANGE, inputs
from experiments.scale_coverage import train as covered
from experiments.scale_numeric import BANKS, GRID as CELLS, metrics, restrict
from experiments.scale_rule import fit

VARIANTS = (("P103", False, "all"), ("locked", True, "all"), ("row", False, "row"))


def path(a, b, y, size, t, r, v, locked, kind):
    """One set of calibration choices. Test labels are not arguments."""
    w = np.ones(len(a))
    u = restrict(a, b, t, locked)
    limit = restrict(r, v, t, locked)
    costs, pred, curves = {}, {}, {}
    previous, held = a, r
    for eta in GRID:
        op, _ = train(a, u, y, w, size, eta, kind=kind)
        x = op.predict(a, u)
        new = op.predict(r, limit)
        if (x < previous-1.e-9).any() or (new < held-1.e-9).any():
            raise ArithmeticError("The allowed profiles are nested")
        costs[eta] = measure(a, x, y, w, size, .05, kind)[0]
        curves[eta], pred[eta] = op, new
        previous, held = x, new
    eta = choose(costs)
    selected_rule = curves[eta]
    proof = direct(a, selected_rule.predict(a, u), y, w, size, .05, eta, kind)
    if proof["visible"] or proof["positive"] > 1.e-10:
        raise ArithmeticError("Invalid threshold charges on the fitted law")
    return pred[eta], pred, dict(level=eta, loss=costs[eta], resets=len(selected_rule.at),
                                 peak=proof["peak"], integrated=proof["positive"])


def decisions(a, b, y, size, t, r, v):
    if not 0. < t < 10.:
        raise ValueError("Expected an interior training threshold")
    u, end = restrict(a, b, t), restrict(r, v, t)
    w = np.ones(len(y))
    primary, _ = fit(a, u, y, w, CELLS, 1., 2., .05)
    groups, _ = covered(a, u, y, w, size, CELLS)
    exact, _ = sweep(a, u, y, w, size)
    common, _ = covered(a, u, y, w, size, [-1., 10.], lipschitz=1.)
    if measure(a, common.predict(a, u), y, w, size, .05, "all")[0] > 1.e-10:
        raise ArithmeticError("Scalar violates the training constraint")
    out = dict(quarter=r+.25*(end-r), half=.5*(r+end), full=end,
               P95=primary.predict(r, end), P98=groups.predict(r, end),
               P101=exact.predict(r, end), scalar=common.predict(r, end))
    details = []
    for name, locked, kind in VARIANTS:
        out[name], levels, diag = path(a, b, y, size, t, r, v, locked, kind)
        details.append(dict(method=name, **diag))
        if name == "P103":
            np.testing.assert_allclose(levels[0.], out["P101"], rtol=0., atol=1.e-8)
            out["eta01"], out["eta10"] = levels[.01], levels[.1]
    if (any(not np.isfinite(z).all() or (z < r).any() or (z > end).any() for z in out.values())
            or not np.array_equal(out["locked"] >= t, r >= t)):
        raise ArithmeticError("Violation of an individual forecast bound")
    return out, details


def panels(root, task, x, y):
    for seed in REPEATS:
        fold, ids = split(x, seed)
        counts = np.bincount(ids)[ids]
        for k in range(5):
            tr, va, te = indices(fold, k)
            with np.load(root/"forecasts"/task/f"r{seed}_f{k}.npz") as z:
                if z["digest"].item() != signature(x, y, tr, va, te, seed, k):
                    raise ValueError("Forest fit mismatch")
                low, high = float(z["low"]), float(z["high"])
                if low != y[tr].min() or high != y[tr].max() or low >= high:
                    raise ValueError("Incorrect normalization")
                bank = {key: z[key] for key in BANKS}
            for sign, side in ((1, "high"), (-1, "low")):
                labels = sign*y
                start = low if sign == 1 else -high
                threshold = np.quantile(labels[tr], .95)
                cut = (threshold-start)/(high-low)*RANGE+5./101.
                yn = (labels-start)/(high-low)*RANGE+5./101.
                if not np.array_equal(yn >= cut, labels >= threshold):
                    raise ArithmeticError("Cutoff drift")
                all_inputs = inputs(bank, sign, cut)
                for key in BANKS:
                    r, v = all_inputs[key], all_inputs["tilt"]
                    meta = dict(seed=seed, fold=k, incumbent=key, direction=side)
                    yield meta, dict(ix=te, a=r[va], b=v[va], y=yn[va], size=counts[va],
                                     t=cut, r=r[te], v=v[te], test_y=yn[te])


def assess(frame, methods):
    y, t, r, v = (frame[k].to_numpy() for k in ("y", "t", "r", "v"))
    idx = [np.flatnonzero(frame.seed.to_numpy() == seed) for seed in REPEATS]
    for locked in (False, True):
        subset = {name: frame[name].to_numpy()-t for name in methods if (name == "locked") == locked}
        if not subset:
            continue
        limit = restrict(r, v, t, locked)
        for line in oracle(r-t, limit-t, y-t, 0., subset):
            name = line["method"]
            x = frame[name].to_numpy()
            raw = metrics(r, x, y, t)
            if raw["harmful"]:
                raise ArithmeticError("A large target got worse")
            repeats = [metrics(r[i], x[i], y[i], t[i]) for i in idx]
            scale = diagnose(r, x, y, np.ones(len(y)), np.ones(len(y)))
            if abs(scale["loss"]/RANGE-raw["d_MAE"]) > 1.e-10:
                raise ArithmeticError("Integrated MAE mismatch")
            yield dict(**line, **raw, both=all(a["passed"] for a in repeats),
                       norm_gap=line["signed_gap"]/RANGE, norm_tail_gap=line["high_gap"]/RANGE,
                       exact_double=scale["double"]/RANGE, exact_five=scale["five"]/RANGE)


def reconcile(summary, folder):
    for key in BANKS:
        for side in ("high", "low"):
            old = pd.read_csv(folder/f"{key}_{side}.csv")
            new = summary[(summary.incumbent == key) & (summary.direction == side)]
            for method in ("P95", "quarter", "half", "full"):
                a, b = [w[w.method == method].set_index("dataset").sort_index() for w in (old, new)]
                if not len(a) or not a.index.is_unique or not a.index.equals(b.index):
                    raise ValueError("Missing rows in P96 comparison")
                for name in ("n", "high", "passed", "both", "harmful", "material"):
                    np.testing.assert_array_equal(a[name], b[name])
                for name in ("d_MAE", "d_tail", "CVaR99"):
                    np.testing.assert_allclose(a[name], b[name], rtol=0., atol=1.e-12)


def run(root, results):
    scores, designs = [], []
    for task in selected(root):
        name = task.dataset
        table = read(root, name)
        x, y = table.iloc[:, 1:].to_numpy("f4"), table.iloc[:, 0].to_numpy(float)
        sets = {}
        base = dict(dataset=name, family=task.family)
        for meta, p in panels(root, name, x, y):
            value, detail = decisions(*(p[k] for k in ("a", "b", "y", "size", "t", "r", "v")))
            designs.extend({**base, **meta, **row} for row in detail)
            frame = pd.DataFrame(dict(ix=p["ix"], seed=meta["seed"], y=p["test_y"],
                                      t=p["t"], r=p["r"], v=p["v"], **value))
            sets.setdefault((meta["incumbent"], meta["direction"]), []).append(frame)
        for (key, direction), frames in sets.items():
            z = pd.concat(frames, ignore_index=True)
            for seed in REPEATS:
                np.testing.assert_array_equal(np.sort(z.ix[z.seed == seed]), np.arange(len(y)))
            tests = assess(z, tuple(value))
            scores.extend(dict(**base, incumbent=key, direction=direction, **row) for row in tests)
        print(name, len(scores), flush=True)
    out = pd.DataFrame(scores)
    reconcile(out, results/"scale_numeric")
    dest = results/"miss_numeric"
    dest.mkdir(exist_ok=True, parents=True)
    for key in BANKS:
        for side in ("high", "low"):
            rows = out[(out.incumbent == key) & (out.direction == side)]
            rows.to_csv(dest/f"{key}_{side}.csv", index=False, float_format="%.16g")
    grouped = out.groupby(["family", "incumbent", "method"], as_index=False)
    stats = grouped.agg(directions=("dataset", "count"), passed=("passed", "sum"),
                        both=("both", "sum"), material=("material", "sum"),
                        advantage=("advantage", "sum"), d_MAE=("d_MAE", "mean"),
                        d_tail=("d_tail", "mean"), norm_gap=("norm_gap", "mean"))
    stats.to_csv(dest/"families.csv", index=False, float_format="%.16g")
    fit = pd.DataFrame(designs)
    fit.to_csv(dest/"folds.csv", index=False, float_format="%.16g")
    fit.groupby(["incumbent", "method", "level"], as_index=False).agg(
        folds=("dataset", "count"), max_positive=("integrated", "max"),
        max_resets=("resets", "max")).to_csv(dest/"levels.csv", index=False, float_format="%.16g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".cache/ird"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    with threadpool_limits(1):
        run(args.root, args.results)
