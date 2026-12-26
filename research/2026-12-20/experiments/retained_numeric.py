"""P124. Retained-fraction correction on the existing 28 numeric tasks."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.ird_fit import selected
from experiments.ird_split import read
from experiments.miss_numeric import panels
from experiments.movement_numeric import aggregate
from experiments.retained import Design
from experiments.scale_numeric import BANKS, restrict


OLD = {"miss_numeric": ("P95", "P98", "P101", "P103"),
       "movement_numeric": ("P108", "adaptive")}
SIMPLE = ("quarter", "half", "full")


def decisions(a, b, y, t, r, v):
    """Use the reserved calibration labels y. Test outcomes are unavailable."""
    if not 0. < t < 10. or a.shape != b.shape or a.shape != y.shape or r.shape != v.shape:
        raise ValueError("Unexpected data")
    grid = np.linspace(0., 1., 257)**2
    left, right = [np.minimum(1., restrict(a, b+offset, t)-a) for offset in (-.001, .001)]
    design = Design(grid, left, right, y-a, np.ones(len(y)))
    fit = design.fit()
    best, share, gain = design.flat()
    if (fit.balanced.floor < fit.fraction_low-1.e-12 or
            fit.risk+fit.fraction_low*fit.gain_high > 1.e-10):
        raise ArithmeticError("Calibration bound failed")
    u = restrict(r, v, t)
    d = np.minimum(1., u-r)
    out = dict(P124=np.clip(r+fit.balanced(d), r, u), accuracy=np.clip(r+fit.accuracy(d), r, u),
               flat=np.clip(r+share*d, r, u), flat_accuracy=np.clip(r+best*d, r, u),
               quarter=r+.25*(u-r), half=.5*(r+u), full=u, cap25=np.minimum(r+.25, u))
    if (np.any(out["P124"]-r < fit.fraction_low*(u-r)-2.e-12) or
            any(not np.isfinite(x).all() or (x < r).any() or (x > u).any() for x in out.values())):
        raise ArithmeticError("Individual bound failed")
    return out, dict(gain_lower=fit.gain_low, gain_upper=fit.gain_high, gain=-fit.risk,
                     fraction=fit.fraction_low, upper_fraction=fit.fraction_high,
                     guaranteed=fit.balanced.floor, rounding=design.rounding,
                     degenerate=fit.degenerate, flat_best=best, flat_balanced=share, flat_gain=gain)


def compare(frame, old):
    """Check matching interventions before comparing methods on a direction and bank."""
    def select(table, method):
        x = table[table.method == method].set_index("dataset").sort_index()
        if x.empty or not x.index.is_unique:
            raise ValueError("Missing or duplicated row")
        return x

    main = select(frame, "P124")
    rivals = {k: select(frame, k) for k in (*SIMPLE, "cap25", "flat", "flat_accuracy", "accuracy")}
    for key, names in OLD.items():
        for name in SIMPLE:
            a, b = rivals[name], select(old[key], name)
            pd.testing.assert_frame_equal(a[["n", "high", "passed", "both", "harmful", "material"]],
                                          b[["n", "high", "passed", "both", "harmful", "material"]])
            np.testing.assert_allclose(a[["d_MAE", "d_tail", "CVaR99"]],
                                       b[["d_MAE", "d_tail", "CVaR99"]], rtol=0., atol=1.e-12)
        rivals.update({name: select(old[key], name) for name in names})
    for name, rival in rivals.items():
        pd.testing.assert_frame_equal(main[["family", "incumbent", "direction", "n", "high"]],
                                      rival[["family", "incumbent", "direction", "n", "high"]])
        delta = main[["d_MAE", "d_tail"]]-rival[["d_MAE", "d_tail"]]
        yield main[["family", "incumbent", "direction"]].assign(
            rival=name, overall=delta.d_MAE, large=delta.d_tail,
            wins=(delta.d_MAE <= 0.) & (delta.d_tail < 0.),
            losses=(delta.d_MAE >= 0.) & (delta.d_tail > 0.)).reset_index()


def run(root, results):
    dest = results/"retained_numeric"
    dest.mkdir(exist_ok=True, parents=True)
    scores, fits, comparisons = [], [], []
    for task in selected(root):
        table = read(root, task.dataset)
        x, y = table.iloc[:, 1:].to_numpy("f4"), table.iloc[:, 0].to_numpy(float)
        sets = {}
        base = dict(dataset=task.dataset, family=task.family)
        for meta, p in panels(root, task.dataset, x, y):
            out, info = decisions(*(p[k] for k in ("a", "b", "y", "t", "r", "v")))
            fits.append(dict(**base, **meta, **info))
            frame = pd.DataFrame(dict(ix=p["ix"], seed=meta["seed"], y=p["test_y"], t=p["t"],
                                       r=p["r"], v=p["v"], **out))
            sets.setdefault((meta["incumbent"], meta["direction"]), []).append(frame)
        for (key, side), frames in sets.items():
            rows = aggregate(pd.concat(frames, ignore_index=True), tuple(out), len(y))
            scores.extend(dict(**base, incumbent=key, direction=side, **a) for a in rows)
        print(task.dataset, len(scores), flush=True)
    data = pd.DataFrame(scores)
    if len(fits) != 1680 or len(data) != 1344:
        raise ValueError("Incomplete comparison")
    for key in BANKS:
        for side in ("high", "low"):
            frame = data[(data.incumbent == key) & (data.direction == side)]
            path = f"{key}_{side}.csv"
            old = {k: pd.read_csv(results/k/path) for k in OLD}
            comparisons.extend(compare(frame, old))
            frame.to_csv(dest/path, index=False, float_format="%.16g")
    groups = data.groupby(["family", "incumbent", "method"], as_index=False)
    families = groups.agg(cases=("dataset", "count"), passed=("passed", "mean"),
                          both=("both", "mean"), material=("material", "mean"),
                          advantage=("advantage", "mean"), beat_half=("beats_half", "mean"))
    families.to_csv(dest/"families.csv", index=False, float_format="%.16g")
    pd.concat(comparisons).to_csv(dest/"comparisons.csv", index=False, float_format="%.16g")
    df = pd.DataFrame(fits)
    for key in BANKS:
        df[df.incumbent == key].to_csv(dest/f"{key}_folds.csv", index=False, float_format="%.16g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".cache/ird"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    with threadpool_limits(1):
        run(args.root, args.results)
