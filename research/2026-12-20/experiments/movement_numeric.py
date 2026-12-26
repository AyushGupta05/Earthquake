"""P109. Ordered forecast steps on disjoint numeric calibration and test panels."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.ird_fit import selected
from experiments.ird_split import REPEATS, read
from experiments.miss_numeric import assess, panels
from experiments.movement_audit import assess as curve_points
from experiments.ordered_movement import GRID, Table, calibrate, ordering
from experiments.prox_numeric import RANGE
from experiments.scale_numeric import BANKS, restrict


CONFIG = {"P108": (16, "proposal"), "reverse": (16, "reverse"),
          "relative": (16, "relative"), "four": (4, "proposal"),
          "sixty_four": (64, "proposal")}


def decisions(a, b, y, t, r, v):
    if not 0. < t < 10.:
        raise ValueError("Expected an interior cutoff")
    w = np.ones(len(y))
    cap = restrict(a, b, t)
    u = restrict(r, v, t)
    out = dict(quarter=r+.25*(u-r), half=.5*(r+u), full=u)
    for name, (n, order) in CONFIG.items():
        fit, facts = calibrate(a, cap, b, y, w, t, order, n, audit=name == "P108")
        table = Table.restore(fit.export())
        out[name] = table.predict(r, u, v)
        if name == "P108":
            op = table
            extra = ordering(table, a, cap, b, y, w)
            info = dict(n_cal=len(y), cal_area=facts["area"]/len(y)/RANGE,
                        cal_gain=facts["half_gain"]/len(y)/RANGE, error=facts["error"],
                        fraction=GRID[op.adaptive], **{"cal_"+k: val for k, val in extra.items()})
    out.update(adaptive=op.predict(r, u, v, op.adaptive),
               adaptive_flat=op.predict(r, u, v, op.adaptive, "flat"),
               halfway=op.predict(r, u, v, kind="halfway"),
               unrestricted=op.predict(r, u, v, kind="unrestricted"))
    if any(not np.isfinite(z).all() or (z < r).any() or (z > u).any() for z in out.values()):
        raise ArithmeticError("Violated protected interval")
    return out, op, info


def reconcile(rows, directory):
    """The exact same three fixed forecasts must reproduce the earlier directions."""
    comparisons = []
    for key in BANKS:
        for side in ("high", "low"):
            old = pd.read_csv(directory/f"{key}_{side}.csv")
            new = rows[(rows.incumbent == key) & (rows.direction == side)]
            for name in ("quarter", "half", "full"):
                a, b = [frame[frame.method == name].set_index("dataset").sort_index()
                        for frame in (old, new)]
                if a.empty or not a.index.is_unique or not a.index.equals(b.index):
                    raise ValueError("Different validation tasks")
                for k in ("n", "high", "passed", "both", "harmful", "material"):
                    np.testing.assert_array_equal(a[k], b[k])
                for k in ("d_MAE", "d_tail", "CVaR99"):
                    np.testing.assert_allclose(a[k], b[k], atol=1.e-12, rtol=0.)
            for name in ("P95", "P98", "P101", "P103"):
                base = old[old.method == name].set_index("dataset")
                for method in ("P108", "adaptive", "unrestricted", "half"):
                    policy = new[new.method == method].set_index("dataset")
                    if (not base.index.is_unique or not policy.index.is_unique or
                            set(base.index) != set(policy.index)):
                        raise ValueError("Missing matched method")
                    for task in policy.index:
                        x, z = policy.loc[task], base.loc[task]
                        comparisons.append(dict(dataset=task, family=x.family, incumbent=key,
                            direction=side, method=method, comparator=name,
                            all_gap=x.d_MAE-z.d_MAE, high_gap=x.d_tail-z.d_tail,
                            wins=x.d_MAE <= z.d_MAE and x.d_tail < z.d_tail,
                            losses=x.d_MAE >= z.d_MAE and x.d_tail > z.d_tail))
    return pd.DataFrame(comparisons)


def aggregate(frame, methods, n):
    y = frame.y.to_numpy()
    high = y >= frame.t.to_numpy()
    h = frame.half.to_numpy()
    for seed in REPEATS:
        np.testing.assert_array_equal(np.sort(frame.ix[frame.seed == seed]), np.arange(n))
    if not high.any() or len(frame) != n*len(REPEATS):
        raise ValueError("Empty upper tail or incomplete coverage")
    for row in assess(frame, methods):
        x = frame[row["method"]].to_numpy()
        error = abs(x-y)-abs(h-y)
        delta = error.mean()/RANGE
        tail = error[high].mean()/RANGE
        yield dict(**row, half_change=delta, half_tail=tail, beats_half=delta <= 0. and tail < 0.,
                   loses_half=delta >= 0. and tail > 0., lost_high=int((error[high] > 0.).sum()))


def summarize(points, fits):
    keys = ["dataset", "family", "incumbent", "direction"]
    values = ["n", "high", "saving", "transfer", "moved", "moved_flat"]
    z = points.groupby(keys+["level"], as_index=False)[values].sum()
    outputs = []
    for k, b in z.groupby(keys):
        b = b.sort_values("level")
        np.testing.assert_array_equal(b.level.to_numpy(), GRID[::2])
        if b.n.nunique() != 1 or b.high.nunique() != 1 or b.high.min() < 1:
            raise ValueError("Missing cover at some level")
        gain = (b.saving/b.n).to_numpy()/RANGE
        extra = (b.transfer/b.high).to_numpy()/RANGE
        outputs.append(dict(zip(keys, k), held_area=np.sum(gain[:-1]+gain[1:])/32.,
                            held_extra=np.sum(extra[:-1]+extra[1:])/32.,
                            lost_levels=int((extra[1:-1] < 0.).sum()),
                            better_levels=int((gain[1:-1] > 0.).sum())))
    overview = fits.groupby(keys, as_index=False).agg(
        cal_area=("cal_area", "mean"), cal_gain=("cal_gain", "mean"),
        inverted=("inverted", "sum"), mass_error=("mass_error", "mean"),
        distance=("test_distance", "mean"), order_shift=("order_shift", "sum"),
        high_loss=("high_loss", "sum"))
    combined = pd.DataFrame(outputs).merge(overview, on=keys, how="outer",
                                           validate="1:1", indicator=True)
    if not (combined["_merge"] == "both").all():
        raise ValueError("Missing design")
    return z, combined.drop(columns="_merge")


def run(root, results):
    scores, paths, designs = [], [], []
    for task in selected(root):
        table = read(root, task.dataset)
        x, y = table.iloc[:, 1:].to_numpy("f4"), table.iloc[:, 0].to_numpy(float)
        sets = {}
        base = dict(dataset=task.dataset, family=task.family)
        for meta, p in panels(root, task.dataset, x, y):
            out, op, info = decisions(*(p[k] for k in ("a", "b", "y", "t", "r", "v")))
            r, v, test = p["r"], p["v"], p["test_y"]
            u = restrict(r, v, p["t"])
            check = ordering(op, r, u, v, test, np.ones(len(r)))
            designs.append(dict(**base, **meta, **info,
                **{"test_"+k: val for k, val in check.items()},
                inverted=check["inversions"] > 0, order_shift=check["min_prefix"] < -1.e-12,
                mass_error=abs(check["half_total"])/len(r)/RANGE,
                high_loss=check["half_extra"] < -1.e-12))
            paths.extend({**base, **meta, **row} for row in curve_points(op, r, u, v, test))
            frame = pd.DataFrame(dict(ix=p["ix"], seed=meta["seed"], y=test, t=p["t"],
                                      r=r, v=v, **out))
            sets.setdefault((meta["incumbent"], meta["direction"]), []).append(frame)
        for (key, side), frames in sets.items():
            frame = pd.concat(frames, ignore_index=True)
            rows = aggregate(frame, tuple(out), len(y))
            scores.extend(dict(**base, incumbent=key, direction=side, **res) for res in rows)
        print(task.dataset, len(scores), flush=True)
    data = pd.DataFrame(scores)
    compare = reconcile(data, results/"miss_numeric")
    fits = pd.DataFrame(designs)
    curve, areas = summarize(pd.DataFrame(paths), fits)
    dest = results/"movement_numeric"
    dest.mkdir(exist_ok=True, parents=True)
    for key in BANKS:
        for side in ("high", "low"):
            part = data[(data.incumbent == key) & (data.direction == side)]
            part.to_csv(dest/f"{key}_{side}.csv", index=False, float_format="%.16g")
    grouped = data.groupby(["family", "incumbent", "method"], as_index=False)
    families = grouped.agg(cases=("dataset", "count"), passed=("passed", "mean"),
                           advantage=("advantage", "mean"), beat_half=("beats_half", "mean"),
                           both=("both", "mean"), material=("material", "mean"))
    for key, table in (("families", families), ("areas", areas), ("folds", fits),
                       ("curves", curve), ("comparisons", compare)):
        table.to_csv(dest/f"{key}.csv", index=False, float_format="%.16g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".cache/ird"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    with threadpool_limits(1):
        run(args.root, args.results)
