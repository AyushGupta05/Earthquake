"""P104. Hindsight constant at equal high-label risk, plus paired budget controls."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.decision import CUTOFF
from experiments.matched_audit import assemble
from experiments.metrics import event_avg, jackknife
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.scale_audit import forecasts
from experiments.scale_fit import upper

SOURCES = {"P95": "scales", "P98": "scale_coverage", "P101": "continuum", "P103": "allowance"}


def vectors(*args):
    values = [np.asarray(v, dtype=float) for v in args]
    if (values[0].ndim != 1 or not values[0].size or
            any(v.shape != values[0].shape or not np.isfinite(v).all() for v in values)):
        raise ValueError("Require matched finite vectors")
    return values


def best_fraction(r, u, y):
    """An ordinary MAE minimizer along the whole capped segment."""
    r, u, y = vectors(r, u, y)
    if (r > u).any():
        raise ValueError("Expected upward adjustments")
    idx = u > r
    if not idx.any():
        return 0.
    w = u[idx]-r[idx]
    fraction = (np.clip(y[idx], r[idx], u[idx])-r[idx])/w
    order = np.argsort(fraction)
    cumulative = np.cumsum(w[order])
    return float(fraction[order[np.searchsorted(cumulative, .5*cumulative[-1])]])


def oracle(r, u, y, t, candidates):
    """A fixed blend can match high MAE iff it uses at least the reported share."""
    r, u, y = vectors(r, u, y)
    high = y >= t
    if (not np.isfinite(t) or not high.any() or (u > np.maximum(r, t)).any()
            or not candidates):
        raise ValueError("Need high observations, nonovershooting cap and candidates")
    optimum = best_fraction(r, u, y)
    available = (u[high]-r[high]).sum()
    for method, point in candidates.items():
        x, _ = vectors(point, r)
        if (x < r).any() or (x > u).any():
            raise ValueError("Candidate outside its protected interval")
        spent = (x[high]-r[high]).sum()
        share = float(spent/available) if available else 0.
        alpha = max(optimum, share)
        blend = np.clip(r+alpha*(u-r), r, u)
        delta = abs(x-y)-abs(blend-y)
        gap = float(delta.mean())
        if abs(delta[high].mean()-(alpha*available-spent)/high.sum()) > 1.e-12:
            raise ArithmeticError("High-label movement identity failed")
        yield dict(method=method, optimal=optimum, required=share, chosen=alpha,
                   capacity=available/high.sum(), saving=spent/high.sum(), signed_gap=gap,
                   high_gap=delta[high].mean(), advantage=gap < -1.e-12, tie=abs(gap) <= 1.e-12)


def stats(delta, seq, event):
    info = jackknife(delta, seq)
    return dict(mean=delta.mean(), event=event_avg(delta, event), se=info["se"],
                family=info["upper_family"], leave=info["leave_max"])


def paired(ctx, candidates, refs):
    y, high, seq, ev = (ctx[k] for k in ("y", "high", "seq", "ev"))
    if (not candidates or not refs or set(candidates) & set(refs)
            or high.dtype != np.dtype(bool) or not high.any()):
        raise ValueError("Require nonempty distinct methods and controls and a high subset")
    vectors(y, high, seq, ev, *candidates.values(), *refs.values())
    error = {name: abs(x.astype(float)-y) for name, x in refs.items()}
    for method, x in candidates.items():
        loss = abs(x.astype(float)-y)
        for ref, base in error.items():
            delta = loss-base
            a = stats(delta, seq, ev)
            b = stats(delta[high], seq[high], ev[high])
            yield dict(method=method, reference=ref, rows=len(y), high=int(high.sum()),
                       point_pass=a["mean"] <= 0. and b["mean"] < 0.,
                       event_pass=a["event"] <= 0. and b["event"] < 0.,
                       family_pass=a["family"] <= 0. and b["family"] < 0.,
                       **{"all_"+k: v for k, v in a.items()}, **{"high_"+k: v for k, v in b.items()})


def check(folder, tag, scale, n, table):
    for name, stem in SOURCES.items():
        path = folder/stem/str(n)/scale/f"{tag}_controls.csv"
        data = pd.read_csv(path)
        for label, kind in ((name, name), (name+"_locked", "locked")):
            saved = data[(data.reference == "mix") & (data.method == kind)].sort_values("seconds")
            now = table[(table.reference == "mix") & (table.method == label)].sort_values("seconds")
            if (saved.seconds.tolist() != list(DURATIONS) or now.seconds.tolist() != list(DURATIONS)
                    or not (saved.catalogue == tag).all() or not (saved.scale == scale).all()
                    or not (saved.models == n).all()):
                raise ValueError("Reconciliation requires three matching original scores")
            np.testing.assert_allclose(now[["all_mean", "high_mean"]].values,
                                       saved[["d_MAE", "d_tail"]].values, atol=1.e-12, rtol=0.)
            np.testing.assert_array_equal(now.point_pass.values, saved.point_pass.values)


def run(root, results, tag, scale, n):
    if n not in (5, 15):
        raise ValueError("Use the five- or fifteen-network comparison")
    ctx, refs, r, v = forecasts(root, tag, scale, n)
    t = CUTOFF[tag]
    np.testing.assert_array_equal(ctx["high"], ctx["y"] >= t)
    controls = {"mix": r}
    if n == 5:
        other, original, active, _ = assemble(root, tag, scale)
        for key in ("y", "high", "ev", "seq", "fold"):
            np.testing.assert_array_equal(ctx[key], other[key])
        np.testing.assert_array_equal(r, original["mix"])
        np.testing.assert_array_equal(v, original["P69"])
        controls["corrected_midpoint"] = refs["corrected_midpoint"]
        for key in ("ABCDE",) if scale == "archive" else ("ABCDE", "ABCFG"):
            for suffix in ("", "_pool", "_mean"):
                controls[key+suffix] = active[key+suffix]
    else:
        controls.update(pool=refs["pool"], P58=refs["P58"])
        if scale != "archive" or "free15" in refs:
            controls.update(free15=refs["free15"])
    choices = {True: {}, False: {}}
    for method, stem in SOURCES.items():
        with np.load(root/tag/f"{stem}_{n}_{scale}"/"predictions.npz") as data:
            choices[False][method] = data[method]
            choices[True][method+"_locked"] = data["locked"]
    if any(z.shape != (len(ctx["y"]), len(DURATIONS)) for z in
           (*controls.values(), *choices[True].values(), *choices[False].values(), v)):
        raise ValueError("Unequal populations or deadlines")
    decisions, audit = [], []
    for j, d in enumerate(DURATIONS):
        ident = dict(catalogue=tag, scale=scale, models=n, seconds=d)
        a, b = r[:, j].astype(float), v[:, j].astype(float)
        to_test = {}
        fixed = {}
        for locked, group in choices.items():
            u = upper(a, b, t, locked)
            columns = {key: z[:, j] for key, z in group.items()}
            if not locked:
                fixed = dict(full=u, half=a+.5*(u-a))
            to_test.update(columns)
            audit.extend({**ident, **row} for row in oracle(a, u, ctx["y"], t, columns))
        rivals = {k: z[:, j] for k, z in controls.items()}
        decisions.extend({**ident, **row} for row in paired(ctx, to_test, {**rivals, **fixed}))
        decisions.extend({**ident, **row} for row in paired(ctx, fixed, rivals))
    table = pd.DataFrame(decisions)
    check(results, tag, scale, n, table)
    dest = results/"fractions"/str(n)/scale
    dest.mkdir(exist_ok=True, parents=True)
    for name, data in (("oracle", pd.DataFrame(audit)), ("paired", table)):
        data.to_csv(dest/f"{tag}_{name}.csv", index=False, float_format="%.16g")
    print(tag, n, scale, "checked", len(table), len(audit), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=tuple(THRESHOLDS))
    parser.add_argument("--scale", choices=("archive", "pilot", "full"), required=True)
    parser.add_argument("--models", type=int, choices=(5, 15), required=True)
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    with threadpool_limits(1):
        for catalogue in args.tags:
            run(args.root, args.results, catalogue, args.scale, args.models)
