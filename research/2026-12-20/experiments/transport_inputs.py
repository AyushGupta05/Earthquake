"""P260. Preserve the roles of the prior fit while exposing its calibration decisions."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments import grid_projection as gp, pool_projection as pp, refit_grid as gr
from experiments import regret_replay as rr, shortfall_replay as sr, yardstick_audit as audit
from experiments.cost_audit import save
from experiments.exchange_policy import view
from experiments.label_panels import read_panel
from experiments.landmark import block_split
from experiments.local_direction import scale_grid
from experiments.metrics import metadata
from experiments.ordered_pool import readout
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.replay_identity import file_id


PINS = Path("results/transport_inputs")
NAMES = ("mix", "pool", "ordinary", "high", "quarter", "prior")
SOURCES = {"ordinary":("shortfall_risk", "P241_ordinary"),
           "high":("pool_projection", "P246_plain")}
BETA = [f"beta_{i}" for i in range(12)]


def discrepancy(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.shape != y.shape or not x.size or not np.isfinite([x, y]).all():
        raise ValueError("Unmatched forecasts or invalid check")
    err = float(np.max(abs(x-y)))
    if err > 1.e-9:
        raise ArithmeticError(f"Decision reconstruction discrepancy {err:.12g}")
    return err


@dataclass(frozen=True)
class Rule:
    grid: float
    scale: float
    beta: np.ndarray

    def reports(self, mix, pool, ordinary, high):
        q, m, h = gp.points(pool, ordinary, high, .25, self.grid)
        prior = pp.value(q, m, h, self.scale, self.beta)
        return dict(mix=mix, pool=pool, ordinary=ordinary, high=high, quarter=q, prior=prior)


def gains(y, t, w, ref, a):
    diff = abs(ref-y)-abs(a-y)
    return [np.average(diff, weights=w), np.average(diff*(y >= t), weights=w)]


def reference(root, tag, scale):
    panel = read_panel(tag, scale, root)
    values = {k:panel.points[k] for k in ("mix", "pool")}
    values.update(quarter=panel.points[gp.CHECK], prior=panel.points[gp.PRIMARY])
    for name, (folder, field) in SOURCES.items():
        with np.load(root/folder/scale/tag/"predictions.npz") as z:
            values[name] = z[field].astype(float)
    if any(v.shape != (len(panel.y), 3) or not np.isfinite(v).all() for v in values.values()):
        raise ValueError("Incomplete stored forecasts")
    return panel, values


def tables(tag, scale):
    def load(folder, name="decisions"):
        p = Path("results")/folder/scale/f"{tag}_{name}.csv"
        return pd.read_csv(p, float_precision="round_trip").set_index(
            ["fold", "seconds", "method"], verify_integrity=True)
    return (load(gp.FOLDER), load(gp.FOLDER, "checks"),
            load(SOURCES["ordinary"][0]), load(SOURCES["high"][0]))


def verify_cal(tag, role, j, panel, signals, y, seq, prior):
    """Only outcomes on the calibration indices enter this routine."""
    k, ix, d, t = role.testfold, role.panel, DURATIONS[j], THRESHOLDS[tag]
    if len(y) != len(ix) or len(seq) != len(ix):
        raise ValueError("Subset the calibration sequences and outcomes first")
    b = audit.prepare(tag, panel, signals, ix, j, slice(None))
    x = view(b, t, signals[0][ix], signals[1][ix, j])["P15"]
    f = b.dist
    ref, pool, y, w = (f.vector(z) for z in (b.simple["mix"], b.simple["pool"], y, role.weights))
    split = block_split(seq)
    _, shift = sr.calibration(f, x, y, t, w, split)
    law, q = sr.menu(f, ref, pool, t, shift, "plain")
    menu = pp.swap(q)
    plan = rr.select(gr.gains(law, menu, y, t, w, seq, split)["main"])
    decisions, checks, ordinary, high = prior
    prev = decisions.loc[k, d, gp.PRIMARY]
    expected = [prev["first"], prev["second"], prev["share"]]
    eplan = discrepancy(plan, expected)
    grid = scale_grid(y)
    counts = [len(ix), int((y >= t).sum()), len(np.unique(seq))]
    np.testing.assert_array_equal(counts+[grid],
                                  prev[["n", "labels_high", "sequences", "grid"]].to_numpy())
    log = checks.loc[k, d, gp.PRIMARY]
    rule = Rule(grid, float(log["scale_loss"]), log[BETA].to_numpy(float))
    out = rule.reports(ref, pool, menu[:, 2], readout(menu, pool, plan))
    discrepancy([0. if not grid else 1./grid, max(.0001, np.average(abs(out["quarter"]-y), weights=w))],
                [log["resolution"], rule.scale])
    errors = {}
    for key, table, field, anchor, prefix in [
            ("ordinary", ordinary, "P241_ordinary", ref, ""),
            ("high", high, "P246_plain", pool, "pool_"),
            ("high", decisions, "P248_plain", pool, ""),
            ("quarter", decisions, gp.CHECK, pool, ""),
            ("prior", decisions, gp.PRIMARY, pool, "")]:
        row = table.loc[k, d, field]
        target = row[[prefix+"gain", prefix+"high_gain"]].to_numpy(float)
        errors[field] = discrepancy(gains(y, t, w, anchor, out[key]), target)
    return out, rule, dict(plan_error=eplan, gain_error=max(errors.values()))


def verify_issued(rule, values, te, j):
    given = {k:v[te, j] for k, v in values.items()}
    new = rule.reports(*(given[k] for k in NAMES[:4]))
    return {k+"_error":discrepancy(new[k], given[k]) for k in ("quarter", "prior")}


def check_roles(ix, te, fold, group, event, k, w):
    ix, te, w = map(np.asarray, (ix, te, w))
    for v in (ix, te):
        if (v.ndim != 1 or v.dtype.kind not in "iu" or not len(v) or v.min() < 0
                or v.max() >= len(fold) or len(np.unique(v)) != len(v)):
            raise ValueError("Expected distinct valid row indices")
    if (k not in range(5) or np.any(fold[ix] == k)
            or not np.array_equal(np.sort(te), np.flatnonzero(fold == k))
            or any(np.intersect1d(z[ix], z[te]).size for z in (group, event))
            or w.shape != ix.shape or not np.isfinite(w).all() or np.any(w <= 0.)):
        raise ValueError("Incorrect calibration or held-out roles")


def run(root, tag, scale):
    target, saved = reference(root, tag, scale)
    prior = tables(tag, scale)
    ctx, refs, y, seq, signals, roles = audit.source(root, tag, scale)
    for v, x in ((target.event, ctx["ev"]), (target.y, y), (target.group, seq),
                 (saved["pool"], refs["pool"]), (saved["mix"], refs["mix"])):
        np.testing.assert_array_equal(v, x)
    folder = root/"transport_inputs"/scale/tag
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    seen = np.zeros(len(y), int)
    for role, te, panel, test in roles:
        k, ix = role.testfold, role.panel
        np.testing.assert_array_equal(te, role.test)
        check_roles(ix, te, ctx["fold"], seq, ctx["ev"], k, role.weights)
        np.testing.assert_array_equal(test[1], saved["mix"][te])
        seen[te] += 1
        for j, sec in enumerate(DURATIONS):
            cal, rule, checks = verify_cal(tag, role, j, panel, signals, y[ix], seq[ix], prior)
            issue = verify_issued(rule, saved, te, j)
            key = f"f{k}_s{sec}"
            save(folder, key, ix=ix, w=role.weights, grid=rule.grid, **cal)
            digest = file_id(folder/(key+".npz"))
            rows.append(dict(catalogue=tag, scale=scale, fold=k, seconds=sec, calibration=len(ix),
                             issued=len(te), grid=rule.grid, sha256=digest, **checks, **issue))
            print(tag, scale, k, sec, checks, issue, flush=True)
    np.testing.assert_array_equal(seen, np.ones(len(y), int))
    if len(rows) != 15 or len({(v["fold"], v["seconds"]) for v in rows}) != 15:
        raise ArithmeticError("Incomplete verification")
    dest = PINS/scale
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(dest/f"{tag}.csv", index=False, float_format="%.17g")


def studies(root, tag, scale):
    """Return arrays for issuing predictions separately from evaluation labels."""
    target, saved = reference(root, tag, scale)
    _, fold, _, _ = metadata(root/tag, tag)
    folder = root/"transport_inputs"/scale/tag
    pins = pd.read_csv(PINS/scale/f"{tag}.csv").set_index(["fold", "seconds"], verify_integrity=True)

    def batches():
        for k in range(5):
            te = np.flatnonzero(fold == k)
            for j, sec in enumerate(DURATIONS):
                p = folder/f"f{k}_s{sec}.npz"
                row = pins.loc[k, sec]
                if (row["catalogue"] != tag or row["scale"] != scale or row["issued"] != len(te)
                        or row["sha256"] != file_id(p)):
                    raise ValueError("Unrecognized calibration records")
                with np.load(p) as z:
                    ix, w, grid = z["ix"], z["w"], float(z["grid"])
                    cal = {v:z[v] for v in NAMES}
                check_roles(ix, te, fold, target.group, target.event, k, w)
                if (row["grid"] != grid or scale_grid(target.y[ix]) != grid
                        or row["calibration"] != len(ix)):
                    raise ValueError("Different calibration sample")
                test = {v:saved[v][te, j] for v in NAMES}
                yield k, j, ix, te, w, grid, cal, test
    return target, batches()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=tuple(THRESHOLDS))
    parser.add_argument("--scale", choices=("pilot", "archive", "full"), required=True)
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for catalogue in args.tags:
            run(args.root, catalogue, args.scale)
