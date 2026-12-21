"""P101. Universal scale protection on the original five and fifteen network panels."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.bank_report import report
from experiments.continuum import Profile, train
from experiments.continuum_check import diagnose
from experiments.cost_audit import save
from experiments.decision import CUTOFF
from experiments.fresh_fit import read, write
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.replay_identity import file_id
from experiments.scale_audit import forecasts, panels
from experiments.scale_fit import fixed, upper


SETTINGS = {
    "P101": (2., .05, "all"), "locked": (2., .05, "all"),
    "row": (2., .05, "row"), "ends": (2., .05, "endpoints"),
    "free": (2., 0., "all"), "charge": (2., .1, "all"),
    "stable": (1., .05, "all"), "responsive": (8., .05, "all"),
}
MAIN = ("P101", "locked", "P95", "P98", "half")
ORDER = (("P101", "ends"), ("ends", "row"), ("charge", "P101"), ("P101", "free"),
         ("stable", "P101"), ("P101", "responsive"))


def check_order(outputs):
    for less, more in ORDER:
        if np.any(outputs[less] > outputs[more]+1.e-9):
            raise ArithmeticError("Non-nested decision "+less+" vs "+more)


def fit(r, v, y, weights, sizes, t, key):
    k, eps, kind = SETTINGS[key]
    u = upper(r, v, t, key == "locked")
    op, log = train(r, u, y, weights, sizes, 1., k, eps, kind)
    x = op.predict(r, u)
    checks = diagnose(r, x, y, weights, sizes, eps, kind)
    if checks["visible"] or checks["adverse_integral"] > 1.e-10:
        raise ArithmeticError("Non-negligible violation in calibration")
    info = dict(**log, **checks, sensitivity=k, eps=eps, protection=kind,
                moved=int((x > r).sum()), distance=np.sum(weights*(x-r))/np.sum(weights))
    return op, x, info


def restore(path, fields):
    obj = read(path)
    if obj["id"] != fields or set(obj["profiles"]) != set(SETTINGS):
        raise ValueError("Wrong panel, model budget, fold or time")
    profiles = {key: Profile.restore(val) for key, val in obj["profiles"].items()}
    if any((p.cap, p.lipschitz) != (1., SETTINGS[key][0]) for key, p in profiles.items()):
        raise ValueError("Changed method")
    return profiles


def run(root, original, dest, tag, scale, n):
    if n not in (5, 15):
        raise ValueError("Use a budget with the free mixture as incumbent")
    ctx, refs, r, v = forecasts(root, tag, scale, n)
    t, y, sizes = CUTOFF[tag], ctx["y"], ctx["n"]
    folder = root/tag/f"continuum_{n}_{scale}"
    folder.mkdir(exist_ok=True)
    outputs = {key: np.full_like(r, np.nan, dtype=float) for key in (*SETTINGS, "half")}
    for name, key in (("scales", "P95"), ("scale_coverage", "P98")):
        with np.load(root/tag/f"{name}_{n}_{scale}"/"predictions.npz") as z:
            outputs[key] = z[key]
    facts = dict(catalogue=tag, scale=scale, models=n)
    design = []
    seen = np.zeros(r.shape, int)
    for role, first, second, owner in panels(root, original, tag, scale, n, ctx, refs):
        ix, k, te = role.panel, role.testfold, role.test
        for j, seconds in enumerate(DURATIONS):
            ident = dict(**facts, fold=k, seconds=seconds, source=owner)
            profiles, info, cal = {}, {}, {}
            for key in SETTINGS:
                op, cal[key], info[key] = fit(first[:, j], second[:, j], y[ix], role.weights,
                                               sizes[ix], t, key)
                profiles[key] = op.export()
            check_order(cal)
            file = folder/f"f{k}_{seconds}.json"
            write(file, dict(id=ident, profiles=profiles))
            digest = file_id(file)
            a, b = r[te, j], v[te, j]
            outputs["half"][te, j] = fixed(a, b, t)["half"]
            sample = np.linspace(0, len(te)-1, min(9, len(te)), dtype=int)
            for key, policy in restore(file, ident).items():
                u = upper(a, b, t, key == "locked")
                x = policy.predict(a, u)
                single = [policy.predict(a[i:i+1], u[i:i+1])[0] for i in sample]
                np.testing.assert_array_equal(x[sample], single)
                np.testing.assert_array_equal(cal[key], policy.predict(
                    first[:, j], upper(first[:, j], second[:, j], t, key == "locked")))
                outputs[key][te, j] = x
                design.append(dict(**ident, method=key, **info[key], sha256=digest))
            seen[te, j] += 1
        print(tag, scale, n, k, "checked", flush=True)
    if (seen != 1).any():
        raise ArithmeticError("Record coverage")
    check_order(outputs)
    for key, x in outputs.items():
        if (x.shape != r.shape or not np.isfinite(x).all() or np.any(x < r)
                or np.any(x > np.maximum(r, t))):
            raise ArithmeticError("High-label protection failed")
        if key == "locked" and any(((x >= s) != (r >= s)).any() for s in (3.95, 4., t-.05, t)):
            raise ArithmeticError("Decision boundary changed")
    test = []
    weights = np.ones(len(y))
    for j, d in enumerate(DURATIONS):
        for key in MAIN:
            row = diagnose(r[:, j], outputs[key][:, j], y, weights, sizes)
            test.append(dict(**facts, seconds=d, method=key, **row))
    save(folder, "predictions", P101=outputs["P101"], locked=outputs["locked"])
    path = dest/str(n)/scale
    report(tag, scale, ctx, refs, outputs, dict.fromkeys(outputs, n), path, MAIN)
    for part, rows in (("design", design), ("costs", test)):
        pd.DataFrame(rows).to_csv(path/f"{tag}_{part}.csv", index=False, float_format="%.16g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=(*THRESHOLDS, "ceed_local"))
    parser.add_argument("--scale", choices=("archive", "pilot", "full"), required=True)
    parser.add_argument("--models", choices=(5, 15), type=int, required=True)
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--original", type=Path, default=Path("results"))
    parser.add_argument("--dest", type=Path, default=Path("results/continuum"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        for catalogue in args.tags:
            run(args.root, args.original, args.dest, catalogue, args.scale, args.models)
