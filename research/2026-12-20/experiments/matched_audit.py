"""P99. Joint counts and paired estimates against cheaper and cost-matched controls."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.bank_report import report
from experiments.fresh_fit import read, token
from experiments.matched_replay import extra_weights, label, validate
from experiments.matched_rule import configurations, with_deadlines
from experiments.mixture_audit import verify_split
from experiments.paired_profiles import comparisons
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.time_audit import assignments
from experiments.triplet_score import load_results


def assemble(root, tag, scale):
    folder = root/"three"/scale/tag
    ctx, points, _, _ = load_results(root, folder, tag, scale)
    roles, uid = assignments(root, tag, ctx, THRESHOLDS[tag], scale)
    rid = token(read(folder/"run.json"))
    args = SimpleNamespace(scale=scale, fresh=root/"fresh", tag=tag)
    seen = np.zeros(len(ctx["y"]), dtype=int)
    forecasts, details = {}, []
    for role in roles:
        verify_split(ctx, role)
        k = role.testfold
        path = root/"matched"/scale/tag/f"fold{k}"
        extra = extra_weights(args, role, uid)
        identity = label(tag, scale, role, rid, extra)
        out, state = validate(path, identity, role)
        seen[role.test] += 1
        for name, values in out.items():
            if name not in forecasts:
                forecasts[name] = np.full((len(seen), 3), np.nan)
            forecasts[name][role.test] = values
        for name, desc in state["models"].items():
            details.append(dict(catalogue=tag, scale=scale, fold=k, members=name,
                      panel=len(role.panel), test=len(role.test), g=desc["g"],
                      digest=desc["sha256"], forecasts=state["hash"]))
    if (seen != 1).any():
        raise ArithmeticError("Incomplete testing")
    return ctx, points, with_deadlines(forecasts), details


def previous(root, tag, scale, points):
    stage = "three-"+("prefix" if scale == "archive" else scale)
    refs = {k: points[k] for k in ("mix", "pool", "P69", "free_corrected")}
    with np.load(root/tag/("deadline_"+stage)/"predictions.npz") as z:
        np.testing.assert_array_equal(z["mix"], refs["mix"])
        refs["P82"] = z["P82"]
    with np.load(root/"five"/scale/tag/"predictions.npz") as z:
        np.testing.assert_array_equal(z["mix"], refs["mix"])
        for key in ("midpoint", "corrected_midpoint", "P93"):
            refs[key] = z[key]
    for stem, name in (("scales", "P95"), ("scale_coverage", "P98")):
        with np.load(root/tag/f"{stem}_5_{scale}"/"predictions.npz") as z:
            refs[name] = z[name]
            refs[name+"_locked"] = z["locked"]
    if scale != "archive":
        with np.load(root/"fresh"/scale/tag/"forecasts_matched.npz") as z:
            np.testing.assert_allclose(z["mix"], refs["mix"], atol=.01, rtol=0.)
            refs["free15"] = z["free15"]
    return refs


def cross(tag, scale, ctx, scores):
    """Every readout vs every named control, using the same population throughout."""
    shape = (len(ctx["y"]), 3)
    if any(x.shape != shape or not np.isfinite(x).all() for x in scores.values()):
        raise ValueError("Require one prediction per case and deadline")
    y, high = ctx["y"], ctx["high"]
    if not high.any():
        raise ValueError("Missing high-label subset")
    for j, seconds in enumerate(DURATIONS):
        err = {key: abs(value[:, j].astype(float)-y) for key, value in scores.items()}
        for method, a in err.items():
            for reference, b in err.items():
                if method == reference:
                    continue
                delta = a-b
                x, h = float(delta.mean()), float(delta[high].mean())
                yield dict(catalogue=tag, scale=scale, seconds=seconds, method=method,
                           reference=reference, d_MAE=x, d_tail=h, point_pass=x <= 0. and h < 0.)


def run(root, tag, scale, dest):
    ctx, points, fresh, details = assemble(root, tag, scale)
    base = previous(root, tag, scale, points)
    refs = {k: base[k] for k in ("mix", "P69", "corrected_midpoint", "P95", "P98")}
    counts = {k: len(k.split("_")[0]) for k in fresh}
    main = list(configurations(scale))
    report(tag, scale, ctx, refs, fresh, counts, dest, main)
    pd.DataFrame(details).to_csv(dest/f"{tag}_fits.csv", index=False, float_format="%.16g")
    all_points = {**base, **fresh}
    table = pd.DataFrame(cross(tag, scale, ctx, all_points))
    table.to_csv(dest/f"{tag}_all.csv", index=False, float_format="%.16g")
    tested = main+["corrected_midpoint", "P95", "P98"]
    controls = [key+"_pool" for key in main]
    if "ABCFG" in main:
        controls.append("ABCFG")
    values = {k: all_points[k] for k in tested+controls}
    extra = pd.DataFrame(comparisons(tag, ctx, values, tested, controls))
    extra.insert(1, "scale", scale)
    extra.to_csv(dest/f"{tag}_budgets.csv", index=False, float_format="%.16g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", choices=tuple(THRESHOLDS), nargs="+")
    parser.add_argument("--scale", choices=("archive", "pilot", "full"), required=True)
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--dest", type=Path, default=Path("results/matched"))
    args = parser.parse_args()
    with threadpool_limits(1):
        for catalogue in args.tags:
            run(args.root, catalogue, args.scale, args.dest/args.scale)
