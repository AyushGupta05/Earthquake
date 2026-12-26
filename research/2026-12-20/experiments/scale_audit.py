"""P95. Per-range protection with five, three or fifteen networks."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.bank_report import report
from experiments.boundary_audit import changes
from experiments.compact import keys
from experiments.cost_audit import save
from experiments.coverage_audit import study_sample
from experiments.decision import CUTOFF
from experiments.five_audit import references
from experiments.five_panel import panel
from experiments.fresh_fit import read, token, write
from experiments.ledger import record
from experiments.mixture_audit import verify_split
from experiments.peer import motion
from experiments.progress_audit import endpoints
from experiments.prox_audit import predictor
from experiments.replay import DURATIONS, THRESHOLDS, median
from experiments.replay_identity import file_id
from experiments.scale_fit import CONFIG, calibrate, fixed, forecast, restore
from experiments.scale_risk import diagnostics
from experiments.time_audit import assignments, bank_data, triplet
from experiments.triplet_score import load_results


MAIN = ("P95", "locked", "half", "full")
MOVES = ("quarter", "half", "full", *CONFIG)


def stage_name(tag, scale, n):
    if n not in (3, 5, 15):
        raise ValueError("Unknown number of networks")
    if tag == "ceed_local":
        if n != 15 or scale != "archive":
            raise ValueError("Use corrected 15-network California scores only")
        return "archive"
    mode = "prefix" if scale == "archive" else scale
    return "three-"+mode if n == 3 else mode


def forecasts(root, tag, scale, n):
    stage = stage_name(tag, scale, n)
    if n == 5:
        ctx, points, _, _ = load_results(root, root/"three"/scale/tag, tag, scale)
        refs, _ = references(root, tag, scale, points)
        with np.load(root/"five"/scale/tag/"predictions.npz") as z:
            np.testing.assert_array_equal(z["mix"], refs["mix"])
            refs.update({name: z[name] for name in ("P93", "midpoint", "corrected_midpoint")})
    else:
        ctx, refs, _ = endpoints(root, tag, stage)
    return ctx, refs, refs["pool" if n == 3 else "mix"], refs["P58" if n == 15 else "P69"]


def panels(root, original, tag, scale, n, ctx, refs):
    t = CUTOFF[tag]
    roles, uid = assignments(root, tag, ctx, t, scale)
    if n == 5:
        rid = token(read(root/"three"/scale/tag/"run.json"))
        for role in roles:
            verify_split(ctx, role)
            (m, _, v), meta = panel(root/"five"/scale/tag, rid, role)
            yield role, m, v, meta["sha256"]
        return

    stage = stage_name(tag, scale, n)
    spec, static = study_sample(tag, root, ctx)
    path = root/tag.split("_")[0]
    extra, _ = motion(path, len(static))
    with np.load(path/"meta.npz") as z:
        sites = keys(z["station"], z["family"])
    for role in roles:
        verify_split(ctx, role)
        k, ix = role.testfold, role.panel
        if n == 3:
            (p, _, r, _), held = triplet(root, tag, scale, role)
            old = median(p)
            np.testing.assert_array_equal(median(held[0]), refs["pool"][role.test])
        else:
            (p, _, r, _), held = bank_data(root, tag, role, scale, refs["mix"], refs["eqdgr"], uid)
            old = r
            np.testing.assert_array_equal(held[1], refs["mix"][role.test])
        del held
        op, owner = predictor(root, original, tag, stage, k)
        fresh = []
        for j, d in enumerate(DURATIONS):
            result = op.epochs[d].estimate(p[:, j], r[:, j], static[ix], spec[ix, j],
                           extra[ix, j], sites[ix], op.g, True)
            fresh.append(result["P58"])
        yield role, old, np.column_stack(fresh), owner
        del p, r


def restore_profiles(file, ident, t):
    state = read(file)
    if state["identity"] != ident or state["cutoff"] != t or set(state["profiles"]) != set(CONFIG):
        raise ValueError("Scale profile, label or fold mismatch")
    return {key: restore(obj, key, t) for key, obj in state["profiles"].items()}


def label_reports(path, tag, scale, n, ctx, old, out):
    """Label the mix comparisons, also report against the actual pool at three."""
    extra = {"ledger": [], "alerts": []}
    if n == 3:
        for j, d in enumerate(DURATIONS):
            r = old[:, j]
            for name, z in out.items():
                x = z[:, j]
                facts = dict(catalogue=tag, scale=scale, models=n, method=name,
                             seconds=d, reference="pool")
                if name in MAIN:
                    row = record(tag, name, d, x, r, ctx)
                    row.update(**facts, historical=scale == "archive")
                    extra["ledger"].append(row)
                for cut in (4., float(CUTOFF[tag])):
                    extra["alerts"].append({**facts, **changes(x, r, ctx["y"], cut, cut)})
    for part, rows in extra.items():
        file = path/f"{tag}_{part}.csv"
        # Preserve the previously emitted numbers as text.
        df = pd.read_csv(file, dtype=str, keep_default_na=False)
        df.insert(1, "reference", "mix")
        if rows:
            pool = pd.DataFrame(rows)
            if set(pool.columns) != set(df.columns):
                raise ValueError("Different measurements for the two reference forecasts")
            df = pd.concat([df, pool[df.columns]], ignore_index=True)
        df.to_csv(file, index=False, float_format="%.16g")


def run(root, original, dest, tag, scale, n):
    ctx, refs, old, new = forecasts(root, tag, scale, n)
    t, y = CUTOFF[tag], ctx["y"]
    folder = root/tag/f"scales_{n}_{scale}"
    path = dest/str(n)/scale
    folder.mkdir(parents=True, exist_ok=True)
    facts = dict(catalogue=tag, scale=scale, models=n)
    out = {k: np.full_like(old, np.nan, dtype=float) for k in MOVES}
    counts = np.zeros(old.shape, dtype=np.int16)
    designs, train, costs, intervals = [], [], [], []
    for role, base, candidate, owner in panels(root, original, tag, scale, n, ctx, refs):
        k, ix, te = role.testfold, role.panel, role.test
        for j, seconds in enumerate(DURATIONS):
            ident = dict(**facts, fold=k, seconds=seconds, source=owner)
            states, checks = {}, {}
            for name in CONFIG:
                rule, checks[name], logs = calibrate(base[:, j], candidate[:, j], y[ix],
                                                     role.weights, t, name)
                states[name] = rule.export()
                if name == "P95":
                    train.extend(dict(**facts, fold=k, seconds=seconds, **z) for z in logs)
            file = folder/f"f{k}_{seconds}.json"
            write(file, dict(identity=ident, cutoff=t, profiles=states))
            ops = restore_profiles(file, ident, t)
            sha = file_id(file)
            # The evaluation call has access to one prefix, its two points and no labels.
            r, v = old[te, j], new[te, j]
            values = fixed(r, v, t)
            sample = np.linspace(0, len(te)-1, min(len(te), 12), dtype=int)
            for name, op in ops.items():
                x = forecast(op, r, v, t, name)
                exact = [forecast(op, r[i:i+1], v[i:i+1], t, name)[0] for i in sample]
                gap = float(np.max(abs(x[sample]-exact)))
                if not np.isfinite(gap) or gap > 1.e-12:
                    raise ArithmeticError("Batch and one-prefix decisions disagree")
                values[name] = x
                designs.append(dict(**ident, method=name, **checks[name], single=gap, sha256=sha))
            for name, x in values.items():
                out[name][te, j] = x
            counts[te, j] += 1
        print(tag, scale, n, k, "checked", flush=True)
    if (counts != 1).any() or any(not np.isfinite(z).all() for z in out.values()):
        raise ArithmeticError("Evaluation coverage is incomplete")
    for j, seconds in enumerate(DURATIONS):
        r = old[:, j].astype(float)
        high = y >= t
        for name, forecast_array in out.items():
            x = forecast_array[:, j]
            if (np.any(x < r) or np.any(x > np.maximum(t, r))
                    or np.any(abs(x[high]-y[high]) > abs(r[high]-y[high]))):
                raise ArithmeticError("A supposedly protected label was harmed")
            if name == "locked" and any(np.any((x >= s) != (r >= s)) for s in (3.95, 4., t-.05, t)):
                raise ArithmeticError("A locked boundary was crossed")
        for name, matrix in {**out, "unrestricted": new}.items():
            stats, bins = diagnostics(r, matrix[:, j], y, CONFIG["P95"].knots(t))
            ident = dict(**facts, method=name, seconds=seconds,
                         incumbent="pool" if n == 3 else "mix")
            costs.append(dict(**ident, **stats))
            if name in MAIN or name == "unrestricted":
                intervals.extend(dict(**ident, **z) for z in bins)
    save(folder, "predictions", P95=out["P95"], locked=out["locked"])
    report(tag, scale, ctx, refs, out, dict.fromkeys(out, n), path, MAIN)
    label_reports(path, tag, scale, n, ctx, old, out)
    for stem, rows in (("design", designs), ("train", train), ("costs", costs),
                       ("intervals", intervals)):
        pd.DataFrame(rows).to_csv(path/f"{tag}_{stem}.csv", index=False, float_format="%.16g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=(*THRESHOLDS, "ceed_local"))
    parser.add_argument("--scale", choices=("archive", "pilot", "full"), required=True)
    parser.add_argument("--models", type=int, choices=(5, 3, 15), required=True)
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--original", type=Path, default=Path("results"))
    parser.add_argument("--dest", type=Path, default=Path("results/scales"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        for dataset in args.tags:
            run(args.root, args.original, args.dest, dataset, args.scale, args.models)
