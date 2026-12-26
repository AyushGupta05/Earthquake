"""P111. Matched comparisons for all two-free and one-specialist seed assignments."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.bank_report import report
from experiments.fresh_fit import read, token
from experiments.matched_audit import assemble, previous
from experiments.paired_profiles import comparisons
from experiments.paired_seeds import deadlines, existing, names, parent, verify_pairs
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.time_audit import assignments
from experiments.triplet import ORDERS


def collect(root, tag, scale):
    ctx, old, active, _ = assemble(root, tag, scale)
    refs = previous(root, tag, scale, old)
    baseline = {k: refs[k] for k in ("mix", "P69", "pool", "free_corrected", "P82")}
    baseline.update({k: old[k] for k in ("eqdgr", "mixdgr")})
    baseline.update({k: active[k] for k in ("ABCDE", "ABCDE_pool")})
    if scale != "archive":
        baseline.update(free15=refs["free15"], free5=active["ABCFG_pool"],
                        free5_corrected=active["ABCFG"])
    roles, uid = assignments(root, tag, ctx, THRESHOLDS[tag], scale)
    rid = token(read(root/"three"/scale/tag/"run.json"))
    args = SimpleNamespace(scale=scale, fresh=root/"fresh", tag=tag, root=root)
    n = len(ctx["y"])
    seen, values, rows = np.zeros(n, dtype=int), {}, []
    for role in roles:
        k = role.testfold
        folder = root/"seeds"/scale/tag/f"fold{k}"
        points, meta = existing(folder, role, *parent(args, role, uid, rid))
        seen[role.test] += 1
        for name, z in points.items():
            if name not in values:
                values[name] = np.full((n, 3), np.nan)
            values[name][role.test] = z
        for order in ORDERS:
            desc = meta["models"][order]
            rows.append(dict(catalogue=tag, scale=scale, fold=k, method=names(order)[0],
                             panel=len(role.panel), test=len(role.test), g=desc["g"],
                             policy=desc["sha256"], predictions=meta["hash"]))
    if (seen != 1).any():
        raise ValueError("Missing or repeated test case")
    verify_pairs(values, active)
    return ctx, baseline, deadlines(values), rows


def contrasts(tag, scale, ctx, results):
    for order in ORDERS:
        method, pool, mean = names(order)
        refs = [pool, mean, method+"_time", method+"_half"]
        base = {k: results[k] for k in [method, *refs]}
        for row in comparisons(tag, ctx, base, [method], refs):
            yield dict(**row, scale=scale)


def groups(tag, scale, table):
    """Aggregates are counts of joint signs. Do not pool the records across assignments."""
    for label, group in table.groupby(["seconds", "reference"]):
        d, ref = label
        if (d not in DURATIONS or len(group) != 6 or
                set(group.method) != {names(s)[0] for s in ORDERS} or
                not np.isfinite(group[["d_MAE", "d_tail"]]).all().all()):
            raise ValueError("Expected one estimate per seed assignment")
        x, h = group.d_MAE, group.d_tail
        yield dict(catalogue=tag, scale=scale, seconds=d, reference=ref,
                   joint=int(((x <= 0.) & (h < 0.)).sum()), all_safe=int((x <= 0.).sum()),
                   high_better=int((h < 0.).sum()), best_all=x.min(), worst_all=x.max(),
                   best_high=h.min(), worst_high=h.max())


def run(root, tag, scale, dest):
    ctx, refs, points, details = collect(root, tag, scale)
    main = [names(s)[0] for s in ORDERS]
    report(tag, scale, ctx, refs, points, {k: 3 for k in points}, dest, main)
    extra = pd.DataFrame(contrasts(tag, scale, ctx, points))
    extra.to_csv(dest/f"{tag}_within.csv", index=False, float_format="%.16g")
    own = extra.pivot(index=["method", "seconds", "reference"], columns="endpoint",
                      values="delta").reset_index()
    own["reference"] = ["own"+x[len(k):] for k, x in zip(own.method, own.reference)]
    own.rename(columns={"all": "d_MAE", "high": "d_tail"}, inplace=True)
    ctr = pd.read_csv(dest/f"{tag}_controls.csv", float_precision="round_trip")
    data = pd.concat([ctr[ctr.method.isin(main)], own], ignore_index=True)
    summary = pd.DataFrame(groups(tag, scale, data))
    if len(summary) != len(DURATIONS)*(len(refs)+4):
        raise ValueError("Incomplete comparison")
    for key, frame in (("fits", pd.DataFrame(details)), ("seeds", summary)):
        frame.to_csv(dest/f"{tag}_{key}.csv", index=False, float_format="%.16g")
    print(summary[summary.reference.isin(("mix", "own_pool"))].to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", choices=tuple(THRESHOLDS), nargs="+")
    parser.add_argument("--scale", choices=("archive", "pilot", "full"), required=True)
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--dest", type=Path, default=Path("results/seeds"))
    a = parser.parse_args()
    with threadpool_limits(1):
        for tag in a.tags:
            run(a.root, tag, a.scale, a.dest/a.scale)
