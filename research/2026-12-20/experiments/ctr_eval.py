"""P168–169. Apply the existing engines and compare on the OpenML panel."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from experiments import edge_numeric as edge, excess_numeric as excess
from experiments import exchange_numeric as base
from experiments.ctr_sources import ROOT, roster


PRIMARY = "P153_quarter"
BASELINES = ("P145_observed", "posterior", "P145", "P153_half", "P153_constant")
SENSITIVE = ("Moneyball", "sarcos", "video_transcoding")
COMMON = {"P145", "P145_crossed", "P145_half", "P145_observed", "P145_single",
          "posterior", "reference", "pool", "homogeneous"}
METRICS = ("pairs_high", "pairs", "mse", "mse_high", "mae", "tail_mae")
KEYS = base.TASK + base.CONDITIONS + ["method"]
OPTIONS = {"pair": edge, "simulated": excess}


def evaluate(name, root):
    """Keep only task-level estimates for combining the two original evaluators."""
    prior = monotonic()
    rows = []
    for row in roster(root):
        scores, _ = OPTIONS[name].run(row, root)
        summary = edge.aggregate(scores).drop(columns="changed")
        rows.append(summary)
        print(name, row.dataset, len(scores), len(summary), round(monotonic()-prior, 1),
              flush=True)
    result = pd.concat(rows, ignore_index=True)
    path = root / (name + ".parquet")
    tmp = path.with_suffix(".part")
    result.to_parquet(tmp, index=False)
    tmp.replace(path)


def combine(a, b):
    common = set(a.method) & set(b.method)
    if common != COMMON:
        raise ValueError("Missing or extra shared estimators")
    both = [f[f.method.isin(common)].set_index(KEYS, verify_integrity=True).sort_index()
            for f in (a, b)]
    pd.testing.assert_frame_equal(*both, check_exact=False, atol=2.e-11, rtol=0.)
    return pd.concat([a, b[~b.method.isin(common)]], ignore_index=True)


def validate(frame, rows):
    """Both orientations of all tasks must be present for every full comparison."""
    wanted = sorted((r.dataset, r.family, direction)
                    for r in rows for direction in ("low", "high"))
    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate estimates")
    all_rows = frame[frame.calibration == "all"]
    if set(frame.calibration) - {"all", "absent"} or set(frame.method) != set(all_rows.method):
        raise ValueError("Unexpected subset")
    by = all_rows.groupby(["budget", "cut", "method"])
    if (set(all_rows.budget) != {"32", "128", "full"} or set(all_rows.cut) != {.95, .99}
            or len(by) != 6 * all_rows.method.nunique()):
        raise ValueError("Incomplete conditions")
    for _, data in by:
        if list(data.set_index(base.TASK).sort_index().index) != wanted:
            raise ValueError("Incomplete orientations")
    primary = all_rows[(all_rows.budget == "32") & (all_rows.cut == .95)]
    if primary[["mae", "tail_mae"]].isna().any().any():
        raise ValueError("A primary orientation lacks high-label support")
    return primary


def summarize(frame):
    """Equal weights across task orientations or families, plus the deletion check."""
    rows = []
    for key, group in frame.groupby(base.CONDITIONS + ["method"]):
        for label, g in (("all", group),
                         ("reduced", group[~group.dataset.isin(SENSITIVE)])):
            if g.empty:
                continue
            field = dict(zip(base.CONDITIONS + ["method"], key))
            record = dict(**field, subset=label, directions=len(g),
                          valid=g.tail_mae.count(), passes=int(g.pass_both.sum()),
                          repeat_valid=int(g.repeat_valid.sum()), both=int(g.repeat_pass.sum()),
                          families=g.family.nunique(), mean_groups=g.cal_groups.mean())
            for m in METRICS + ("d_mae", "d_high", "mean_3911", "mean_4951",
                                "tail_3911", "tail_4951"):
                record[m] = g[m].mean()
                record["family_"+m] = g.groupby("family")[m].mean().mean()
            rows.append(record)
    return pd.DataFrame(rows)


def direct(frame):
    rows = []
    for key, group in frame.groupby(base.CONDITIONS):
        tables = {k: v.set_index(base.TASK).sort_index() for k, v in group.groupby("method")}
        for name in (PRIMARY, "P153", "P164"):
            a = tables[name]
            for ref, b in tables.items():
                pd.testing.assert_index_equal(a.index, b.index)
                valid = a.tail_mae.notna() & b.tail_mae.notna()
                win = (a.mae <= b.mae) & (a.tail_mae < b.tail_mae)
                lose = (a.mae >= b.mae) & (a.tail_mae > b.tail_mae)
                row = dict(**dict(zip(base.CONDITIONS, key)), method=name, reference=ref,
                           wins=int(win.sum()), losses=int(lose.sum()), valid=int(valid.sum()))
                for m in METRICS:
                    delta = a[m] - b[m]
                    row["d_"+m] = delta.mean()
                    row[m+"_n"] = delta.count()
                    row[m+"_wins"] = (delta < 0.).sum()
                    row[m+"_losses"] = (delta > 0.).sum()
                rows.append(row)
    return pd.DataFrame(rows)


def paired(primary, repetitions=19999):
    """One random weight for an entire dataset. Reuse it in each comparison."""
    names = sorted(primary.dataset.unique())
    rng = np.random.default_rng(168)
    weights = rng.integers(len(names), size=(repetitions, len(names)))
    rows, leaves = [], []
    for m in ("pairs_high", "mae", "tail_mae"):
        a = primary.pivot(index=base.TASK, columns="method", values=m)
        delta = a[list(BASELINES)].rsub(a[PRIMARY], axis=0)
        if not np.isfinite(delta.to_numpy()).all():
            raise ValueError("Incomplete primary pairs")
        d = delta.groupby(level="dataset").mean().loc[names]
        if len(d) < 2 or len(delta) != 2*len(d):
            raise ValueError("Need both orientations of each task")
        for ref in BASELINES:
            measurements = d[ref].to_numpy()
            omitted = (measurements.sum()-measurements)/(len(d)-1)
            resampled = measurements[weights].mean(axis=1)
            q = np.quantile(resampled, [.025, .975, .99])
            rows.append(dict(metric=m, reference=ref, method=PRIMARY, n=len(d),
                             wins=(measurements < 0.).sum(), losses=(measurements > 0.).sum(),
                             delta=measurements.mean(), q025=q[0], q975=q[1], q99=q[2],
                             low=omitted.min(), high=omitted.max()))
            leaves.extend(dict(metric=m, reference=ref, dataset=name,
                               delta=measurements[j], without=omitted[j])
                          for j, name in enumerate(names))
    return pd.DataFrame(rows), pd.DataFrame(leaves)


def report(root, dest):
    rows = roster(root)
    combined = combine(*(pd.read_parquet(root / (key+".parquet")) for key in OPTIONS))
    primary = validate(combined, rows)
    check, omitted = paired(primary)
    dest.mkdir(parents=True, exist_ok=True)

    def save(name, data):
        data.to_csv(dest / (name+".csv"), index=False, float_format="%.15g")

    save("primary", check)
    save("deletion", omitted)
    for key, data in combined.groupby(["cut", "budget"]):
        unit = f"{round(100*key[0])}_{key[1]}"
        save("direct_"+unit, direct(data))
        save("means_"+unit, summarize(data))
        for kind, part in data.groupby("calibration"):
            for direction, subset in part.groupby("direction"):
                save(f"tasks_{unit}_{kind}_{direction}", subset)
    print(check.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=(*OPTIONS, "report"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--dest", type=Path, default=Path("results/ctr"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        if args.step == "report":
            report(args.root, args.dest)
        else:
            evaluate(args.step, args.root)
