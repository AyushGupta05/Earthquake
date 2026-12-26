"""P180. Transfer the unchanged P173 and P178 estimators to the CTR23 inputs."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from experiments import ctr_eval as original, leave_numeric, restart_numeric
from experiments.ctr_sources import ROOT, roster
from experiments.edge_numeric import aggregate
from experiments.exchange_numeric import TASK

ENGINES = {"sequential": restart_numeric, "without": leave_numeric}
PRIMARY = "P177"
REFS = ("P145_observed", "posterior", "P153_constant", "P153_half", "P177_quarter",
        "P153_quarter", "P172", "P172_record", "P172_group", "P177_menu", "P177_product")
SHARED = {
    "sequential": original.COMMON | {"P153", "P153_quarter"},
    "without": original.COMMON | {"P153", "P153_quarter", "P172"},
}


def evaluate(engine, root):
    start = monotonic()
    output = []
    for row in roster(root):
        values, _ = ENGINES[engine].run(row, root)
        frame = aggregate(values).drop(columns="changed")
        output.append(frame)
        print(engine, row.dataset, len(values), len(frame), round(monotonic()-start, 2),
              flush=True)
    path = root / (engine+".parquet")
    tmp = path.with_suffix(".part")
    pd.concat(output, ignore_index=True).to_parquet(tmp, index=False)
    tmp.replace(path)


def same(frame, other, names):
    """Check all values, including NaNs and both repetitions, in overlapping rows."""
    def indexed(x):
        return x[x.method.isin(names)].set_index(original.KEYS, verify_integrity=True).sort_index()
    if not names <= set(frame.method) & set(other.method):
        raise ValueError("Missing common method")
    pd.testing.assert_frame_equal(indexed(frame), indexed(other),
                                  check_exact=False, atol=2.e-11, rtol=0.)


def combine(past, sequential, without):
    data = past
    for key, more in (("sequential", sequential), ("without", without)):
        common = set(data.method) & set(more.method)
        if common != SHARED[key]:
            raise ValueError("Unexpected overlap in "+key)
        same(data, more, common)
        data = pd.concat((data, more[~more.method.isin(common)]), ignore_index=True)

    for endpoint in ("P172", "P177"):
        labels = {endpoint+"_"+name: "P153_"+name for name in ("half", "plugin")}
        same(data, data[data.method.isin(labels)].replace({"method": labels}), set(labels.values()))
    same(data, data[data.method == "P172_quarter"].assign(method="P177_quarter"),
         {"P177_quarter"})
    return data


def contrasts(primary):
    """One signed contrast per task after averaging its two orientations."""
    rows = []
    for metric in ("pairs_high", "mae", "tail_mae"):
        p = primary.pivot(index=TASK, columns="method", values=metric)
        d = p[list(REFS)].rsub(p[PRIMARY], axis=0)
        if not np.isfinite(d.to_numpy()).all():
            raise ValueError("Incomplete primary support")
        if (len(d) < 4 or not (d.groupby(level="dataset").size() == 2).all()
                or set(d.index.get_level_values("direction")) != {"low", "high"}
                or d.reset_index().duplicated(["dataset", "direction"]).any()):
            raise ValueError("Need two orientations per task")
        means = d.groupby(level="dataset").mean()
        for ref, series in means.items():
            omitted = (series.sum()-series)/(len(series)-1)
            rows.extend(dict(method=PRIMARY, metric=metric, reference=ref, dataset=name,
                             difference=value, mean=series.mean(), without=omitted[name])
                        for name, value in series.items())
    return pd.DataFrame(rows)


def report(root, dest):
    data = combine(*(pd.read_parquet(root / (name+".parquet"))
                     for name in ("pair", "sequential", "without")))
    primary = original.validate(data, roster(root))
    leaves = contrasts(primary)
    dest.mkdir(parents=True, exist_ok=True)
    # Per-direction CTR results for the original estimators are already in results/ctr.
    new = data[data.method.str.startswith(("P177", "P172"))]

    def save(name, frame):
        frame.to_csv(dest / (name+".csv"), index=False, float_format="%.15g")

    save("deletions", leaves)
    for (cut, budget), group in data.groupby(["cut", "budget"]):
        unit = f"{round(100*cut)}_{budget}"
        save("means_"+unit, original.summarize(group))
        save("direct_"+unit, leave_numeric.direct(group))
    for (cut, budget, direction), group in new.groupby(["cut", "budget", "direction"]):
        part = f"{round(100*cut)}_{budget}_{direction}"
        save("tasks_"+part, group)
    print(leaves.groupby(["metric", "reference"]).agg(
        delta=("difference", "mean"), low=("without", "min"), high=("without", "max")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=(*ENGINES, "report"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--dest", type=Path, default=Path("results/ctr_transfer"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        if args.step == "report":
            report(args.root, args.dest)
        else:
            evaluate(args.step, args.root)
