"""Repeated source training, fixed California targets. No independence across fits."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

PERIODS = ("transfer", "forward")
REGIONS = ("nc", "sc")
SECONDS = (1, 3, 5)
REFS = ("mix", "free15", "pool", "eqdgr")
TESTS = {
    "temporal": ("P49", "P58", "P58_anchor", "P58_tilt", "P58_half",
                 "P58_nosite", "P58_cap", "pool", "eqdgr"),
    "protected": ("P95", "P98", "P101", "P103", "P108", "cap25", "cap25_half"),
    "deadline": ("P78", "P82", "midpoint", "mix_side", "mix_safe", "pool_side", "pool_safe"),
    "retained_transfer": ("P122",),
    "bag_transfer/6": ("P127",),
    "bag_transfer/15": ("P127",),
}
COUNTS = [s+"_"+k for s in ("all", "high") for k in ("n", "events", "clusters")]
MEASURES = [s+"_"+k for s in ("all", "high") for k in ("mae", "ref_mae", "d", "event_d")]
KEY = ["period", "region", "threshold", "seconds", "method", "reference"]
FOLDS = tuple(range(5))


def sample(folder, period, region):
    x = pd.read_csv(folder/f"{period}_inputs.csv")
    z = x[(x.region == region) & (x.year == 0)].set_index("threshold", verify_integrity=True)
    return {k: z.loc[k, ["n", "events", "sequences"]].to_numpy(int) for k in (0, 4, 5)}


def verify(frame, fold, region, methods, refs, sizes):
    cols = ["seconds", "threshold", "method", "reference"]
    block = frame.loc[(frame.population == "all") & frame.method.isin(methods)
                      & frame.reference.isin(refs)].copy()
    want = pd.MultiIndex.from_tuples(list(product(SECONDS, (4, 5), methods, refs)), names=cols)
    got = block.set_index(cols, verify_integrity=True).index
    if (not want.sort_values().equals(got.sort_values()) or not block.region.eq(region).all()
            or not block.fold.eq(fold).all()):
        raise ValueError("Incomplete source comparisons or wrong identifiers")
    for t in (4, 5):
        if not np.all(block.loc[block.threshold == t, COUNTS].to_numpy() ==
                      np.r_[sizes[0], sizes[t]]):
            raise ValueError("Destination count mismatch")
    if not np.isfinite(block[MEASURES]).all().all():
        raise ValueError("Unscored full population")
    for s in ("all", "high"):
        v = block[s+"_ref_mae"]
        e = block[s+"_mae"]
        if (v <= 0.).any() or (e < 0.).any():
            raise ValueError("Bad mean error")
        np.testing.assert_allclose(e-v, block[s+"_d"], rtol=0., atol=1.e-10)
    for name, kind in (("point_pass", "_d"), ("event_pass", "_event_d")):
        win = (block["all"+kind] <= 0.) & (block["high"+kind] < 0.)
        if block[name].isna().any() or not (block[name] == win).all():
            raise ValueError("Inconsistent pass indicator")
    return block[cols+["region", "fold"]+COUNTS+MEASURES]


def read(root, period, region, fold, sizes):
    frames = []
    stem = f"{region}_fold{fold}"
    for group, methods in TESTS.items():
        for extra, refs in ((False, ("mix", "pool", "eqdgr")), (True, ("free15",))):
            if group == "temporal":
                name = stem+("_free" if extra else "")+"_controls.csv"
                path = root/group/period/"verified"/name
            else:
                name = f"{period}_{stem}"+("_free" if extra else "_comparison")+".csv"
                path = root/group/period/name
            table = pd.read_csv(path, float_precision="round_trip",
                                dtype={"point_pass": "boolean", "event_pass": "boolean"})
            rows = verify(table, fold, region, methods, refs, sizes)
            if group.startswith("bag_transfer/"):
                rows = rows.assign(method="P127_"+group.split("/")[1])
            frames.append(rows)
    z = pd.concat(frames, ignore_index=True)
    # Each calculation should independently recover identical reference and method risks.
    for keys, suffix in [(["method"], "_mae"), (["reference"], "_ref_mae")]:
        by = z.groupby(["seconds", "threshold"]+keys)[["all"+suffix, "high"+suffix]]
        np.testing.assert_allclose(by.min(), by.max(), rtol=0., atol=1.e-10)
    return z.assign(period=period)


def summarize(frame):
    if (set(frame.fold) != set(FOLDS) or frame.duplicated(KEY+["fold"]).any()
            or not frame.groupby(KEY).size().eq(len(FOLDS)).all()
            or (frame.groupby(KEY)[COUNTS].nunique() != 1).any().any()):
        raise ValueError("Expected five matched training fits per cell")
    z = frame.assign(both=(frame.all_d <= 0.) & (frame.high_d < 0.),
                     overall=frame.all_d <= 0., high=frame.high_d < 0.,
                     events=(frame.all_event_d <= 0.) & (frame.high_event_d < 0.))
    stats = {k: (k, "first") for k in COUNTS}
    stats.update({k+"_wins": (k, "sum") for k in ("both", "overall", "high", "events")})
    for s in ("all", "high"):
        stats.update({s+"_d_"+k: (s+"_d", k) for k in ("mean", "min", "max")})
        stats[s+"_ref"] = (s+"_ref_mae", "mean")
        stats[s+"_event_d"] = (s+"_event_d", "mean")
    a = z.groupby(KEY, as_index=False).agg(**stats)
    a["mean_win"] = (a.all_d_mean <= 0.) & (a.high_d_mean < 0.)
    a["every_fit"] = a.both_wins == len(FOLDS)
    a["event_win"] = (a.all_event_d <= 0.) & (a.high_event_d < 0.)
    for s in ("all", "high"):
        a[s+"_pct"] = 100.*a[s+"_d_mean"]/a[s+"_ref"]
    return a


def run(root):
    tables = []
    for p, r in product(PERIODS, REGIONS):
        counts = sample(root, p, r)
        for k in FOLDS:
            tables.append(read(root, p, r, k, counts))
    scores = summarize(pd.concat(tables, ignore_index=True))
    out = root/"temporal"
    for t, table in scores.groupby("threshold"):
        table.to_csv(out/f"repeated_m{t}.csv", index=False, float_format="%.17g")
    summary = scores.groupby(["threshold", "reference", "method"], as_index=False).agg(
        cells=("mean_win", "size"), all_pct=("all_pct", "mean"), high_pct=("high_pct", "mean"),
        mean_wins=("mean_win", "sum"), robust=("every_fit", "sum"), fits=("both_wins", "sum"),
        high_fits=("high_wins", "sum"), events=("event_win", "sum"),
        event_fits=("events_wins", "sum"), worst_all=("all_d_max", "max"),
        worst_high=("high_d_max", "max"))
    if not summary.cells.eq(12).all() or len(summary) != 2*len(REFS)*sum(map(len, TESTS.values())):
        raise ValueError("Missing panel or duplicate rule")
    summary.to_csv(out/"repeated.csv", index=False, float_format="%.17g")
    print(summary[(summary.threshold == 5) & (summary.reference == "mix")].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    run(parser.parse_args().root)
