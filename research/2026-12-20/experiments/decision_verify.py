"""Second calculation from raw target columns, fold membership and local predictions."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime
import gzip
from hashlib import sha256
from io import TextIOWrapper
import json
from math import fsum
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import t as student


PUBLIC = Path("results/decision")
PRIVATE = Path(".cache/decision")
TABULAR = ("news", "metro", "turbine", "beijing")
EARTH = {"geofon":7., "chile":6., "instance":5., "stead":5., "cwa":5.}
PRIMARY = {"P248":("mix", "pool", "catExpandedMAE", "quarter"),
           "P274":("mix", "pool", "catExpandedMAE", "P274_crps")}


def digest(file):
    h = sha256()
    with file.open("rb") as stream:
        while data := stream.read(2**20):
            h.update(data)
    return h.hexdigest()


def pin(v):
    return sha256(np.ascontiguousarray(v).tobytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def check_seals():
    for study in ("time", "shuffle"):
        folder = PUBLIC/study
        data = read(folder/"seal.json")
        for task in TABULAR:
            if data[task] != digest(folder/(task+".json")):
                raise ValueError("Study seal mismatch")
        if study == "shuffle" and data["prior"] != digest(PUBLIC/"time"/"seal.json"):
            raise ValueError("Chronological files changed")


def records(task, archive):
    """Read the target and time fields from the original CSV independently of pandas."""
    def items(z, file):
        stream = z.open(file)
        if file.endswith(".gz"):
            stream = gzip.GzipFile(fileobj=stream)
        with TextIOWrapper(stream, encoding="utf-8-sig") as f:
            yield from csv.DictReader(f, skipinitialspace=True)
    with ZipFile(archive) as z:
        if task == "turbine":
            index = 0
            for year in range(2011, 2016):
                for k, row in enumerate(items(z, f"gt_{year}.csv")):
                    yield index, float(row["CO"]), int(year > 2012)+int(year > 2013), year*1000+k//168
                    index += 1
            return
        if task == "news":
            table = {}
            for i, row in enumerate(items(z, "OnlineNewsPopularity/OnlineNewsPopularity.csv")):
                value = (-int(float(row["timedelta"])), i, float(row["shares"]))
                key = row["url"]
                if key not in table or value < table[key]:
                    table[key] = value
            order = sorted({r[0] for r in table.values()})
            cut1, cut2 = order[int(.6*len(order))], order[int(.8*len(order))]
            for day, index, value in sorted(table.values()):
                yield index, value, int(day >= cut1)+int(day >= cut2), day
            return
        seen = set()
        if task == "metro":
            for i, row in enumerate(items(z, "Metro_Interstate_Traffic_Volume.csv.gz")):
                time = datetime.fromisoformat(row["date_time"])
                if time not in seen:
                    seen.add(time)
                    yield i, float(row["traffic_volume"]), int(time.year >= 2016)+int(time.year >= 2017), time
            return
        if task != "beijing":
            raise ValueError("Unexpected archive")
        for i, row in enumerate(items(z, "PRSA_data_2010.1.1-2014.12.31.csv")):
            if row["pm2.5"] in ("", "NA", "NaN"):
                continue
            time = datetime(*(int(row[k]) for k in ("year", "month", "day", "hour")))
            yield i, float(row["pm2.5"]), int(time.year >= 2013)+int(time.year >= 2014), time


def reconstruct(task, rows, stage):
    rows = sorted(rows, key=lambda x:x[3])
    indices = np.array([r[0] for r in rows], int)
    y = np.array([r[1] for r in rows], float)
    role = np.array([r[2] for r in rows], int)
    start, lookup, blocks = {}, {}, []
    for _, _, split, key in rows:
        if isinstance(key, datetime):
            key = key.toordinal()
        if task == "turbine":
            b = key
        else:
            start.setdefault(split, key)
            b = (split, (key-start[split])//7)
        blocks.append(lookup.setdefault(b, len(lookup)))
    g = np.array(blocks)
    if stage == "shuffle":
        sizes = [len(set(g[role == v])) for v in range(3)]
        perm = np.arange(sum(sizes))
        np.random.default_rng(90241).shuffle(perm)
        original = {i:k for k in range(3)
                    for i in perm[sum(sizes[:k]):sum(sizes[:k+1])]}
        role = np.array([original[i] for i in g])
    sample = np.sort(y[role == 0])
    index = (len(sample)-1)*.99
    left = int(index)
    t = sample[left]+(index-left)*(sample[left+1]-sample[left])
    return indices, y, g, role, t


def predictions(stage, key, rows, wanted=None):
    meta = read(PUBLIC/stage/(key+".json"))
    path = PRIVATE/"forecasts"/stage/(key+".npz")
    if (digest(path) != meta["sha256"] or pin(rows) != meta["rows"] or len(rows) != meta["count"]
            or meta["key"] != key or meta["stage"] != stage):
        raise ArithmeticError("Wrong array or rows")
    with np.load(path, allow_pickle=False) as a:
        if set(a.files) != set(meta["forecast_id"]):
            raise ValueError("Missing model")
        for name in a.files:
            if wanted is None or name in wanted:
                v = a[name]
                if pin(v) != meta["forecast_id"][name] or not np.isfinite(v).all() or v.shape != rows.shape:
                    raise ValueError("Invalid predictions")
                yield name, v


def shift(stage, task):
    check_seals()
    archive = PRIVATE/"raw"/(task+".zip")
    meta = read(PUBLIC/stage/(task+".json"))["identity"]
    if digest(archive) != meta["archive"]:
        raise ValueError("Wrong source archive")
    ids, y, blocks, role, cut = reconstruct(task, records(task, archive), stage)
    for j, name in enumerate(("fit", "cal", "test")):
        rows = ids[role == j]
        if pin(rows) != meta[name+"_id"] or len(rows) != meta[name+"_n"]:
            raise ValueError("Role mismatch in independent parsing")
    np.testing.assert_allclose(cut, meta["threshold"], rtol=2.e-14, atol=1.e-14)
    test = role == 2
    np.testing.assert_array_equal(y >= cut, y >= meta["threshold"])
    return y[test], cut, blocks[test], list(predictions(stage, task, ids[test]))


def average(x):
    return fsum(x)/len(x) if len(x) else np.nan


def delete(d, g, family):
    """Compensated total, independent aggregation and direct deletion on each block."""
    if not len(d):
        return np.nan, np.nan, np.nan
    frame = pd.DataFrame({"x":d, "g":g})
    stats = frame.groupby("g", sort=False).x.agg(["sum", "size"])
    n = len(stats)
    if n < 2:
        return np.nan, np.nan, average(d)
    total = fsum(d)
    drop = [(total-s)/(len(d)-m) for s, m in stats.itertuples(index=False, name=None)]
    center = average(drop)
    se = (fsum((a-center)**2 for a in drop)*(1.-1./n))**.5
    equal = average(stats["sum"].to_numpy()/stats["size"].to_numpy())
    return max(drop), total/len(d)+student.isf(.05/family, n-1)*se, equal


def independent(y, t, group, arrays, family):
    wanted = {v for k, vals in PRIMARY.items() for v in (k, *vals)}
    h = y >= t
    metrics, losses = {}, {}
    for name, value in arrays:
        err = np.maximum(y-value, value-y)
        metrics[name] = (average(err), average(err[h]))
        if name in wanted:
            losses[name] = err
    pairs = {}
    for name, refs in PRIMARY.items():
        for ref in refs:
            d = losses[name]-losses[ref]
            delta, high = average(d), average(d[h])
            leave, upper, equal = delete(d, group, family)
            leave_h, upper_h, equal_h = delete(d[h], group[h], family)
            pairs[name, ref] = dict(delta=delta, delta_high=high, leave=leave, leave_high=leave_h,
                                    family_upper=upper, family_upper_high=upper_h,
                                    equal=equal, equal_high=equal_h, passed=delta <= 0. and high < 0.)
    return metrics, pairs


def reconcile(stage, task, sec, y, t, group, moments, pairs):
    def frame(suffix):
        v = pd.read_csv(PUBLIC/stage/f"{task}_{suffix}.csv", float_precision="round_trip")
        return v[v.seconds == sec]
    support = frame("support").iloc[0]
    high = y >= t
    if (support.n != len(y) or support.high != high.sum() or support.blocks != len(set(group))
            or support.high_blocks != len(set(group[high]))):
        raise ArithmeticError("Support disagreement")
    main = frame("scores").set_index("method", verify_integrity=True)
    checks = frame("pairs").set_index(["method", "reference"], verify_integrity=True)
    if set(moments) != set(main.index):
        raise ArithmeticError("Incomplete list of methods")
    errors = defaultdict(list)
    def record(field, first, second):
        np.testing.assert_allclose(first, second, rtol=1.e-10, atol=1.e-10, equal_nan=True)
        if np.isfinite(first):
            errors[field].append(abs(first-second))
    for k, (all_mae, high_mae) in moments.items():
        record("mae", all_mae, main.at[k, "mae"])
        record("mae_high", high_mae, main.at[k, "mae_high"])
    for key, row in pairs.items():
        for field, left in row.items():
            if field == "passed":
                if bool(left) != bool(checks.at[key, "paired"]):
                    raise ArithmeticError("Primary pass sign changed")
            else:
                record(field, left, checks.at[key, field])
    return dict(stage=stage, task=task, seconds=sec, records=len(y), high=int(high.sum()),
                methods=len(moments), comparisons=len(pairs), changed=0,
                **{k+"_error":max(v) for k, v in errors.items()})


def verify_shift():
    rows = []
    for stage in ("time", "shuffle"):
        for task in TABULAR:
            y, t, g, arrays = shift(stage, task)
            check = independent(y, t, g, arrays, 8)
            rows.append(reconcile(stage, task, 0, y, t, g, *check))
    return rows


def verify_earth(task):
    with np.load(Path(".cache")/task/"meta.npz", allow_pickle=False) as m:
        y, fold, group = m["mag"].astype(float), m["fold"], m["cluster"]
    t = EARTH[task]
    rows = []
    for sec in (1, 3, 5):
        arrays = {}
        for k in range(5):
            ix = np.where(fold == k)[0]
            for name, v in predictions("earthquake", f"{task}_f{k}_s{sec}", ix):
                if name not in arrays:
                    arrays[name] = np.full(len(y), np.nan)
                arrays[name][ix] = v
        if not all(np.isfinite(a).all() for a in arrays.values()):
            raise ArithmeticError("Partial earthquake coverage")
        check = independent(y, t, group, arrays.items(), 30)
        rows.append(reconcile("earthquake", task, sec, y, t, group, *check))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=("shift", *EARTH))
    args = parser.parse_args()
    destination = PUBLIC/"verification"
    destination.mkdir(parents=True, exist_ok=True)
    for tag in args.tags:
        data = verify_shift() if tag == "shift" else verify_earth(tag)
        pd.DataFrame(data).to_csv(destination/(tag+".csv"), index=False, float_format="%.17g")
        print(tag, len(data), "cells match", flush=True)
