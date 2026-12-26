"""Read-only consistency check on published aggregates. No ML packages or private data.

Cross-check the headline MAE differences, thresholds, high counts, crossing
counts, comparator coverage, joint pass counts and seals. This is not a full
CSV validator and cannot verify the underlying labels or predictions.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path


QUAKES = {"geofon": 7, "chile": 6, "instance": 5, "stead": 5, "cwa": 5}
PUBLIC = ("beijing", "metro", "news", "turbine")
PANELS = {"earthquake": tuple(QUAKES), "scale": ("geofon", "chile"), "time": PUBLIC, "shuffle": PUBLIC}
BASES = ("mix", "pool", "catExpandedMAE")
CONTROL = {"P248": "quarter", "P274": "P274_crps"}


def require(ok, what):
    if not ok:
        raise ValueError(f"Inconsistent public record: {what}")


def close(a, b):
    # This is only for arithmetic identities. Every pass is tested with zero tolerance.
    require(math.isfinite(a) and math.isfinite(b) and
            math.isclose(a, b, rel_tol=2e-12, abs_tol=2e-12), (a, b))


def indexed(path, *fields):
    out = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = tuple(row[k] for k in fields)
            require(key not in out, (path, key))
            out[key] = row
    return out


def check_seals(root):
    for stage in ("time", "shuffle"):
        folder = root/stage
        target = {t: hashlib.sha256((folder/f"{t}.json").read_bytes()).hexdigest() for t in PUBLIC}
        if stage == "shuffle":
            target["prior"] = hashlib.sha256((root/"time"/"seal.json").read_bytes()).hexdigest()
        require(json.loads((folder/"seal.json").read_text()) == target, (stage, "seal"))


def require_count(row, keys, total):
    counts = [int(row[key]) for key in keys]
    require(min(counts) >= 0 and sum(counts) == total, (keys, counts, total))


def reciprocal(a, b):
    for first, second in (("helped", "harmed"), ("harmed", "helped"), ("unchanged", "unchanged"),
                          ("cross_up", "cross_down"), ("cross_down", "cross_up"), ("changed", "changed")):
        require(int(a[first]) == int(b[second]), ("reciprocal count", first))
    for key in ("delta", "delta_high", "below", "equal", "equal_high"):
        close(float(a[key]), -float(b[key]))


def crossings(row, left, right, total, high):
    up, down, changed = map(int, (row["cross_up"], row["cross_down"], row["changed"]))
    require(min(up, down) >= 0 and up+down <= changed <= total, "crossings")
    # For two sets of positives in a group, up equals |left| minus the
    # size of their intersection. Every integer in this interval is attainable.
    bounds = []
    for k, size in (("hit", high), ("false_alarm", total-high)):
        a, b = int(left[k]), int(right[k])
        bounds.append((max(0, a-b), min(a, size-b), a-b))
    lo, hi, pos = bounds[0]
    lower, upper, neg = bounds[1]
    require(up-down == pos+neg, "net crossings")
    # Below-cutoff crossings and high records with changed error are disjoint.
    remaining = changed-int(row["helped"])-int(row["harmed"])
    require(remaining >= int(float(row["below"]) != 0.), "missing below-cutoff change")
    upper = min(upper, (remaining+neg)//2)
    require(lower <= upper and lo+lower <= up <= hi+upper, "crossings by true group")


def check_contrast(row, left, right, high):
    differences = []
    for suffix in ("", "_high"):
        a, b = [float(v["mae"+suffix]) for v in (left, right)]
        delta = float(row["delta"+suffix])
        require(float(row["mae"+suffix]) == a and float(row["base"+suffix]) == b and b > 0,
                (row["method"], row["reference"], suffix))
        close(b+delta, a)
        close(100*delta/b, float(row["percent"+suffix]))
        differences.append(a-b)
    close(float(right["mae_below"])+float(row["below"]), float(left["mae_below"]))
    require_count(row, ("helped", "harmed", "unchanged"), high)
    improved, worsened = int(row["helped"]), int(row["harmed"])
    effect = float(row["delta_high"])
    if not improved or not worsened:
        # A nonempty collection of strictly positive errors has positive sum,
        # and analogously for a strictly negative collection.
        require((effect < 0) == (improved > 0) and (effect > 0) == (worsened > 0),
                "direction of high changes")
    win = differences[0] <= 0 and differences[1] < 0
    require(win == (float(row["delta"]) <= 0 and float(row["delta_high"]) < 0), "sign of difference")
    require(row["paired"] == str(win), "paired pass")
    for field, key in (("survives", "leave"), ("family_pass", "family_upper")):
        lo, hi = float(row[key]), float(row[key+"_high"])
        require(math.isfinite(lo) and math.isfinite(hi), key)
        require(row[field] == str(win and lo <= 0 and hi < 0), field)
    return win, row["survives"] == "True"


def check_task(folder, tag):
    stage = folder.name
    prefix = tag+"_"
    support = indexed(folder/(prefix+"support.csv"), "seconds")
    scores = indexed(folder/(prefix+"scores.csv"), "seconds", "method")
    pairs = indexed(folder/(prefix+"pairs.csv"), "seconds", "method", "reference")
    seconds = ("1", "3", "5") if tag in QUAKES else ("0",)
    require(set(support) == {(s,) for s in seconds}, (stage, tag, "deadlines"))
    for rows in (support, scores, pairs):
        require(all(r["task"] == tag and r["stage"] == stage and r["seconds"] in seconds
                    for r in rows.values()), (stage, tag))
    out = []
    for s in seconds:
        record = support[s,]
        n, h, t = int(record["n"]), int(record["high"]), float(record["threshold"])
        require(0 < h < n and int(record["high_blocks"]) >= 2, (stage, tag, s))
        close(h/n, float(record["prevalence"]))
        if tag in QUAKES:
            require(t == QUAKES[tag], (tag, t))
        methods = {m for duration, m in scores if duration == s}
        size = (28 if tag == "geofon" else 27) if stage == "scale" else (77 if tag in QUAKES else 75)
        require(len(methods) == size and methods.issuperset((*BASES, *CONTROL, *CONTROL.values())), tag)
        total = 0
        for k in (range(5) if tag in QUAKES else (None,)):
            key = tag if k is None else f"{tag}_f{k}_s{s}"
            meta = json.loads((folder/(key+".json")).read_text())
            identity = meta["identity"]
            require(meta["stage"] == stage and meta["key"] == key and identity["task"] == tag
                    and identity["stage"] == stage and identity["threshold"] == t
                    and set(meta["forecast_id"]) == methods, (stage, key))
            if k is not None:
                require(identity["fold"] == k and identity["seconds"] == int(s), key)
            require(type(meta["count"]) is int and 0 < meta["count"] <= n, key)
            total += meta["count"]
        require(total == n, (tag, s, "coverage"))
        for m in methods:
            item = scores[s, m]
            require_count(item, ("hit", "miss"), h)
            require(0 <= int(item["false_alarm"]) <= n-h, (tag, s, m, "false alarm"))
            require(all(float(item[k]) >= 0 for k in ("mae", "mae_high", "mae_below")), m)
            close(float(item["mae"]), (h*float(item["mae_high"])+(n-h)*float(item["mae_below"]))/n)
        expected = {(m, b) for m in methods for b in methods if m != b and (m in CONTROL or b in BASES)}
        require({(m, b) for duration, m, b in pairs if duration == s} == expected, (tag, s, "contrasts"))
        passes = {(m, b): check_contrast(pairs[s, m, b], scores[s, m], scores[s, b], h)
                  for m, b in expected}
        for m, b in expected:
            row = pairs[s, m, b]
            crossings(row, scores[s, m], scores[s, b], n, h)
            if m < b and (b, m) in expected:
                reciprocal(row, pairs[s, b, m])
        for m, control in CONTROL.items():
            baselines = [passes[m, b] for b in BASES]
            out.append((m, *(x[0] for x in baselines), all(x[0] for x in baselines),
                        all(x[1] for x in baselines), passes[m, control][0]))
    return out, len(scores), len(pairs)


def verify(root=Path("results/decision")):
    check_seals(root)
    summary, scores, contrasts = {}, 0, 0
    for stage, tags in PANELS.items():
        rows = []
        for tag in tags:
            task, n, m = check_task(root/stage, tag)
            rows.extend(task)
            scores += n
            contrasts += m
        for name in CONTROL:
            part = [r[1:] for r in rows if r[0] == name]
            summary[stage, name] = (len(part), *(sum(col) for col in zip(*part, strict=True)))
    joint = indexed(root/"tables"/"joint.csv", "method")
    require(set(joint) == {(m,) for m in CONTROL}, "finalists")
    for m in CONTROL:
        q, t = summary["earthquake", m], summary["time", m]
        all_pass, stable = q[4]+t[4] == 19, q[5]+t[5] == 19
        added = q[6] >= 8 and t[6] >= 3
        row = dict(quake=q[4], time=t[4], quake_added=q[6], time_added=t[6], supported=True,
                   every_cell=all_pass, robust=stable, component=added, qualifies=all_pass and stable and added)
        require(all(joint[m,][key] == str(value) for key, value in row.items()), (m, "joint"))
    return summary, scores, contrasts


if __name__ == "__main__":
    results, n_scores, n_pairs = verify()
    columns = ("Cells", "First", "Pool", "Tree", "Joint", "Deletion", "Ablation")
    widths = [len(c) for c in columns]
    print(f"{'Panel':11} Method", *columns)
    for (panel, name), values in results.items():
        print(f"{panel:11} {name:6}", *(str(v).rjust(w) for v, w in zip(values, widths, strict=True)))
    print(f"Checked {n_scores} score rows and {n_pairs} paired comparisons")
