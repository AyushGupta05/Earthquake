"""Aggregate the pre-score slope diagnostics over fit, readout and test roles.

Reads the metadata of the frozen fallback only. No target or prediction arrays
are read. This diagnostic does not select models or change the decision.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

from experiments import wave_public as check

ARMS = ("positive", "signed")


def digest(value):
    raw = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return sha256(raw.encode("ascii")).hexdigest()


def verify_cell(entries, signature, tag, fold, seconds, n_test, n_train):
    heads = {"B_"+k for k in ARMS}
    if seconds == 1:
        heads.update("B_fit_"+k for k in ARMS)
    check.need(set(entries) == heads, "Unexpected B lanes")
    check.need(digest({k: digest(v) for k, v in entries.items()}) == signature,
               "Unsigned or changed metadata")
    for lane, rec in entries.items():
        m = rec["identity"]
        check.need((m["tag"], m["fold"], m["seconds"], m["lane"]) == (tag, fold, seconds, lane),
                   "Mismatched fit identity")
    total = n_train+n_test
    counts = {}
    for arm in ARMS:
        d = entries["B_"+arm]["details"]
        lo, hi, k = d["min_slope"], d["max_slope"], d["negative_slope"]
        check.need(d["n"] == n_train and n_train > 0 and n_test > 0, "Mismatched roles")
        check.need(math.isfinite(lo) and math.isfinite(hi) and -2 <= lo <= hi <= 2,
                   "Out-of-range slope")
        check.need(type(k) is int and 0 <= k <= total and (lo < 0) == (k > 0)
                   and (hi < 0) == (k == total), "Inconsistent negative slope count")
        check.need(arm != "positive" or k == 0, "Unexpected negative positive-arm slope")
        counts[arm] = (total, k, lo, hi)
    return counts


def summarize(seal_b, root=Path("results"), runs=Path(".cache/wave-study-26dec/runs")):
    base = root/"wave"
    path = base/"seal_b.csv"
    check.need(sha256(path.read_bytes()).hexdigest() == seal_b, "Wrong seal")
    check.need(check.fingerprint(check.frozen_files(), root) == check.FROZEN, "Changed roles")
    ledger = check.table(path, ("tag", "fold", "seconds"), check.ALL)
    design = check.table(base/"splits.csv", ("tag", "fold", "budget"),
                         {(t, f, b) for t in check.CUT for f in check.FOLD for b in check.SIZES})
    for tag in check.CUT:
        for sec in check.TIME:
            groups = []
            for f in check.FOLD:
                v = ledger[tag, f, sec]
                check.need(v["route"] == "B", "Unexpected route")
                src = design[tag, f, "full"]
                size = check.count(src, "e_rows")+check.count(src, "p_rows")
                lanes = ["B_"+k for k in ARMS]
                if sec == 1:
                    lanes.extend("B_fit_"+k for k in ARMS)
                folder = runs/tag/f"f{f}_s{sec}"
                entries = {lane: json.loads((folder/lane/"record.json").read_text()) for lane in lanes}
                groups.append(verify_cell(entries, v["signed"], tag, f, sec, check.count(v, "n"), size))
            for arm in ARMS:
                panel = [g[arm] for g in groups]
                yield dict(tag=tag, seconds=sec, arm=arm, folds=len(groups),
                           all_role_entries=sum(t[0] for t in panel),
                           negative=sum(t[1] for t in panel),
                           folds_with_negatives=sum(t[1] > 0 for t in panel),
                           minimum=min(t[2] for t in panel), maximum=max(t[3] for t in panel))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seal-b", required=True)
    p.add_argument("--runs", type=Path, default=Path(".cache/wave-study-26dec/runs"))
    p.add_argument("--root", type=Path, default=Path("results"))
    lines = list(summarize(**vars(p.parse_args())))
    out = csv.DictWriter(sys.stdout, fieldnames=list(lines[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(lines)


if __name__ == "__main__":
    main()
