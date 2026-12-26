"""Descriptive training and bootstrap-support audits. No model selection or new forecasts."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments import wave_design as wd, wave_features as wf, wave_store as ws
from experiments import wave_heads as wh, wave_seal as seal, wave_support as support
from experiments.replay_identity import file_id


def mix(data, f, s):
    y = data.y[s.train]
    near = (y >= data.threshold-1.) & (y < data.threshold)
    high = y >= data.threshold
    w = s.weights
    _, p, factor = wh.prices(y, w, data.threshold)
    n = len(s.e)
    if not np.isclose(s.weight.sum(), len(s.p)) or not np.isclose(w.sum(), len(y)):
        raise ValueError("Bad sampling normalization")
    row = dict(tag=data.tag, fold=f, budget=s.budget)
    for name, side in (("e", slice(None, n)), ("p", slice(n, None)), ("combined", slice(None))):
        weights = w[side]
        z, u = near[side], high[side]
        seq = data.seq[s.train[side]]
        row[name+"_sequences"] = len(np.unique(seq))
        row[name+"_high_seq"] = len(np.unique(seq[u]))
        row[name+"_rows"] = len(weights)
        row[name+"_near"] = int(z.sum())
        row[name+"_high"] = int(u.sum())
        row[name+"_near_weighted"] = float(weights[z].sum()/weights.sum())
        row[name+"_high_weighted"] = float(weights[u].sum()/weights.sum())
    if not np.isclose(row["combined_high_weighted"], p):
        raise ArithmeticError("Readout exposure mismatch")
    row.update(p_weight_share=float(w[n:].sum()/w.sum()),
               full_tilt_factor=factor if s.budget == "full" else None)
    return row


def delta_mass(g):
    if (len(np.unique(g.rows)) != len(g.rows)
            or not np.array_equal(np.sort(g.rows), np.sort(g.permuted))
            or np.sum(g.counts) != len(g.rows) or (g.counts < 2).any()):
        raise ValueError("Invalid permutation")
    if not len(g.rows):
        return dict(rows=0, changed=0, total_variation=None)
    sizes = np.repeat(g.counts, g.counts)
    left = sizes[np.argsort(g.rows)]
    right = sizes[np.argsort(g.permuted)]
    total = float(np.sum(np.abs(1./left-1./right))/(2*len(g.counts)))
    return dict(rows=len(left), changed=int((left != right).sum()), total_variation=total)


def repeated_panel(data, samples):
    values = {}
    for b in wd.BUDGETS:
        panels = [table[b].p for table in samples]
        all_ids = np.concatenate(panels)
        high = all_ids[data.y[all_ids] >= data.threshold]
        _, freq = np.unique(high, return_counts=True)
        values[b] = dict(appearances=len(all_ids), unique_rows=len(np.unique(all_ids)),
                         high_appearances=len(high), unique_high=len(freq),
                         unique_high_seq=len(np.unique(data.seq[high])),
                         max_high_uses=int(freq.max(initial=0)))
    return values


def fold_support(data, f):
    rows = data.roles[f].test
    seq = data.seq[rows]
    hi = data.y[rows] >= data.threshold
    if not len(seq) or (data.fold[rows] != f).any():
        raise ValueError("Bad reference fold")
    n = len(np.unique(seq))
    return dict(tag=data.tag, fold=f, test=len(rows), high=int(hi.sum()),
                sequences=n, high_sequences=len(np.unique(seq[hi])),
                fixed_rows=len(rows) if n == 1 else 0, fixed_high=int(hi.sum()) if n == 1 else 0)


def exposures(root, dest):
    inventory = {(r["tag"], int(r["fold"]), r["budget"]): r["split"]
                 for r in seal.manifest("splits")}
    assignments = {(r["tag"], int(r["fold"]), r["budget"], r["stage"]): r["assignment"]
                   for r in seal.manifest("pairing")}
    rows, change, repeat, units = [], [], [], []
    for tag in wd.SPLITS:
        data = wd.dataset(root, tag)
        samples = []
        for f in range(5):
            units.append(fold_support(data, f))
            panel = {b: wd.sample(data, f, b) for b in wd.BUDGETS}
            support.validate_samples(data, f, panel)
            samples.append(panel)
            for b, s in panel.items():
                if inventory[tag, f, b] != ws.pin(s.hashes()):
                    raise ValueError("Unexpected split")
                rows.append(mix(data, f, s))
                plan = wd.plan(data, s)
                stages = {k: [plan[i, j] for i in range(3)]
                          for k, j in (("center", 2), ("distance", 3))}
                if b == "full":
                    stages["temporal"] = [wd.groups(data, s.e, 2, s.seed+30)]
                for stage, group in stages.items():
                    if support.audit_plan(data, s, group)["assignment"] != assignments[tag, f, b, stage]:
                        raise ValueError("Changed pair assignment")
                    for i, g in enumerate(group):
                        change.append(dict(tag=tag, fold=f, budget=b, stage=stage,
                                           part=i, **delta_mass(g)))
        repeat.extend(dict(tag=tag, budget=b, **out)
                      for b, out in repeated_panel(data, samples).items())
    for name, values in (("composition", rows), ("permutation_weights", change),
                         ("reuse", repeat), ("fixed", units)):
        support.write_table(dest, name, values)


def pool(logs):
    """Denominators count event appearances. Do not treat them as independent."""
    if any(x["events"] < 0 or x["rows"] < 3*x["events"] for x in logs):
        raise ValueError("Invalid triple counts")
    use = [r for r in logs if r["events"]]
    out = dict(parts=len(logs), used=len(use), events=sum(x["events"] for x in use),
               rows=sum(x["rows"] for x in use))
    if not use:
        return out
    if not all(x["amplitude"] and x["distance"] for x in use):
        raise ValueError("Unsupported distance fit")

    def mean(name):
        vals = np.asarray([r[name] for r in use], float)
        if not np.isfinite(vals).all() or (vals < 0.).any():
            raise ValueError("Invalid diagnostic loss")
        return np.average(vals, axis=0, weights=[x["events"] for x in use])

    for name in ("before_var", "after_var", "constant_signed", "pred_signed"):
        out[name] = float(mean(name))
    for name in ("constant_mse", "pred_mse"):
        lower, upper = mean(name)
        out[name+"_lower"] = float(lower)
        out[name+"_upper"] = float(upper)
        out[name] = float(lower+upper)
    for name, base, new in (("variance", "before_var", "after_var"),
                            ("distance", "constant_mse", "pred_mse"),
                            ("signed", "constant_signed", "pred_signed")):
        out[name+"_gain"] = 1.-out[new]/out[base] if out[base] > 0. else None
    return out


def logged(out, tag, f, sec, signed):
    pins = {}
    logs = {}
    for lane in seal.lanes("A", sec):
        path = ws.location(out, tag, f, sec, lane)
        record = json.loads((path/"record.json").read_text())
        pins[lane] = ws.pin(record)
        if lane.startswith("embed_"):
            _, budget, arm = lane.split("_")
            if len(record["details"]) != 3:
                raise ValueError("Incomplete inner roles")
            logs[budget, arm] = record["details"]
    if ws.pin(pins) != signed:
        raise ValueError("Diagnostic record disagrees with forecast seal")
    return logs


def auxiliary(out, dest, sha):
    path = support.PUBLIC/"seal_a.csv"
    if file_id(path) != sha:
        raise ValueError("Wrong route A digest")
    with path.open() as f:
        rows = list(csv.DictReader(f))
    keys = {(r["tag"], int(r["fold"]), int(r["seconds"])): r["signed"] for r in rows}
    if len(keys) != 75 or len(rows) != 75 or any(r["route"] != "A" for r in rows):
        raise ValueError("Incomplete seal")
    results = []
    for tag in wd.SPLITS:
        for sec in (1, 3, 5):
            folds = [logged(out, tag, f, sec, keys[tag, f, sec]) for f in range(5)]
            for b in wd.BUDGETS:
                baseline = None
                for arm in wd.ARMS:
                    logs = [v for z in folds for v in z[b, arm]]
                    ids = [(v["events"], v["rows"], v.get("before_var")) for v in logs]
                    if baseline is None:
                        baseline = ids
                    if ids != baseline:
                        raise ValueError("Unmatched physical peer support")
                    results.append(dict(tag=tag, seconds=sec, budget=b, arm=arm, **pool(logs)))
    support.write_table(dest, "auxiliary", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=wf.ROOT)
    parser.add_argument("--out", type=Path, default=wf.OUT)
    parser.add_argument("--public", type=Path, default=support.PUBLIC)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--exposure", action="store_true")
    group.add_argument("--seal-a", help="Digest for authenticated auxiliary diagnostics")
    args = parser.parse_args()
    if args.exposure:
        exposures(args.root, args.public)
    else:
        auxiliary(args.out, args.public, args.seal_a)


if __name__ == "__main__":
    main()
