"""Independent support, input and split audit. Does not score test predictions."""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from experiments import fresh_score, decision_earth
from experiments import wave_design as wd, wave_features as wf, wave_tokens as wt
from experiments import wave_fit as fit, wave_store as ws
from experiments.local_fit import digest_array
from experiments.replay_identity import file_id

PUBLIC = Path("results/wave")


def write_table(dest, name, records):
    if not records or not name.replace("_", "").isalnum():
        raise ValueError("Missing rows or bad table name")
    fields = list(dict.fromkeys(k for row in records for k in row))
    items = io.StringIO()
    writer = csv.DictWriter(items, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    dest.mkdir(exist_ok=True, parents=True)
    p = dest / (name+".csv")
    serial = items.getvalue().encode()
    if p.exists():
        if p.read_bytes() != serial:
            raise FileExistsError(f"Would overwrite a different table at {p}")
    else:
        with p.open("xb") as f:
            f.write(serial)
    print(name, len(records), file_id(p), flush=True)


def intersections(blocks, source):
    if not len(blocks):
        return np.empty(0, dtype=int)
    return np.unique(np.column_stack((blocks, source)), axis=0, return_counts=True)[1]


def breakdown(data, group):
    """Also measure accidental links between high records in the negative control."""
    g, event = group.group, data.event
    rows, perm = group.rows, group.permuted
    high = data.y[rows] >= data.threshold
    if (len(rows) != len(g) or len(np.unique(rows)) != len(rows)
            or len(np.unique(event[rows])) != len(group.counts)
            or len(intersections(g, event[rows])) != len(group.counts)
            or (intersections(g, data.station[rows]) != 1).any()):
        raise ValueError("Original groups must each contain one distinct physical event")
    if (not np.array_equal(np.sort(rows), np.sort(perm))
            or not np.array_equal(high, data.y[perm] >= data.threshold)
            or not np.array_equal(np.floor(data.y[rows]*2), np.floor(data.y[perm]*2))
            or (intersections(g, data.station[perm]) != 1).any()):
        raise ValueError("Pair control violates row, label-band or station constraints")
    result = group.audit(event)
    for tag, take in (("high", high), ("low", ~high)):
        result[f"{tag}_rows"] = int(take.sum())
        result[f"{tag}_pairs"] = wd.count_pairs(np.bincount(g[take]))
        result[f"{tag}_survived"] = wd.count_pairs(intersections(g[take], event[perm[take]]))
    # A surviving pair is an unordered pair assigned together both before
    # and after shuffling. It need not still occupy its original group.
    if any(result[k+"survived"] > result[k+"pairs"] for k in ("", "high_", "low_")):
        raise ArithmeticError("Impossible pair count")
    if len(rows):
        np.testing.assert_allclose(np.bincount(g, weights=group.weight),
                                   len(rows)/len(group.counts), rtol=1.e-11)
    return result


def audit_plan(data, s, group_list):
    high_rows, totals, keys = [], {}, []
    for group in group_list:
        if not np.isin(group.rows, s.e).all():
            raise ValueError("Pair training outside E")
        high_rows.append(group.rows[data.y[group.rows] >= data.threshold])
        keys.append([digest_array(x) for x in (group.rows, group.counts, group.permuted)])
        for k, value in breakdown(data, group).items():
            totals[k] = totals.get(k, 0)+value
    high = np.concatenate(high_rows)
    return dict(**totals, high_events=len(np.unique(data.event[high])),
                high_seq=len(np.unique(data.seq[high])), assignment=ws.pin(keys))


def validate_samples(data, f, samples):
    role = data.roles[f]
    full, half, quarter, records = (samples[k] for k in wd.BUDGETS)
    for s in samples.values():
        np.testing.assert_array_equal(s.t, role.test)
        if (not np.array_equal(np.unique(s.block), [0, 1, 2])
                or len(np.unique(np.column_stack((data.seq[s.e], s.block)), axis=0))
                != len(np.unique(data.seq[s.e]))):
            raise ValueError("Invalid inner sequence partition")
    for kind, ids in (("e", role.train), ("p", role.panel)):
        a, b, c, d = (getattr(s, kind) for s in (full, half, quarter, records))
        np.testing.assert_array_equal(a, ids)
        if not np.isin(c, b).all() or not np.isin(d, a).all():
            raise ArithmeticError("Non-nested training samples")
        rare = np.unique(data.seq[a[data.y[a] >= data.threshold]])
        for z, divisor in ((b, 2), (c, 4)):
            excluded = np.setdiff1d(a, z)
            n = len(np.unique(data.seq[z[data.y[z] >= data.threshold]]))
            if (len(np.unique(z)) != len(z) or not np.isin(z, a).all()
                    or n != (len(rare)+divisor-1)//divisor
                    or np.isin(data.seq[z], data.seq[excluded]).any()
                    or not np.isin(data.seq[excluded], rare).all()):
                raise ArithmeticError("Thinning lost the whole-sequence contract")
        nh = int(np.sum(data.y[c] >= data.threshold))
        hd = d[data.y[d] >= data.threshold]
        if (len(c) != len(d) or nh != len(hd) or len(np.unique(d)) != len(d)
                or len(np.unique(data.seq[hd])) != min(len(rare), nh)):
            raise ArithmeticError("Record-matched arm did not preserve budgets or spread high rows")


def training(data):
    splits, pairs = [], []
    for f in range(5):
        samples = {b: wd.sample(data, f, b) for b in wd.BUDGETS}
        validate_samples(data, f, samples)
        for budget, s in samples.items():
            key = dict(tag=data.tag, fold=f, budget=budget)
            info = dict(**key, seed=s.seed, split=ws.pin(s.hashes()))
            for name in ("e", "p"):
                support = wd.support(data, getattr(s, name))
                info.update({name+"_"+k: v for k, v in support.items()})
            splits.append(info)
            plan = wd.plan(data, s)
            stages = {stage: [plan[k, m] for k in range(3)]
                      for stage, m in (("center", 2), ("distance", 3))}
            if budget == "full":
                stages["temporal"] = [wd.groups(data, s.e, 2, s.seed+30)]
            for stage, subset in stages.items():
                pairs.append(dict(**key, stage=stage, **audit_plan(data, s, subset)))
    return splits, pairs


def inputs(data, root, out, study):
    files = wf.sources(root, data.tag, study)
    unique = fresh_score.check(root/"fresh"/"pilot"/data.tag, data.tag, "pilot",
                               data.roles, root/data.tag)
    p = root/data.tag
    with np.load(p / "meta.npz") as z:
        factors = z["phys_factor"]
    with np.load(p / "motion.npz") as z:
        acc, cached = z["acc"], z["x"]
    read = wf.provider(p, data.tag, study, False)
    n = len(data.y)
    # A second, independent index set complements the builders' evenly spaced checks.
    check = np.random.default_rng(582610+list(wd.SPLITS).index(data.tag)).choice(n, 257, replace=False)
    for j, v in enumerate(ws.views(data, root, out, files, [1, 3, 5])):
        tok_path = wf.path(out, data.tag, v.sec, "tokens")
        tok, token_id = wf.checked(tok_path, (n, 10*v.sec, len(wt.NAMES)), files, wt.NAMES)
        x = wf.prefix(read, check, v.sec, factors)
        wf.check_prefix(p, j, check, x, acc, cached)
        np.testing.assert_array_equal(wf.shape(x, acc[check]), v.shape[check])
        np.testing.assert_array_equal(wt.tokens(x, acc[check]), tok[check])
        prior = []
        for f, role in enumerate(data.roles):
            key = f"{data.tag}_f{f}_s{v.sec}"
            m = json.loads((Path("results/decision/earthquake")/(key+".json")).read_text())
            if m["identity"] != decision_earth.identity(data.tag, role, v.sec, unique):
                raise ValueError("Mismatch in legacy source identity")
            fit.historical(data.tag, role, v.sec)
            prior.append(m["sha256"])
        yield dict(tag=data.tag, seconds=v.sec, n=n, high=int(np.sum(data.y >= data.threshold)),
                   check_rows=len(check), **v.binding, tokens=token_id, historic=ws.pin(prior),
                   roles=wd.SPLITS[data.tag])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=wf.ROOT)
    parser.add_argument("--out", type=Path, default=wf.OUT)
    parser.add_argument("--study", type=Path, default=Path("../../tailrisk"))
    parser.add_argument("--public", type=Path, default=PUBLIC)
    args = parser.parse_args()
    panels, pairs, fingerprints = [], [], []
    for tag in wd.SPLITS:
        data = wd.dataset(args.root, tag)
        a, b = training(data)
        panels.extend(a)
        pairs.extend(b)
        fingerprints.extend(inputs(data, args.root, args.out, args.study))
    if (len(panels), len(pairs), len(fingerprints)) != (100, 225, 15):
        raise ValueError("Incomplete support audit")
    for name, rows in (("splits", panels), ("pairing", pairs), ("inputs", fingerprints)):
        write_table(args.public, name, rows)


if __name__ == "__main__":
    main()
