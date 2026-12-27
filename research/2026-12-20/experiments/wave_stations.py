"""Station contrast support in the frozen E samples. No fits or forecasts."""
from __future__ import annotations

import argparse
import ast
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from experiments import fresh_split, wave_design as wd, wave_seal as seal, wave_support as support
from experiments.local_fit import digest_array
from experiments.replay_identity import file_id


def graph(station, groups, arm):
    """A star per group has exactly the same components as all of its pairs."""
    ids = station[groups.ids(arm)]
    vertices, dense = np.unique(ids, return_inverse=True)
    counts = groups.counts
    if counts.sum() != len(ids) or (counts < 2).any():
        raise ValueError("Invalid first-stage groups")
    if not len(ids):
        return {}, dict(vertices=0, components=0, rank=0, largest=0)
    anchors = np.repeat(dense[np.cumsum(counts)-counts], counts)
    n = len(vertices)
    edges = csr_matrix((np.ones(len(dense), bool), (anchors, dense)), shape=(n, n))
    components, labels = connected_components(edges, directed=False)
    summary = dict(vertices=n, components=components, rank=n-components,
                   largest=int(np.bincount(labels).max()))
    return dict(zip(vertices.tolist(), labels.tolist(), strict=True)), summary


def transfer(data, physical, labels):
    """Count unordered pairs within each physical group, including repeated appearances."""
    ids = physical.rows
    index = physical.group
    if len(ids) != len(index) or (physical.counts < 3).any():
        raise ValueError("Invalid transfer groups")
    component = np.fromiter((labels.get(x, -1) for x in data.station[ids].tolist()), dtype=int)
    result = {}
    for prefix, use in (("", np.ones(len(ids), bool)), ("high_", data.y[ids] >= data.threshold)):
        seen = use & (component >= 0)
        sizes = np.bincount(index[use])
        pairs = wd.count_pairs(sizes)
        present = wd.count_pairs(np.bincount(index[seen]))
        connected = wd.count_pairs(support.intersections(index[seen], component[seen]))
        if not 0 <= connected <= present <= pairs:
            raise ArithmeticError("Invalid contrast counts")
        result[prefix+"groups"] = int(np.count_nonzero(sizes >= 2))
        result[prefix+"pairs"] = pairs
        result[prefix+"seen"] = present
        result[prefix+"connected"] = connected
    return result


def rotations(data, sample, plan, expected):
    """Validate all training groups and use identical physical queries across both arms."""
    parts = [sample.e[sample.block == j] for j in range(3)]
    if (not all(map(len, parts)) or sum(map(len, parts)) != len(sample.e)
            or sum(len(np.unique(data.seq[p])) for p in parts) != len(np.unique(data.seq[sample.e]))):
        raise ValueError("Missing or overlapping inner sequence roles")
    for stage, minimum in (("center", 2), ("distance", 3)):
        groups = [plan[j, minimum] for j in range(3)]
        if any(not np.isin(g.rows, p).all() for g, p in zip(groups, parts, strict=True)):
            raise ValueError("Wrong inner partition")
        actual = support.audit_plan(data, sample, groups)
        if any(str(v) != expected[stage][k] for k, v in actual.items()):
            raise ValueError("Changed physical or shuffled assignments")
    rows = []
    for k in range(3):
        for arm in ("pair", "shuffled"):
            labels, summary = graph(data.station, plan[(k+1) % 3, 2], arm)
            row = dict(k=k, arm=arm, **summary)
            for role, j in (("held", k), ("distance", (k+2) % 3)):
                counts = transfer(data, plan[j, 3], labels)
                row.update({role+"_"+field: n for field, n in counts.items()})
            rows.append(row)
        for key in row:
            if (key == "vertices" or key.endswith(("_groups", "_pairs", "_seen"))) and (
                    rows[-1][key] != rows[-2][key]):
                raise ArithmeticError("Arms disagree on eligible stations or query support")
    for role in ("held", "distance"):
        for field in ("groups", "pairs", "high_pairs"):
            if sum(r[role+"_"+field] for r in rows[::2]) != int(expected["distance"][field]):
                raise ArithmeticError("Rotations lost eligible physical groups or pairs")
    return rows


def encoder_roles(root, tag, inventory):
    """Recover only the P67 encoder sample and check its original row digest."""
    src = root/tag
    for name in ("meta.npz", "overlap.npz", "shared_origins.npz"):
        if file_id(src/name) != inventory[tag+"/"+name]["sha256"]:
            raise ValueError("Changed historical inputs")
    pilot = Path("results/fresh")/(tag+"_pilot_splits.csv")
    if file_id(pilot) != wd.SPLITS[tag]:
        raise ValueError("Changed pilot assignments")
    with pilot.open() as stream:
        roles = list(csv.DictReader(stream))
    if [int(r["testfold"]) for r in roles] != list(range(5)):
        raise ValueError("Missing pilot folds")
    with np.load(src/"meta.npz", allow_pickle=False) as archive:
        fold, event, seq, station, mag = (archive[k] for k in ("fold", "event", "cluster", "station", "mag"))
    # Reproduce the frozen broad-origin, duplicate and zero-signal exclusions
    # without building a stratified P panel or consulting test-label totals.
    with np.load(src/"shared_origins.npz") as origins, np.load(src/"overlap.npz") as overlap:
        np.testing.assert_array_equal(overlap["fold"], fold)
        good = ~(origins["broad_"+tag][event] | overlap["exclude"].any(1) | overlap["zero"].any(1))
    _, inv = np.unique(seq, return_inverse=True)
    assignment = np.empty(inv.max()+1, dtype=fold.dtype)
    assignment[inv] = fold
    if not np.array_equal(assignment[inv], fold):
        raise ValueError("A sequence crosses outer roles")
    for r in roles:
        f, cal = int(r["testfold"]), int(r["calfold"])
        eligible = np.flatnonzero(good & (fold != f) & (fold != cal))
        ids = fresh_split.subset(eligible, fresh_split.BUDGETS["pilot"].size, 96100+f)
        if digest_array(ids) != ast.literal_eval(r["digest"])[0]:
            raise ValueError("Different P67 encoder rows")
        y = np.full(len(fold), np.nan)
        y[ids] = mag[ids]
        data = SimpleNamespace(tag=tag, event=event, seq=seq, station=station,
                               y=y, threshold=wd.THRESHOLDS[tag])
        yield f, data, ids


def calculate(root):
    inventory = seal.input_inventory()
    splits = {(r["tag"], int(r["fold"]), r["budget"]): r for r in seal.manifest("splits")}
    groups = {(r["tag"], int(r["fold"]), r["budget"], r["stage"]): r for r in seal.manifest("pairing")}
    for tag in wd.SPLITS:
        for f, data, ids in encoder_roles(root, tag, inventory):
            seed = wd.anchor(tag, f)
            seq, high = data.seq[ids], data.y[ids] >= data.threshold
            for b in wd.BUDGETS:
                keep = wd.thin(seq, high, {"full": 1, "half": 2, "quarter": 4, "records": 4}[b], seed+1)
                if b == "records":
                    keep = wd.match_records(seq, high, keep, seed+3)
                e = ids[keep]
                sample = SimpleNamespace(e=e, seed=seed, block=wd.parts(data.seq[e], seed+5))
                ref = splits[tag, f, b]
                if int(ref["seed"]) != seed or any(str(v) != ref["e_"+k] for k, v in wd.support(data, e).items()):
                    raise ValueError("Changed E selection")
                expected = {s: groups[tag, f, b, s] for s in ("center", "distance")}
                for row in rotations(data, sample, wd.plan(data, sample), expected):
                    yield dict(tag=tag, fold=f, budget=b, **row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    records = list(calculate(parser.parse_args().root))
    if len(records) != 600:
        raise ValueError("Incomplete station audit")
    support.write_table(support.PUBLIC, "stations", records)
