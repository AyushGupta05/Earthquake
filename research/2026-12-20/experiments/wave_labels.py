"""How many distinct-station links could the recorded training labels suggest?"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from experiments import wave_seal as seal, wave_support as support, wave_design as wd
from experiments import wave_store as ws, wave_features as wf


def links(*vectors):
    return wd.count_pairs(np.unique(np.column_stack(vectors), axis=0, return_counts=True)[1])


def profile(values, stations, events):
    """Count within equivalence classes, removing links within one station."""
    y, st, ev = map(np.asarray, (values, stations, events))
    if (y.ndim != 1 or y.shape != st.shape or y.shape != ev.shape
            or ev.dtype.kind not in "iu" or st.dtype.kind not in "iu"
            or not np.isfinite(y).all()):
        raise ValueError("Missing training keys")
    # Stacking int64 with uint64 would coerce to float and merge large IDs.
    st = np.unique(st, return_inverse=True)[1]
    ev = np.unique(ev, return_inverse=True)[1]
    if links(ev, st):
        raise ValueError("Duplicate physical visit")
    _, z = np.unique(y, return_inverse=True)
    _, b = np.unique(np.floor(y*2.), return_inverse=True)
    true = links(ev)
    all_label = links(z)-links(z, st)
    all_band = links(b)-links(b, st)
    label_hits, band_hits = links(ev, z), links(ev, b)
    z_ev = np.unique(np.column_stack((z, ev)), axis=0)
    levels, multiplicities = np.unique(z_ev[:, 0], return_counts=True)
    solo = np.isin(z, levels[multiplicities == 1])
    unique_pairs = links(z[solo])
    if not (0 <= unique_pairs <= label_hits <= band_hits <= true and
            label_hits <= all_label <= all_band and band_hits <= all_band):
        raise ArithmeticError("Inconsistent label counts")
    return dict(rows=len(y), events=len(np.unique(ev)), levels=len(levels),
                unshared_levels=int((multiplicities == 1).sum()), true_pairs=true,
                exact_pairs=all_label, exact_correct=label_hits, band_pairs=all_band,
                band_correct=band_hits, unshared_pairs=unique_pairs)


def summarize(data, f, s, groups, stage, ref):
    identity = support.audit_plan(data, s, groups)
    if any(str(value) != ref[k] for k, value in identity.items()):
        raise ValueError("Changed physical groups or permutation")
    for subset in ("all", "high"):
        totals = Counter()
        for g in groups:
            ix = g.rows
            if subset == "high":
                ix = ix[data.y[ix] >= data.threshold]
            totals.update(profile(data.y[ix], data.station[ix], data.event[ix]))
        name = "high_pairs" if subset == "high" else "pairs"
        if totals["true_pairs"] != identity[name]:
            raise ValueError("Different true pair population")
        yield dict(tag=data.tag, fold=f, budget=s.budget, stage=stage, subset=subset, **totals)


def calculate(root):
    groups = {(r["tag"], int(r["fold"]), r["budget"], r["stage"]): r for r in seal.manifest("pairing")}
    splits = {(r["tag"], int(r["fold"]), r["budget"]): r["split"] for r in seal.manifest("splits")}
    for tag in wd.SPLITS:
        data = wd.dataset(root, tag)
        for f in range(5):
            for b in wd.BUDGETS:
                s = wd.sample(data, f, b)
                if ws.pin(s.hashes()) != splits[tag, f, b]:
                    raise ValueError("Changed fitting role")
                plan = wd.plan(data, s)
                blocks = {"center": [plan[k, 2] for k in range(3)],
                          "distance": [plan[k, 3] for k in range(3)]}
                if b == "full":
                    blocks["temporal"] = [wd.groups(data, s.e, 2, s.seed+30)]
                for stage, items in blocks.items():
                    yield from summarize(data, f, s, items, stage, groups[tag, f, b, stage])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=wf.ROOT)
    parser.add_argument("--public", type=Path, default=support.PUBLIC)
    args = parser.parse_args()
    result = list(calculate(args.root))
    if len(result) != 450:
        raise ValueError("Incomplete group inventory")
    support.write_table(args.public, "label_links", result)
