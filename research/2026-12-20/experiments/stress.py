"""Stress tests for near-cutoff errors, alert invariance and independent labels."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.metrics import metadata, summarize, table_for
from experiments.replay import THRESHOLDS, DURATIONS
from experiments.projection import preserve_alert


def both_preserved(ref, x, t):
    # A smooth margin avoids moving a pile of forecasts to a numerical epsilon below T.
    # For r in the ambiguous rounding band [T-.05,T), make no change.
    cap = np.where(ref < t-.05, ref+.9*(t-.05-ref), ref)
    return np.minimum(x, cap)


def point_actions(folder, t):
    with np.load(folder/"actions2.npz") as a, np.load(folder/"actions.npz") as b:
        r, x = a["mix"], a["P2"]
        if not np.array_equal(r, b["mix"]):
            raise ValueError("Reference mismatch")
        out = {m: b[m] for m in ("mix", "eqdgr", "mixdgr", "eqgr", "pool", "P1")}
    out["P2"] = x
    out["P2_revert_both"] = preserve_alert(r, preserve_alert(r, x, t), t-.05)
    out["P2_margin_both"] = both_preserved(r, x, t)
    for k in ["P2_revert_both", "P2_margin_both"]:
        for boundary in [3.95, t-.05, t]:
            if ((r >= boundary) != (out[k] >= boundary)).any():
                raise ValueError("Alert guard failure")
    return out


def alternative_chile_labels(source, folder):
    import h5py
    with h5py.File(source, "r") as h:
        a = h["metadata/event_metadata/table"][:]
    df = pd.DataFrame(a["values_block_0"], columns=["lat","lon","depth","time","ML","MW_SIPPL","M_EXT","MA","sd"])
    df.index = [v[0].decode() if isinstance(v[0], bytes) else str(v[0]) for v in a["values_block_2"]]
    ev = pd.read_csv(folder / "events.csv")
    labels = df.reindex(ev.source_id.astype(str))
    if not np.allclose(labels.MA, ev.mag, atol=1.e-4):
        raise ValueError("Event alignment error")
    return labels


def relabel(source, folder, outputs, y, ev, group):
    labels = alternative_chile_labels(source, folder)
    if not np.allclose(labels.MA.to_numpy()[ev], y, atol=1.e-4):
        raise ValueError("Record alignment error")
    result = []
    for key in ["M_EXT", "MW_SIPPL"]:
        target = labels[key].to_numpy()[ev]
        good = np.isfinite(target)
        # Only independently catalogued labels. Do not mix the rest back in.
        for name, x in outputs.items():
            for j, sec in enumerate(DURATIONS):
                for cut in [5, 6]:
                    rr = summarize(target[good], ev[good], group[good], cut,
                                   x[good, j], outputs["mix"][good, j])
                    result.append(dict(label=key, threshold=cut, seconds=sec, method=name, **rr))
    return pd.DataFrame(result)


def stress(folder, cat, dest, source=None):
    y, _, event, group = metadata(folder, cat)
    t = THRESHOLDS[cat]
    outputs = point_actions(folder, t)
    alarms = table_for(cat, outputs, y, event, group)
    for m, a in outputs.items():
        for c in (t-.05, t):
            diff = (a >= c).astype(int) - (outputs["mix"] >= c).astype(int)
            ix = alarms.method == m
            alarms.loc[ix, f"d_FP_{c}"] = diff[y < c].sum(0)
            alarms.loc[ix, f"d_TP_{c}"] = diff[y >= c].sum(0)
    alarms.to_csv(dest / f"thresholds_{cat}.csv", index=False, float_format="%.12g")
    rows = []
    cuts = np.array([-np.inf, t-2, t-1, t-.5, t, t+.5, t+1, np.inf])
    for left, right in zip(cuts[:-1], cuts[1:]):
        sel = (y >= left) & (y < right)
        if not sel.any():
            continue
        for j, s in enumerate(DURATIONS):
            r = outputs["mix"][sel, j]
            for k in ("mix", "eqdgr", "pool", "P1", "P2", "P2_margin_both"):
                x = outputs[k][sel, j]
                d = np.abs(x-y[sel])-np.abs(r-y[sel])
                rows.append(dict(catalogue=cat, seconds=s, method=k, lower=left, upper=right,
                                 n=sel.sum(), events=len(np.unique(event[sel])),
                                 sequences=len(np.unique(group[sel])), delta=d.mean(),
                                 mae=np.abs(x-y[sel]).mean(), bias=(x-y[sel]).mean(),
                                 contribution=d.sum()/len(y), improved=np.mean(d < -1.e-8),
                                 harmed=np.mean(d > 1.e-8)))
    pd.DataFrame(rows).to_csv(dest / f"bins_{cat}.csv", index=False, float_format="%.12g")
    if cat == "chile" and source:
        ext = relabel(source, folder, outputs, y, event, group)
        ext.to_csv(dest / "external_labels_chile.csv", index=False, float_format="%.12g")
        print(ext[(ext.method == "P2") & (ext.threshold == 6)][[
            "label", "seconds", "records", "high_records", "high_events", "d_MAE", "d_tail", "d_event_tail"]])
    print(cat, alarms.loc[alarms.method == "P2_margin_both", ["seconds", "d_MAE", "d_tail"]].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("catalogues", choices=THRESHOLDS, nargs="+")
    ap.add_argument("--root", type=Path, default=Path(".cache"))
    ap.add_argument("--dest", type=Path, default=Path("results"))
    ap.add_argument("--chile-source", type=Path)
    args = ap.parse_args()
    for cat in args.catalogues:
        stress(args.root/cat, cat, args.dest, args.chile_source)
