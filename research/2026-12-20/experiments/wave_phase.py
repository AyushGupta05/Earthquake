"""Retrospective phase timing on the fixed A waveform controls. No model inputs change."""
from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import io
import json
from math import isclose
from pathlib import Path
import sys

import numpy as np

from experiments import wave_public as audit
from experiments import wave_resample_check as sums
from experiments import wave_stress as stress
from experiments.replay_identity import file_id


SOURCES = "2102e75ae05b5289310f298c54df42381cf40ed1d1004a81d984e29c8d2152aa"
LOOKUP = "b5fb0f6f5e01eeeccb19a410527f335ae3623d123e983a4c87bba8f5258ba72c"
READOUTS = {"mae": ("A_F_mae", audit.TREE), "D": ("A_F_D", "A_X_D")}
SUBSETS = ("all", "later5", "inside")
KEYS = ("tag", "seconds", "subset", "head")
VALUES = ("x_overall", "x_tail", "f_overall", "f_tail", "delta", "delta_tail", "gain",
          "best_delta", "worst_delta", "best_delta_tail", "worst_delta_tail",
          "passed", "material", "robust")


def native_delays(start, length, *arrivals):
    """Relative to the actual first stored P sample. Missing/nonpositive values stay unknown."""
    if not arrivals or any(v.shape != start.shape for v in (length, *arrivals)):
        raise ValueError("Incompatible native arrays")
    if not (np.all(np.isfinite(start)) and np.all(np.isfinite(length))
            and np.all((start >= 0) & (length > start))):
        raise ValueError("Invalid start or length")
    delay = np.full(len(start), np.nan)
    for s in arrivals:
        valid = np.isfinite(s) & (s > start) & (s < length)
        delay[valid] = np.fmin(delay[valid], s[valid]-start[valid])
    return delay


def instance_order(ib, ir, tb, tr):
    """Map the public bucket, row indices to the pinned Italian cache."""
    if any(q.shape != ib.shape for q in (ir, tb, tr)) or ib.ndim != 1:
        raise ValueError("Unaligned INSTANCE lookup")
    i, t = np.lexsort((ir, ib)), np.lexsort((tr, tb))
    if (not np.array_equal(ib[i], tb[t]) or not np.array_equal(ir[i], tr[t]) or
            np.any((np.diff(ib[i]) == 0) & (np.diff(ir[i]) == 0))):
        raise ValueError("Missing or duplicate bucket index")
    order = np.empty_like(t)
    order[i] = t
    return order


def _italy(frame, path):
    if file_id(path) != LOOKUP:
        raise ValueError("Changed historical INSTANCE lookup")
    parts = frame.trace_name.str.extract(r"^bucket(\d+)\$(\d+),:3,:(\d+)$").to_numpy(np.int64)
    with np.load(path, allow_pickle=False) as z:
        order = instance_order(z["bucket"], z["row"], parts[:, 0], parts[:, 1])
        p = z["pick"]
        length = z["length"]
        if (not np.array_equal(length, parts[order, 2])
                or not np.array_equal(p, frame.trace_P_arrival_sample.to_numpy(float)[order])):
            raise ValueError("INSTANCE pick or length differs")
    f = frame.iloc[order]
    delay = native_delays(p, length, f.trace_S_arrival_sample.to_numpy(float))
    return f, delay, np.full(len(f), 100.)


def _geofon(frame):
    """Rebuild the 2000 km subset in prepare_geofon using its native sample indices."""
    a, b = (np.radians(v.to_numpy()) for v in (frame.source_latitude_deg, frame.station_latitude_deg))
    lon = np.radians(frame.station_longitude_deg.to_numpy()-frame.source_longitude_deg.to_numpy())
    chord = np.sin((b-a)/2)**2+np.cos(a)*np.cos(b)*np.sin(lon/2)**2
    km = 2*6371.*np.arcsin(np.sqrt(np.clip(chord, 0, 1)))
    p = frame.trace_P_arrival_sample
    response = frame.station_sensitivity_counts_spm
    good = ((km < 2000) & p.notna() & (p >= 0) & np.isfinite(response) & (response > 0)
            & (frame.trace_completeness >= .99) & frame.source_magnitude.notna())
    filtered = frame.loc[good]
    shape = filtered.trace_name.str.extract(r"^bucket\d+\$\d+,:(\d+),:(\d+)$").to_numpy(np.int64)
    n = np.rint(filtered.trace_sampling_rate_hz.to_numpy(float)*5)
    keep = (filtered.trace_P_arrival_sample.to_numpy(float)+n <= shape[:, 1]) & (shape[:, 0] == 3)
    f = filtered.iloc[np.flatnonzero(keep)]
    delay = native_delays(np.rint(f.trace_P_arrival_sample.to_numpy(float)), shape[keep, 1],
                          f.trace_S_arrival_sample.to_numpy(float), f.trace_Sg_arrival_sample.to_numpy(float))
    return f, delay, f.trace_sampling_rate_hz.to_numpy(float)


def timing(root, tag, raw, manifest):
    import pandas as pd
    with np.load(root/tag/"meta.npz", allow_pickle=False) as z:
        if tag not in ("geofon", "instance"):
            p, s, rate = (z[k].astype(float) for k in ("p_sample", "s_sample", "rate"))
            audit.need(p.shape == s.shape == rate.shape == raw[0].shape and np.all(rate == 100),
                       "Unexpected prepared timing")
            if tag == "chile":
                audit.need(np.isnan(s).all(), "Revisit the missing S convention in historical Chile")
            elif tag not in ("stead", "cwa") or not (p == 0).all():
                raise ValueError("Unexpected timing convention")
            return np.where(np.isfinite(s) & (s > p), s-p, np.nan), rate
        meta = tag+"/metadata.csv"
        if file_id(root/meta) != manifest[meta]["sha256"]:
            raise ValueError("Changed phase CSV")
        cols = ["source_id", "station_latitude_deg", "station_longitude_deg", "source_magnitude",
                "trace_name", "trace_P_arrival_sample", "trace_S_arrival_sample"]
        if tag == "geofon":
            cols.extend(["source_latitude_deg", "source_longitude_deg", "trace_Sg_arrival_sample",
                         "station_sensitivity_counts_spm", "trace_completeness", "trace_sampling_rate_hz"])
        frame = pd.read_csv(root/meta, usecols=cols, dtype={"source_id": str}, low_memory=False)
        if tag == "geofon":
            f, delay, rate = _geofon(frame)
            audit.need(np.array_equal(rate, z["rate"]), "Native rate differs")
        else:
            f, delay, rate = _italy(frame, root/tag/"lookup.npz")
        audit.need(f.source_id.notna().all() and
                   np.array_equal(pd.factorize(f.source_id, sort=False)[0], raw[3]), "Different event order")
        for col, key in (("station_latitude_deg", "sta_lat"), ("station_longitude_deg", "sta_lon"),
                         ("source_magnitude", "mag")):
            audit.need(np.array_equal(f[col].to_numpy(np.float32), z[key], equal_nan=True),
                       "Different order or values for "+key)
        return delay, rate


def subsets(delay, rate, seconds):
    if (delay.ndim != 1 or rate.shape != delay.shape or not np.isfinite(rate).all()
            or rate.min() <= 0 or seconds not in audit.TIME):
        raise ValueError("Invalid phase comparison")
    observed = (delay > 0) & np.isfinite(delay)
    return dict(all=np.ones(len(delay), bool), later5=observed & (delay >= np.rint(rate*5)),
                inside=observed & (delay < np.rint(rate*seconds)),
                later=observed & (delay >= np.rint(rate*seconds)), unknown=~observed)


def _component(a, b, counts, unit):
    """Exact F minus X mean differences before and after deleting any sequence."""
    n = int(sum(counts))
    total_a, total_b = int(sum(a)), int(sum(b))
    best = worst = None
    if min(counts) < 1 or max(counts) >= n or len(a) != len(b):
        raise ValueError("An omission empties a phase subset")
    for left, right, count in zip(a, b, counts, strict=True):
        v = total_a-total_b-int(left)+int(right)
        den = n-int(count)
        if best is None or v*best[1] < den*best[0]:
            best = (v, den)
        if worst is None or v*worst[1] > den*worst[0]:
            worst = (v, den)
    return (total_a, total_b, Fraction(total_a-total_b, n*unit),
            Fraction(*best)/unit, Fraction(*worst)/unit)


def paired(g, unit, f, x):
    a, b, d, lo, hi = _component(f.full, x.full, g.size, unit)
    counts = g.high_size[g.high_size > 0]
    ah, bh, dh, low, high = _component(f.high, x.high, counts, unit)
    if len(counts) < len(g.size):
        low, high = min(low, dh), max(high, dh)
    if bh <= 0:
        raise ArithmeticError("Undefined relative high improvement")
    n, h = int(g.size.sum()), int(counts.sum())
    win = a <= b and ah < bh
    return dict(x_overall=b/(n*unit), x_tail=bh/(h*unit), f_overall=a/(n*unit), f_tail=ah/(h*unit),
                delta=float(d), delta_tail=float(dh), gain=(bh-ah)/bh,
                best_delta=float(lo), worst_delta=float(hi), best_delta_tail=float(low),
                worst_delta_tail=float(high), passed=int(win), material=int(win and 20*ah <= 19*bh),
                robust=int(win and hi <= 0 and high < 0))


def complete(tag, sec, head, r, tables):
    f, x = READOUTS[head]
    case = tag, sec
    p = tables["pairs"][case+(f, x)]
    audit.same(tables["support"][case], {k: r[k] for k in ("n", "high", "high_sequences", "high_events")})
    audit.same(p, {k: r[k] for k in ("passed", "material", "robust")})
    for field in VALUES[:-3]:
        a, key = p, field
        if field[:2] in ("x_", "f_"):
            m = x if field[0] == "x" else f
            a, key = tables["scores"][case+(m,)], field[2:]
        if not isclose(audit.number(a, key), r[field], abs_tol=2.e-11, rel_tol=2.e-11):
            raise ArithmeticError("Original aggregate differs for "+field)


def evaluate(tag, sec, raw, forecasts, delay, rate, tables):
    y, cut, fold, event, seq, _ = raw
    panels = subsets(delay, rate, sec)
    aux = {}
    for k in ("inside", "later", "unknown"):
        aux[k+"_n"] = int(panels[k].sum())
        aux[k+"_high"] = int(np.sum(panels[k] & (y >= cut)))
    for name in SUBSETS:
        take = panels[name]
        high = take & (y >= cut)
        info = dict(n=int(take.sum()), high=int(high.sum()), high_events=len(np.unique(event[high])),
                    high_sequences=len(np.unique(seq[high])))
        scores = {}
        if info["high"] >= 10 and info["high_sequences"] >= 3:
            values = y[take]
            g = sums._groups(values, cut, fold[take], seq[take])
            p = {k: forecasts[k][take] for names in READOUTS.values() for k in names}
            bits, powers = sums._layout(g, values, p)
            unit = 1 << -powers[-1]
            targets = list(sums._digits(values, g.order, powers))
            losses = {k: stress.losses(pred, values, g, bits, powers, targets) for k, pred in p.items()}
            scores = {key: paired(g, unit, losses[f], losses[x]) for key, (f, x) in READOUTS.items()}
            del targets, losses, p, g
        for head in READOUTS:
            r = dict(tag=tag, seconds=sec, subset=name, head=head, **aux, **info,
                     status="scored" if scores else "insufficient",
                     **scores.get(head, dict.fromkeys(VALUES, "na")))
            if name == "all":
                complete(tag, sec, head, r, tables)
            yield r


def run(*, seal_a, aggregate_a, root=Path(".cache"), results=Path("results"),
        out=Path(".cache/wave-study-26dec")):
    audit.digest(seal_a)
    audit.digest(aggregate_a)
    audit.verify("A", results, seal_a=seal_a, aggregate_a=aggregate_a)
    from experiments import wave_score as reader

    directory = results/"wave"
    lock = reader.locks(directory, "A", seal_a)
    tables = {tag: dict(audit.load_tag(directory, "A", tag)) for tag in audit.CUT}
    audit.need(audit.fingerprint(audit.output_files("A"), directory) == aggregate_a,
               "Release changed during reading")
    source = results/"source_hashes.json"
    audit.need(file_id(source) == SOURCES, "Changed source file inventory")
    manifest = json.loads(source.read_text())
    rows = []
    for tag, cut in audit.CUT.items():
        raw = reader.raw(root, tag)
        target = reader.seal.target_binding(*raw)
        audit.need(raw[1] == cut and all(lock[tag, k, t]["targets"] == target
                                         for k in audit.FOLD for t in audit.TIME), "Different test set")
        delay, hz = timing(root, tag, raw, manifest)
        for sec in audit.TIME:
            forecasts = reader.panel(out, "A", tag, raw[2], sec, {"A": lock})
            audit.need(forecasts.keys() == audit.panel("A")[0], "Changed forecast inventory")
            rows.extend(evaluate(tag, sec, raw, forecasts, delay, hz, tables[tag]))
            del forecasts
    audit.need(len(rows) == len(audit.CELLS)*len(SUBSETS)*len(READOUTS), "Missing diagnostics")
    return rows


def encode(rows):
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue().encode("ascii")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seal-a", required=True)
    p.add_argument("--aggregate-a", required=True)
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--out", type=Path, default=Path(".cache/wave-study-26dec"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--check", type=Path)
    args = vars(p.parse_args())
    path = args.pop("check")
    report = encode(run(**args))
    if path is None:
        sys.stdout.buffer.write(report)
    elif report != path.read_bytes():
        raise ValueError("Timing table differs")
    else:
        print("All phase panels match")
