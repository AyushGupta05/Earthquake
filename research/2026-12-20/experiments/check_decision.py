"""Verify deployment paths against every saved decision and time single-record calls."""
import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd

from experiments.consensus import portfolio
from experiments.decision import CUTOFF, FREE, free_only, load_decision
from experiments.guard_audit import cvar_band
from experiments.metrics import metadata, summarize
from experiments.replay import DURATIONS
from experiments.screen import read


def verify(cat, root, dest):
    t = CUTOFF[cat]
    source = cat.split("_")[0]
    folder = root/cat
    _, fold, _, _ = metadata(root/source, source, full=source != "ceed")
    p = read(folder)
    actions = portfolio(folder, t, cat.endswith("_local"))
    rows, latency = [], []
    for f in range(5):
        ids = np.flatnonzero(fold == f)
        for j, sec in enumerate(DURATIONS):
            policy = load_decision(dest, cat, f, sec)
            max_diff = {}
            for i in range(0, len(ids), 8192):
                ix = ids[i:i+8192]
                v = {k: a[ix, j] for k, a in p.items()}
                for k, x in policy(v).items():
                    delta = np.max(np.abs(x - actions[k][ix, j]))
                    if not np.isfinite(delta) or delta > 2.e-8:
                        raise AssertionError((cat, f, j, k, delta))
                    max_diff[k] = max(max_diff.get(k, 0.), delta)
            rows.append(dict(catalogue=cat, fold=f, seconds=sec, records=len(ids), **max_diff))
            # Warm process, one sample, no loading or waveform networks included.
            for name in ("F", "all"):
                one = {k: a[ids[:1], j] for k, a in p.items() if name == "all" or k in FREE}
                def timed():
                    start = perf_counter_ns()
                    if name == "all":
                        policy(one)
                    else:
                        free_only(one, t)
                    return (perf_counter_ns() - start) / 1.e6
                timed()
                times = [timed() for _ in range(20)]
                latency.append(dict(catalogue=cat, fold=f, seconds=sec, procedure=name, n=len(times),
                                    median_ms=np.median(times), p95_ms=np.quantile(times,.95)))
        print(cat, "verified fold", f, flush=True)
    checks = pd.DataFrame(rows)
    checks.to_csv(dest/f"decision_{cat}.csv", index=False)
    print(checks.iloc[:,4:].max())
    pd.DataFrame(latency).to_csv(dest/f"latency_{cat}.csv", index=False)


def equal_count(cat, root, dest):
    if not cat.endswith("_local"):
        raise ValueError("15 free model predictions needed")
    source = cat.split("_")[0]
    y, _, ev, seq = metadata(root/source, source, full=source != "ceed")
    folder = root/cat
    t = CUTOFF[cat]
    pts = portfolio(folder, t, True)
    with np.load(folder/f"actions_m{t}.npz") as data:
        pts.update({k: data[k] for k in ("free15","P2_free15_center","P2_free15_ref","pool")})
    rows = []
    for ref in ("mix", "free15"):
        for k, a in pts.items():
            for j, sec in enumerate(DURATIONS):
                r, x = pts[ref][:, j], a[:, j]
                rows.append(dict(catalogue=cat, seconds=sec, reference=ref, method=k,
                                 **summarize(y, ev, seq, t, x, r), **cvar_band(abs(x-y),abs(r-y))))
    frame = pd.DataFrame(rows)
    frame.to_csv(dest/f"equal_count_{cat}.csv", index=False, float_format="%.12g")
    print(frame.query("reference == 'free15' and method in ['P2', 'P3','P5', 'P2_free15_ref']")[
        ["seconds","method","d_MAE","d_tail","worst_d_CVaR"]].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("catalogues", choices=CUTOFF, nargs="+")
    ap.add_argument("--root", type=Path, default=Path(".cache"))
    ap.add_argument("--dest", type=Path, default=Path("results"))
    ap.add_argument("--matched", action="store_true")
    args = ap.parse_args()
    for c in args.catalogues:
        if args.matched and c.endswith("_local"):
            equal_count(c, args.root, args.dest)
        verify(c, args.root, args.dest)
