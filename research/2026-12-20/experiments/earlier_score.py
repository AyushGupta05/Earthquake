"""P252. Compare the pre-issued earlier-period estimates with fixed rules."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import earlier_forecast as issue, earlier_windows as w
from experiments.earlier_data import verified
from experiments.fresh_fit import read, token, write
from experiments.grid_model import BASES, TARGETS
from experiments.guard_audit import cvar_band
from experiments.metrics import event_avg, jackknife
from experiments.mla_complete import MODEL
from experiments.mla_fit import SPLIT, T
from experiments.replay import DURATIONS
from experiments.replay_identity import file_id


REFERENCES = (*BASES, "free15")
METRICS = ("se", "lower", "upper", "upper_family", "leave_min", "leave_max")


def groups(delta, ev, seq):
    n = len(delta)
    ids = len(np.unique(seq))
    estimate = jackknife(delta, seq) if ids > 1 else {}
    return dict(n=n, events=len(np.unique(ev)), sequences=ids,
                average=delta.mean() if n else np.nan, event=event_avg(delta, ev) if n else np.nan,
                sequence=event_avg(delta, seq) if n else np.nan,
                **{k:estimate.get(k, np.nan) for k in METRICS})


def compare(a, b, y, ev, seq, t):
    if (any(x.shape != y.shape for x in (a, b, ev, seq)) or y.ndim != 1
            or not np.isfinite([a, b, y]).all()):
        raise ValueError("Unmatched or nonfinite estimates")
    d, r, hi = abs(a-y), abs(b-y), y >= t
    delta = d-r
    all_rows = groups(delta, ev, seq)
    high = groups(delta[hi], ev[hi], seq[hi])
    output = {f"{name}_{k}":v for name, z in (("all", all_rows), ("high", high))
              for k, v in z.items()}
    def avg(z):
        return z.mean() if z.size else np.nan
    up, down = (a >= t) & (b < t), (b >= t) & (a < t)
    def sign(k):
        u, v = all_rows[k], high[k]
        return bool(u <= 0. and v < 0.) if np.isfinite([u, v]).all() else None
    return dict(**output, mae=avg(d), high=avg(d[hi]), low=avg(d[~hi]),
                old=avg(r), old_high=avg(r[hi]), old_low=avg(r[~hi]), d_low=avg(delta[~hi]),
                passed=sign("average"), by_event=sign("event"), by_sequence=sign("sequence"),
                delete_one=sign("leave_max"), limits=sign("upper_family"),
                helped=int((delta[hi] < 0.).sum()), harmed=int((delta[hi] > 0.).sum()),
                true=int(((a >= t) & hi).sum()), false=int(((a >= t) & ~hi).sum()),
                new_true=int((up & hi).sum()), new_false=int((up & ~hi).sum()),
                lost_true=int((down & hi).sum()), lost_false=int((down & ~hi).sum()),
                **(cvar_band(d, r) if len(y) else {}))


def masks(meta):
    year = meta["month"]//100
    z = meta["known"]
    if set(year) != {2014, 2015} or z.dtype.kind != "b" or meta["strict"].dtype.kind != "b":
        raise ValueError("Invalid dates, matches or stations")
    return dict(all=np.ones(len(z), bool), year2014=year == 2014, year2015=year == 2015,
                strict=meta["strict"], known=z, unseen=~z)


def rows(meta, out):
    n = len(meta["mag"])
    if (set(out) != set(issue.NAMES)
            or any(q.shape != (n, 3) or not np.isfinite(q).all() for q in out.values())):
        raise ValueError("Missing earlier estimates")
    for key, keep in masks(meta).items():
        fields = [meta[k][keep] for k in ("mag", "event", "cluster")]
        for t in (T, 5, 7):
            for j, d in enumerate(DURATIONS):
                points = {k:v[keep, j] for k, v in out.items()}
                for m in TARGETS:
                    ref = (*REFERENCES, *TARGETS[1:]) if m == TARGETS[0] else REFERENCES
                    for b in ref:
                        result = compare(points[m], points[b], *fields, t)
                        yield dict(subset=key, threshold=t, seconds=d, method=m,
                                   reference=b, **result)


def gate(results):
    groups = []
    for name in TARGETS:
        z = results[(results.subset == "all") & (results.threshold == T)
                    & (results.method == name) & results.reference.isin(("mix", "pool"))]
        required = {(d, k) for d in DURATIONS for k in ("mix", "pool")}
        if set(zip(z.seconds, z.reference, strict=True)) != required or len(z) != 6:
            raise ValueError("Incomplete primary comparison")
        for d in DURATIONS:
            one = z[z.seconds == d]
            valid = bool(np.isfinite(one[["all_average", "high_average"]]).all().all())
            passes = int(((one.all_average <= 0.) & (one.high_average < 0.)).sum())
            groups.append(dict(method=name, seconds=d, supported=valid, wins=passes,
                               passed_both=valid and passes == 2))
    return pd.DataFrame(groups)


def run(root, prior, public):
    current = read(root/"issued.json")
    if (current["protocol"] != 252 or current["cohort"] != file_id(public/"inputs.json")
            or current["estimates"] != file_id(root/"issued.npz")
            or current["forecast"] != file_id(Path(issue.__file__))
            or current["trained"] != token(read(prior/MODEL.name/SPLIT/"run.json"))):
        raise ValueError("Earlier-period estimates or training identity changed")
    meta = verified(root, public)
    with np.load(root/"issued.npz") as z:
        out = dict(z)
    scores = pd.DataFrame(rows(meta, out))
    result = gate(scores)
    scores.to_csv(public/"comparisons.csv", index=False, float_format="%.17g")
    result.to_csv(public/"joint.csv", index=False)
    write(public/"evaluation.json", dict(**current, scores=file_id(public/"comparisons.csv"),
                                          gate=file_id(public/"joint.csv")))
    print(result.to_string(index=False))
    print(scores[(scores.method == TARGETS[0]) & (scores.threshold == T)
                 & (scores.subset == "all")][["seconds", "reference", "all_average",
                                               "high_average", "passed"]].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=w.ROOT)
    p.add_argument("--prior", type=Path, default=Path(".cache"))
    p.add_argument("--dest", type=Path, default=w.PUBLIC)
    a = p.parse_args()
    run(a.root, a.prior, a.dest)
