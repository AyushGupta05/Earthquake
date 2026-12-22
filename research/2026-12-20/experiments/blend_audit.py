"""P254. Retrospective point-blend audit using the P251 and P252 estimates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import blend_bound as opt
from experiments.metrics import metadata
from experiments.paired_shortfall import Tail, worst
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.replay_identity import file_id
from experiments.tail_edges import grid


TAGS = ("geofon", "chile", "instance", "stead", "cwa", "earlier")
BASE = ("mix", "pool", "eqdgr", "free15")
FULL = (*BASE, "P248_quarter", "P248_ordinary", "P248_plain")
FILES = ("primary", "single", "queries", "summary")
LO, HI, TOL = .01, .05, .001
DEFAULT = Path(".cache/serve-check/grid/pilot/matched/geofon-chile-instance-stead-cwa")
PUBLIC = Path("results/blend_audit")


def load(tag, root, grid_path):
    def read(path):
        return json.loads(Path(path).read_text())
    if tag == "earlier":
        path = root/tag/"issued.npz"
        meta = root/tag/"data/meta.npz"
        pin = read("results/earlier/evaluation.json")
        if (file_id(path) != pin["estimates"] or pin["cohort"] != file_id(Path("results/earlier/inputs.json"))
                or file_id(meta) != read("results/earlier/inputs.json")["inputs"]["meta.npz"]):
            raise ValueError("Inconsistent P252 forecasts")
        with np.load(meta) as z:
            y, group, cutoff = z["mag"].astype(float), z["cluster"], 6
    else:
        path = grid_path/tag/"points.npz"
        meta = root/tag/"meta.npz"
        pin = read("results/grid_run/pilot/status.json")["forecasts"][tag]
        if (not pin["matched"] or not pin["complete"] or file_id(path) != pin["predictions"]
                or file_id(meta) != read("results/fresh/inputs.json")[tag+"/meta.npz"]["sha256"]):
            raise ValueError("Inconsistent P251 forecasts")
        y, _, _, group = metadata(root/tag, tag)
        cutoff = THRESHOLDS[tag]
    with np.load(path) as bank:
        values = {k:bank[k].astype(float) for k in ("P248", *FULL)}
    if (group.shape != y.shape or not np.isfinite(y).all()
            or any(t.shape != (len(y), len(DURATIONS)) or not np.isfinite(t).all()
                   for t in values.values())):
        raise ValueError("Unmatched inputs")
    return y, group, cutoff, values


def coeff(names, w):
    return {"weight_"+k:x for k, x in zip(names, w, strict=True)}


def primary(r, high, target, names):
    a, h = target
    base = np.maximum(np.mean(abs(r), axis=0)/a, np.mean(abs(r[high]), axis=0)/h)
    best = opt.all_high(r, high, target)
    e = abs(np.einsum("ij,j->i", r, best.weights))
    if abs(max(e.mean()/a, e[high].mean()/h)-best.high) > 1.e-8:
        raise ArithmeticError("Invalid primary witness")
    return dict(candidate=a, candidate_high=h, ratio_lower=best.low-1., ratio_upper=best.high-1.,
                single=names[base.argmin()], single_ratio=base.min()-1.,
                mae=e.mean(), high=e[high].mean(), iterations=best.steps, gap=best.gap,
                **coeff(names, best.weights))


def audits(error, w, r):
    """All individual comparisons via P240, plus the P253 exact and compressed grids."""
    a = tuple(Tail.fit(error, weights) for weights in w.T)
    rows = []
    for name, z in zip(FULL, r.T, strict=True):
        b = tuple(Tail.fit(abs(z), weights) for weights in w.T)
        pop = worst(a[:1], b[:1], LO, HI)
        joint = worst(a, b, LO, HI)
        rows.append(dict(method=name, recording=pop.value, record_p=pop.fraction,
                         mixed=joint.value, mixed_p=joint.fraction, share=joint.weights(2)[1]))
    small = grid(a, LO, HI, TOL)
    rec = grid(a[:1], LO, HI, TOL)
    full = grid(a, LO, HI)
    data = dict(mixed=(len(full.loss), small.gap),
                recording=(int(np.sum(full.points[:, 1] == 0.)), rec.gap))
    ix = small.points[:, 1] == 0.
    np.testing.assert_array_equal(small.points[ix, 0], rec.points[:, 0])
    return rows, data, small


def controls(orders, capacity, forecasts):
    out = []
    for order, v in zip(orders, forecasts.T, strict=True):
        w = capacity[order]
        mass = np.cumsum(w)
        i = int(np.searchsorted(mass, 1.))
        if i == len(w):
            if not len(w) or mass[-1] < 1.-1.e-8:
                raise ArithmeticError("Invalid search support")
            i -= 1
        part = 1.-(mass[i-1] if i else 0.)
        out.append(np.dot(w[:i], np.abs(v[order[:i]]))+part*abs(v[order[i]]))
    return np.asarray(out)


def solve(r, w, small, names):
    subset = opt.prune(r, w, HI)
    z = np.ascontiguousarray(r[subset])
    rows = w[subset]
    orders = [np.argsort(-abs(v)) for v in z.T]
    warm = None
    outputs = []
    # Adjacent points on one edge often have similar optimal blends.
    h = small.points.sum(axis=1)
    weight = small.points[:, 1]/h
    face = np.where(weight == 0., 0, np.where(weight == 1., 1, np.where(h > 60., 2, 3)))
    for i in np.lexsort((np.where(face < 2, h, weight), face)):
        lam, risk = small.points[i], small.loss[i]
        p, s = 1./h[i], weight[i]
        v = controls(orders, np.einsum("ij,j->i", rows, lam), z)
        trial = opt.tail(z, rows, lam, warm=warm)
        warm = trial.weights
        bound = min(float(v.min()), trial.high)
        use = (trial.weights if trial.high <= v.min()
               else np.eye(len(names))[v.argmin()])
        if bound < trial.low-1.e-8:
            raise ArithmeticError("Invalid lower bound on blend error")
        outputs.append(dict(p=p, sequence=s, candidate=risk, ref=bound, steps=trial.steps,
                            retained=len(z), low=risk-bound, upper=risk-trial.low,
                            gap=bound-trial.low, single=risk-v.min(), atom=names[v.argmin()],
                            endpoint=s in (0., 1.) and h[i] in (1./LO, 1./HI),
                            **coeff(names, use)))
    return pd.DataFrame(outputs)


def summarize(single, sizes, table, names):
    for setting, (size, allowance) in sizes.items():
        q = table if setting == "mixed" else table[table.sequence == 0.]
        witness = q.loc[q.low.idxmax()]
        ends = q[q.endpoint]
        if len(ends) != (4 if setting == "mixed" else 2):
            raise ValueError("Missing endpoints")
        best_atom = max((row for row in single if row["method"] in names), key=lambda row:row[setting])
        individual = best_atom[setting]
        discrepancy = individual-q.single.max()
        if not -1.e-7 <= discrepancy <= allowance+1.e-7:
            raise ArithmeticError("Individual-action gap exceeds the P253 envelope")
        low = max(witness.low, individual)
        high = q.upper.max()+allowance
        if high+1.e-7 < low:
            raise ArithmeticError("Invalid P253 envelope")
        source = "blend"
        param = {k:witness[k] for k in witness.index if k.startswith("weight_")}
        p, s = witness.p, witness.sequence
        if individual > witness.low:
            source = best_atom["method"]
            param = coeff(names, (np.asarray(names) == source).astype(float))
            p, s = ((best_atom["mixed_p"], best_atom["share"]) if setting == "mixed"
                    else (best_atom["record_p"], 0.))
        yield dict(setting=setting, exact=size, retained=len(q), tolerance=allowance,
                   maximum_gap=q.gap.max(), steps=q.steps.sum(), individual=individual,
                   single_check=discrepancy, low=low, upper=high, sample_low=witness.low,
                   p=p, sequence=s, witness=source, endpoint_low=ends.low.max(),
                   endpoint_upper=ends.upper.max(), lower_vs_single=low-individual,
                   upper_vs_single=high-individual,
                   **param)


def run(tag, root, grid_path, dest):
    y, group, cutoff, values = load(tag, root, grid_path)
    high = y >= cutoff
    w = opt.weights(group)
    out = {k:[] for k in FILES}
    for j, d in enumerate(DURATIONS):
        context = dict(tag=tag, seconds=d, n=len(y), high_count=int(high.sum()))
        err = abs(values["P248"][:, j]-y)
        r = np.column_stack([values[k][:, j]-y for k in FULL])
        for label, names in (("base", BASE), ("extended", FULL)):
            s = primary(r[:, :len(names)], high, (err.mean(), err[high].mean()), names)
            out["primary"].append(dict(**context, library=label, **s))
        singles, sizes, small = audits(err, w, r)
        out["single"].extend(dict(**context, **a) for a in singles)
        print(tag, d, sizes, len(small.loss), flush=True)
        for label, names in (("base", BASE), ("extended", FULL)):
            info = dict(**context, library=label)
            queries = solve(r[:, :len(names)], w, small, names)
            out["queries"].extend(dict(**info, **a) for a in queries.to_dict("records"))
            for row in summarize(singles, sizes, queries, names):
                print(tag, d, label, row["setting"], row["low"], row["upper"],
                      row["steps"], row["maximum_gap"], flush=True)
                out["summary"].append(dict(**info, **row))
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in out.items():
        pd.DataFrame(rows).to_csv(dest/(tag+"_"+name+".csv"), index=False, float_format="%.17g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=TAGS)
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--grid-path", type=Path, default=DEFAULT)
    parser.add_argument("--dest", type=Path, default=PUBLIC)
    a = parser.parse_args()
    with threadpool_limits(1):
        for tag in a.tags:
            run(tag, a.root, a.grid_path, a.dest)
