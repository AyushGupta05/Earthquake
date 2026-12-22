"""P247. Audit frozen decisions against two references and measure sequence sensitivity."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import knet_fit as jp, mla_fit as us, mla_forecast as mla
from experiments.knet_score import context, register
from experiments.ledger import record
from experiments.mla_complete import EXTRA, MODEL
from experiments.mla_score import views
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.scale_audit import forecasts


BANKS = {"P245": "class_projection", "P246": "pool_projection",
         "P248": "grid_projection", "P248_quarter": "grid_projection",
         "P248_continuous": "grid_projection"}
ROOT = Path(".cache")
DEST = Path("results/sequence_radius")
FRACTIONS = (0., .125, .25, .5, .75, 1.)


def limits(totals, strict=False, ratio=1.25):
    """Per-sequence changes before reweighting. A strict bound excludes its endpoint."""
    a = np.asarray(totals, float)
    if (a.ndim != 1 or not len(a) or not np.isfinite(a).all()
            or not 1. <= ratio < np.inf):
        raise ValueError("Expected finite group changes and a weight ratio of at least one")
    harm = float(a[a > 0].sum())
    benefit = float(-a[a < 0].sum())
    if harm:
        radius = benefit/harm
    else:
        radius = np.inf if benefit or not strict else 0.
    adverse = harm*ratio-benefit
    return dict(harm=harm, benefit=benefit, sequences=len(a),
                radius=radius, strict=strict, ratio=ratio,
                protected=bool(adverse < 0. if strict else adverse <= 0.))


def radii(delta, high, seq):
    if (delta.ndim != 1 or delta.shape != high.shape or seq.shape != high.shape
            or high.dtype != bool or not high.any() or high.all()
            or not np.isfinite(seq).all()):
        raise ValueError("Need two classes and aligned sequence identifiers")
    for key, mask in (("all", np.ones_like(high)), ("low", ~high), ("high", high)):
        _, inv, count = np.unique(seq[mask], return_inverse=True, return_counts=True)
        sums = np.bincount(inv, weights=delta[mask])
        for unit, a in (("record", sums/count.sum()), ("sequence", (sums/count)/len(sums))):
            yield dict(population=key, weight=unit, **limits(a, key == "high"))


def fractions(x, base, y, high):
    if (set(base) != {"mix", "pool"} or high.dtype != bool or not high.any()
            or not all(v.shape == high.shape for v in (x, y, *base.values()))
            or x.ndim != 1 or not np.isfinite([x, y, *base.values()]).all()):
        raise ValueError("Expected two aligned forecasts and both references")
    p = base["pool"]
    for u in FRACTIONS:
        point = p if u == 0. else (x if u == 1. else p+u*(x-p))
        for name, z in base.items():
            d = abs(point-y)-abs(z-y)
            a, b = float(d.mean()), float(d[high].mean())
            yield dict(fraction=u, reference=name, d_MAE=a, d_tail=b,
                       point_pass=a <= 0. and b < 0.)


def verify(rows, controls):
    keys = ["catalogue", "scale", "seconds", "method", "reference"]
    original = controls[controls.reference.isin(["mix", "pool"]) &
                        controls.method.isin(rows.method.unique())]
    selected = rows[rows.fraction == 1.]
    pair = selected.merge(original, on=keys, validate="1:1")
    if len(pair) != len(selected) or len(pair) != len(original) or not len(pair):
        raise ValueError("Incomplete match with the original paired results")
    for k in ("d_MAE", "d_tail"):
        np.testing.assert_allclose(pair[k+"_x"], pair[k+"_y"], atol=2.e-13, rtol=0.)
    np.testing.assert_array_equal(pair.point_pass_x, pair.point_pass_y)


def cases(tag, scale, study):
    if tag == us.TAG:
        if scale not in ("capped", "uncapped"):
            raise ValueError("Unknown USGS split")
        uncapped = scale == "uncapped"
        path, pins = (MODEL, EXTRA) if uncapped else (us.ROOT, us.PUBLIC)
        _, meta, role = us.check(path, study, pins)
        test = {k:v[role.test] for k, v in meta.items()}
        with np.load(path/us.SPLIT/"forecasts.npz") as z:
            np.testing.assert_array_equal(z["rows"], role.test)
            for name, data, mask in views(test, uncapped):
                ctx = context(data, np.zeros(mask.sum(), int), us.T)
                yield name, ctx, {k:z[k][mask] for k in ("mix", "pool")}, mask
        return
    if tag == jp.TAG:
        if scale not in jp.SPLITS:
            raise ValueError("Unknown Japan split")
        _, meta, roles = jp.check(jp.ROOT, study, scale)
        with np.load(jp.ROOT/scale/"forecasts.npz") as z:
            ix = np.sort(np.concatenate([a.test for a in roles]))
            np.testing.assert_array_equal(ix, z["rows"])
            ctx = context({k:v[ix] for k, v in meta.items()}, z["fold"], jp.T)
            refs = {k:z[k] for k in ("mix", "pool")}
    else:
        if scale not in ("pilot", "archive", "full"):
            raise ValueError("Unknown study scale")
        ctx, refs, _, _ = forecasts(ROOT, tag, scale, 15)
    yield scale, ctx, {k:refs[k] for k in ("mix", "pool")}, slice(None)


def evaluate(tag, scale, study, methods):
    for name, ctx, refs, mask in cases(tag, scale, study):
        y, high = ctx["y"], ctx["high"]
        for method in methods:
            bank = BANKS[method]
            with np.load(ROOT/bank/scale/tag/"predictions.npz") as data:
                q = data[method][mask]
            if q.shape != (len(y), len(DURATIONS)) or not all(
                    z.shape == q.shape for z in refs.values()):
                raise ValueError("Incomplete prediction array")
            rows, info, ledger = [], [], []
            for j, sec in enumerate(DURATIONS):
                key = dict(catalogue=tag, scale=name, method=method, seconds=sec)
                x = q[:, j]
                base = {k:v[:, j] for k, v in refs.items()}
                rows.extend({**key, **z} for z in fractions(x, base, y, high))
                for k, b in base.items():
                    d = abs(x-y)-abs(b-y)
                    info.extend({**key, "reference":k, **z} for z in radii(d, high, ctx["seq"]))
                line = record(tag, method, sec, x, base["pool"], ctx)
                line.update(scale=name, reference="pool", historical=name == "archive"
                            and tag != "ceed_local")
                ledger.append(line)
            controls = pd.read_csv(Path("results")/bank/name/f"{tag}_controls.csv",
                                   float_precision="round_trip")
            verify(pd.DataFrame(rows), controls)
            path = DEST/name
            path.mkdir(exist_ok=True, parents=True)
            for suffix, values in (("fraction", rows), ("radius", info), ("pool", ledger)):
                pd.DataFrame(values).to_csv(path/f"{tag}_{method}_{suffix}.csv",
                                            float_format="%.17g", index=False)
            print(tag, name, method, sum(x["point_pass"] for x in ledger), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="+", choices=(*THRESHOLDS, "ceed_local", jp.TAG, us.TAG))
    p.add_argument("--scale", required=True)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--methods", nargs="+", choices=list(BANKS), default=["P245", "P246"])
    args = p.parse_args()
    for tag in args.tags:
        with (mla.register() if tag == us.TAG else
              register(jp.T) if tag == jp.TAG else nullcontext()):
            evaluate(tag, args.scale, args.study, args.methods)


if __name__ == "__main__":
    main()
