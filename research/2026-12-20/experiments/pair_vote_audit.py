"""P135. Reconstruct P58 from the calibration data and replace only its scalar."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import gzip
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.bank_report import report
from experiments.compact import filename
from experiments.decision import CUTOFF
from experiments.fresh_score import masses
from experiments.fresh_split import BUDGETS
from experiments.head_panel import read_heads
from experiments.knet_fit import BUDGET, SPLITS, T, TAG, check
from experiments.knet_score import context, register
from experiments.mixture_audit import verify_split
from experiments.pair_vote import apply, fit
from experiments.progress_audit import endpoints
from experiments.projection import UniformBins
from experiments.replay import DURATIONS, THRESHOLDS, median
from experiments.screen import HEADS
from experiments.time_audit import assignments, pool


def regional(root, tag, scale, reports):
    historical = scale == "archive"
    stage = "prefix" if historical and tag != "ceed_local" else scale
    ctx, refs, ctrl = endpoints(root, tag, stage)
    roles, uid = assignments(root, tag, ctx, CUTOFF[tag], scale)
    refs["P66"] = ctrl["graph"]
    if historical:
        key = "connections_prefix" if stage == "prefix" else "connections"
        with np.load(root/tag/(key+".npz")) as z:
            for ref in ("mix", "P58", "P66"):
                np.testing.assert_array_equal(z[ref], refs[ref])
            refs["ordinary"] = z["ordinary"]
    def panels():
        for role in roles:
            verify_split(ctx, role)
            k, ix = role.testfold, role.panel
            if historical:
                scores, rows, w = read_heads(root/tag, k, tag == "ceed_local")
                np.testing.assert_array_equal(ix, rows)
                np.testing.assert_array_equal(w, role.weights)
                path = filename(reports, tag, k)
            else:
                folder = root/"fresh"/scale/tag/f"fold{k}"
                bank, _ = masses(folder, uid, BUDGETS[scale], role, False)
                scores = {key: bank[key][:len(ix)] for key in HEADS}
                path = folder/"compact.json.gz"
            yield k, role.test, panel(ctx, role, scores), path
    return ctx, refs, ctrl, panels()


def japan(root, scale, study):
    uid, meta, roles = check(root, study, scale)
    cache = root/scale
    with np.load(cache/"forecasts.npz") as z:
        rows = z["rows"]
        np.testing.assert_array_equal(rows, np.sort(np.concatenate([r.test for r in roles])))
        ctx = context({k:v[rows] for k,v in meta.items()}, z["fold"], T)
        refs = {k:z[k] for k in ("mix", "eqdgr", "pool", "ordinary", "free15", "P58", "P66")}
        ctrl = dict(anchor=z["P58_anchor"], tilt=z["P58_tilt"])
    all_rows = dict(y=meta["mag"].astype(float), seq=meta["cluster"], station=meta["station"],
                    ev=meta["event"])
    def panels():
        for role in roles:
            ix, k = role.panel, role.testfold
            held = np.searchsorted(rows, role.test)
            np.testing.assert_array_equal(rows[held], role.test)
            if np.any(ctx["fold"][held] != k) or np.intersect1d(
                    all_rows["seq"][ix], all_rows["seq"][role.test]).size:
                raise ValueError("Invalid Japanese calibration split")
            folder = cache/f"fold{k}"
            bank, _ = masses(folder, uid, BUDGET, role, False)
            scores = {key: bank[key][:len(ix)] for key in HEADS}
            yield k, held, panel(all_rows, role, scores), folder/"compact.json.gz"
    return ctx, refs, ctrl, panels()


def panel(ctx, role, scores):
    ix = role.panel
    probability = pool(scores, slice(None))
    p = np.column_stack([UniformBins(probability[:,j]).quantile(.5) for j in range(len(DURATIONS))])
    return dict(y=ctx["y"][ix], w=role.weights, p=p, e=median(scores["eqdgr"]),
                sequence=ctx["seq"][ix], station=ctx["station"][ix], event=ctx["ev"][ix])


def score(tag, scale, t, refs, ctrl, panels):
    start = monotonic()
    seen = np.zeros(len(refs["P58"]), int)
    outputs, choices = {}, []
    for k, held, data, path in panels:
        with gzip.open(path, "rt") as f:
            compact = json.load(f)
        if (compact["catalogue"], compact["fold"], compact["t"]) != (tag, k, t):
            raise ValueError("Wrong compact calibration")
        actions, stats = fit(**data, t=t)
        np.testing.assert_allclose(actions["iid"], compact["g"], rtol=0., atol=1.e-10)
        if not len(held) or np.unique(held).size != len(held) or min(held)<0 or max(held)>=len(seen):
            raise ValueError("Invalid evaluation rows")
        seen[held] += 1
        u, v = ctrl["anchor"][held], ctrl["tilt"][held]
        baseline = refs["P58"][held]
        rebuilt = apply(u, v, actions["iid"])
        np.testing.assert_allclose(rebuilt, baseline, rtol=0., atol=1.e-9)
        for key, g in actions.items():
            if key == "iid":
                continue
            if key not in outputs:
                outputs[key] = np.full(refs["P58"].shape, np.nan)
            outputs[key][held] = apply(u, v, g)
        choices.append(dict(catalogue=tag, scale=scale, fold=k, stored=compact["g"],
                            rebuilt_error=float(abs(rebuilt-baseline).max()), **actions, **stats))
        print(tag, scale, k, round(monotonic()-start, 2), flush=True)
    if np.any(seen != 1) or not outputs or any(not np.isfinite(x).all() for x in outputs.values()):
        raise ArithmeticError("Missing or repeated predictions")
    return outputs, choices


def direct(tag, scale, ctx, refs, outputs):
    result = []
    y, high = ctx["y"], ctx["high"]
    for j, d in enumerate(DURATIONS):
        q = outputs["P135"][:, j]
        for key, b in {**refs, **outputs}.items():
            if key == "P135":
                continue
            z = b[:, j]
            delta = abs(y-q)-abs(y-z)
            gap = abs(q-z)
            result.append(dict(catalogue=tag, scale=scale, seconds=d, reference=key,
                d_all=delta.mean(), d_high=delta[high].mean(), d_low=delta[~high].mean(),
                d_max=gap.max(), d_mean=gap.mean(), changed=int(np.count_nonzero(gap)),
                changed_1e7=int((gap>1.e-7).sum()), changed_001=int((gap>.01).sum()),
                n=len(q), high_n=int(high.sum())))
    return pd.DataFrame(result)


def evaluate(tag, scale, root, reports, study):
    if tag == TAG:
        feed = japan(root/TAG, scale, study)
    else:
        feed = regional(root, tag, scale, reports)
    ctx, refs, ctrl, panels = feed
    out, choices = score(tag, scale, CUTOFF[tag], refs, ctrl, panels)
    dest = reports/"pair_vote"/scale
    report(tag, scale, ctx, refs, out, {key:15 for key in out}, dest,
           ("P135", "unrestricted", "drop", "worst_loss"))
    for key, df in (("direct", direct(tag, scale, ctx, refs, out)),
                    ("decisions", pd.DataFrame(choices))):
        df.to_csv(dest/f"{tag}_{key}.csv", index=False, float_format="%.17g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="+", choices=(*THRESHOLDS, "ceed_local", TAG))
    parser.add_argument("--scale", required=True, choices=("archive", "pilot", "full", *SPLITS))
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--reports", type=Path, default=Path("results"))
    parser.add_argument("--study", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        for name in args.tags:
            if ((name == TAG) != (args.scale in SPLITS) or
                    (name == TAG and args.study is None) or
                    (name == "ceed_local" and args.scale != "archive")):
                parser.error("Unavailable comparison or missing study for K-NET")
            with register(T) if name == TAG else nullcontext():
                evaluate(name, args.scale, args.root, args.reports, args.study)
