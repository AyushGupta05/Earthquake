"""P214. Robust rank decisions at each earthquake deadline."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments import mla_fit as us
from experiments import mla_forecast as mla
from experiments import yardstick_audit as audit
from experiments.bank_report import report
from experiments.cost_audit import save
from experiments.decision import CUTOFF
from experiments.exchange_audit import references
from experiments.exchange_policy import CHECKS, view
from experiments.landmark import inner
from experiments.ledger import record
from experiments.rank_response import fit, PRICES, PRIMARY, METHODS, FULL
from experiments.knet_score import context
from experiments.mla_complete import EXTRA, MODEL
from experiments.mla_score import views
from experiments.paired_profiles import comparisons
from experiments.replay import DURATIONS, THRESHOLDS, median



def predict(tag, role, panel, test, signals, y, seq, j, batch=8192):
    """Only inputs from the calibration role supply magnitudes or event codes."""
    t = CUTOFF[tag]
    n = len(role.panel)
    if (np.shape(y) != (n,) or np.shape(seq) != (n,) or batch < 1 or not len(role.test)
            or np.intersect1d(role.test, role.panel).size):
        raise ValueError("Need separate calibration and test roles")

    def features(bank, ix, sl):
        b = audit.prepare(tag, bank, signals, ix, j, sl)
        return b, view(b, t, signals[0][ix[sl]], signals[1][ix[sl], j])

    b, features_fit = features(panel, role.panel, slice(None))
    anchor = b.simple["mix"]
    probe, _, oof = inner(b.dist, anchor, t, features_fit, y, role.weights, seq)
    trained = fit(oof, t, anchor, role.weights, y, seq)
    rows, cert = [], []
    for key, z in trained.rules.items():
        rows.append(dict(**z.report, n=n, labels_high=int((y >= t).sum()),
                         sequences=len(np.unique(seq))))
        cert.extend(z.path)
    i, h, s = trained.continuous
    rows.append(dict(method=FULL, n=n, labels_high=int((y >= t).sum()),
                     sequences=len(np.unique(seq)), first=PRICES[max(i, 0)],
                     second=PRICES[max(h, 0)], share=s))
    out = {k:np.empty(len(role.test)) for k in METHODS}
    error = 0.

    def issue(b, spec):
        warped, _ = probe.predict(b.dist, spec)
        return trained.apply(warped, b.simple["mix"])

    for i in range(0, len(role.test), batch):
        sl = slice(i, i+batch)
        B, X = features(test, role.test, sl)
        a = issue(B, X)
        if set(a) != set(METHODS):
            raise ValueError("Missing or unexpected estimates")
        one = issue(B.part([0]), {k:v[[0]] for k, v in X.items()})
        for k in a:
            np.testing.assert_allclose(a[k][0], one[k][0], atol=1.e-9, rtol=0.)
            error = max(error, abs(a[k][0]-one[k][0]))
            out[k][sl] = a[k]
    return out, rows, cert, error


def forecast(tag, scale, refs, y, seq, signals, folds, masks):
    n = len(refs["mix"])
    seen = np.zeros(n, int)
    logs, checks, risks = [], [], []
    estimates = {k:np.full((n, 3), np.nan) for k in METHODS}
    start = monotonic()
    for role, te, panel, test in folds:
        ix = role.panel
        if (te.shape != role.test.shape or np.intersect1d(seq[ix], seq[role.test]).size
                or np.any((te < 0) | (te >= n))):
            raise ValueError("Invalid mapping or a shared sequence")
        np.testing.assert_array_equal(test[1], refs["mix"][te])
        np.testing.assert_array_equal(test[2], refs["eqdgr"][te])
        for j, seconds in enumerate(DURATIONS):
            meta = dict(fold=role.testfold, seconds=seconds)
            points, entries, cert, err = predict(tag, role, panel, test, signals, y[ix], seq[ix], j)
            for k in estimates:
                estimates[k][te, j] = points[k]
            # Test labels first enter after issuance at this deadline.
            for name, mask in masks.items():
                use = mask[te]
                if not use.any():
                    continue
                truth = y[role.test[use]].astype(float)
                high = truth >= CUTOFF[tag]
                for method, q in points.items():
                    ref = "mix"
                    base = refs[ref][te[use], j].astype(float)
                    diff = np.abs(base-truth)-np.abs(q[use]-truth)
                    movement = q[use]-points[PRIMARY][use]
                    repaired = q[use]-points["P206"][use]
                    risks.append(dict(scale=name, **meta, method=method, reference=ref,
                        test=len(diff), test_high=int(high.sum()), actual_point=diff.mean(),
                        actual_point_high=np.mean(diff*high), changed=int((abs(movement)>1.e-9).sum()),
                        absolute=np.mean(abs(movement)), signed=movement.mean(),
                        changed_vs_coarse=int((abs(repaired)>1.e-9).sum()),
                        distance_vs_coarse=np.mean(abs(repaired))))
            logs.extend(dict(**meta, scalar_check=err, **line) for line in entries)
            checks.extend(dict(**meta, **line) for line in cert)
            print(tag, scale, role.testfold, seconds, round(monotonic()-start, 2), flush=True)
        np.add.at(seen, te, 1)
    if not np.all(seen == 1) or not all(np.isfinite(x).all() for x in estimates.values()):
        raise ArithmeticError("Incomplete forecast coverage")
    return estimates, pd.DataFrame(logs), pd.DataFrame(checks), pd.DataFrame(risks)


def write(folder,tag,name,rows):
    folder.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).to_csv(folder/f"{tag}_{name}.csv",index=False,float_format="%.17g")


def compare(tag,scale,dest,ctx,refs,out,risks):
    folder = dest/scale
    report(tag,scale,ctx,refs,out,{k:15 for k in out},folder,METHODS[:1])
    lines = []
    for method in METHODS[1:]:
        for j,d in enumerate(DURATIONS):
            row = record(tag,method,d,out[method][:,j],refs["mix"][:,j],ctx)
            row.update(scale=scale,models=15,historical=scale=="archive" and tag!="ceed_local")
            lines.append(row)
    write(folder,tag,"other",lines)
    pairs = comparisons(tag, ctx, out, (PRIMARY, "P212"), METHODS[1:])
    direct = pd.DataFrame(r for r in pairs if r["method"] == PRIMARY or r["reference"] == "P206")
    direct.insert(1,"scale",scale)
    write(folder,tag,"direct",direct)
    selected = risks[risks.scale==scale]
    write(folder,tag,"gains",selected)
    # High gains are numerators divided by all records, even when a
    # particular evaluation fold has no high observations.
    for name,value in out.items():
        anchor = 'mix'
        delta = np.abs(refs[anchor].astype(float)-ctx["y"][:,None])-np.abs(value-ctx["y"][:,None])
        high = ctx["high"]
        for j,d in enumerate(DURATIONS):
            rows = selected[(selected.method==name)&(selected.seconds==d)]
            if rows.test.sum()!=len(high) or rows.test_high.sum()!=high.sum():
                raise ArithmeticError("Disagreement about test support")
            means = np.average(rows[["actual_point","actual_point_high"]],axis=0,weights=rows.test)
            expected = [delta[:,j].mean(),(delta[:,j]*high).mean()]
            np.testing.assert_allclose(means,expected,atol=1.e-10,rtol=0.)


def measure(root, dest, tag, scale, ctx, refs, y, seq, signals, folds, subsets=None):
    comparisons = (("exchange", ("P145", "P145_observed")), ("predictable_risk", ("P153",)),
                   ("cycle_risk", ("P197_shared",)))
    for group, names in comparisons:
        src = root/group/scale/tag/"predictions.npz"
        if group == "cycle_risk" and not src.is_file():
            continue
        with np.load(src) as z:
            refs = {**refs, **{k:z[k] for k in names}}
    if set(METHODS) & refs.keys():
        raise ValueError("A fitted decision was used as a reference")
    if subsets is None:
        masks = {scale:np.ones(len(refs["mix"]), bool)}
    else:
        masks = {k:mask for k, _, mask in subsets}
    out, logs, stats, risks = forecast(tag, scale, refs, y, seq, signals, folds, masks)
    prior = root/"coarse_risk"/scale/tag/"predictions.npz"
    if prior.is_file():
        with np.load(prior) as z:
            for k in ("P206", FULL):
                np.testing.assert_allclose(z[k], out[k], atol=1.e-9, rtol=0.)
    store = root/"rank_risk"/scale/tag
    store.mkdir(exist_ok=True, parents=True)
    save(store, "predictions", **{k:out[k] for k in (PRIMARY, "P212", FULL, "P214_center", "P214_median")})
    write(dest/scale, tag, "decisions", logs)
    write(dest/scale, tag, "checks", stats)
    if subsets is None:
        compare(tag, scale, dest, ctx, refs, out, risks)
        return
    for name, data, mask in subsets:
        one = context(data, np.zeros(mask.sum(), int), us.T)
        compare(tag, name, dest, one, {k:v[mask] for k, v in refs.items()},
                {k:v[mask] for k, v in out.items()}, risks)


def evaluate(root,study,tag,scale,dest):
    feed = (audit.japan(root/tag,study,scale) if tag==audit.TAG
            else audit.source(root,tag,scale))
    ctx,base,*data = feed
    refs = references(root,tag,scale,base)
    measure(root,dest,tag,scale,ctx,refs,*data)


def usgs(study,uncapped,dest):
    root,pins = (MODEL,EXTRA) if uncapped else (us.ROOT,us.PUBLIC)
    scale = "uncapped" if uncapped else "capped"
    uid,meta,role = us.check(root,study,pins)
    place = root/us.SPLIT
    bank,items = mla.masses(place/"fold0",uid,us.BUDGET,role,True)
    if len(items)!=27:
        raise ValueError("Incomplete USGS run")
    local = mla.signals(root/"data",meta["station"],meta["family"],meta["static"])[1:]
    n = len(role.panel)
    h = mla.pool(bank,slice(None))
    r,e = (median(bank[k]) for k in ("mix","eqdgr"))
    rows = role.test
    parts = [(role,np.arange(len(rows)),(h[:n],r[:n],e[:n]),(h[n:],r[n:],e[n:]))]
    with np.load(place/"forecasts.npz") as z:
        np.testing.assert_array_equal(z["rows"],rows)
        refs = {k:z[k] for k in ("mix","eqdgr","pool","P58","P66","P58_half","P58_tilt",
                                  "ordinary","free15","P137",*CHECKS)}
    test = {k:v[rows] for k,v in meta.items()}
    measure(root.parent,dest,us.TAG,scale,None,refs,meta["mag"],meta["cluster"],local,
            parts,list(views(test,uncapped)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tags",nargs="+",choices=(*THRESHOLDS,"ceed_local",audit.TAG,us.TAG))
    p.add_argument("--scale",choices=("archive","pilot","full",*audit.SPLITS,
                                      "capped","uncapped"),required=True)
    p.add_argument("--study",type=Path)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path)
    args = p.parse_args()
    dest = args.dest or Path("results")/"rank_risk"
    torch.set_num_threads(1)
    with threadpool_limits(1):
        for name in args.tags:
            if name==us.TAG:
                if args.scale not in ("capped","uncapped") or args.study is None:
                    p.error("Use --study and --scale capped or uncapped")
                with mla.register():
                    usgs(args.study,args.scale=="uncapped",dest)
            elif name==audit.TAG:
                if args.scale not in audit.SPLITS or args.study is None:
                    p.error("Use --study and --scale time or rotate")
                with audit.register(audit.T):
                    evaluate(args.root,args.study,name,args.scale,dest)
            else:
                if (args.scale not in ("archive","pilot","full") or
                        (name=="ceed_local" and args.scale!="archive")):
                    p.error("No such catalogue/split combination")
                evaluate(args.root,args.study,name,args.scale,dest)
